"""
GOV-AI 2.0 — F02 · Instrumentation par étape et relevé des ressources.

Mesure ce que le mémoire affirme avoir mesuré : la durée de chaque étape du
pipeline — extraction, embedding, moteurs lexical et dense, fusion, reranker,
graphe, web, génération, vérification — le temps jusqu'au premier token, et la
mémoire, la VRAM et le CPU réellement consommés.

Registre d'actions : F02 (mesurer les étapes et les ressources), et support de
F04 — une trace ne vaut que si les durées qu'elle porte ont été relevées, non
réparties après coup.

## Pourquoi un contexte implicite

Les durées doivent être relevées là où le travail se fait : dans
`MilvusRetriever`, dans `CrossEncoder.predict`, dans la boucle de streaming
d'Ollama. Faire descendre un objet de mesure jusque-là imposerait de modifier
la signature de chaque méthode de chaque service, y compris celles que
l'évaluation appelle directement. Un `ContextVar` porte la sonde le long de la
tâche asyncio courante sans toucher aux interfaces, et vaut `None` partout
ailleurs : hors d'une requête instrumentée, `stage()` ne coûte qu'un test.

## Ce que cette instrumentation refuse de faire

Elle ne répartit jamais une durée totale entre des étapes au prorata. C'est
précisément le défaut que l'audit relève dans la version Sprint 1 du service
d'évaluation, où les latences de recherche et de génération étaient fixées à
60 % et 40 % du total sans aucune mesure. Une étape non instrumentée est donc
absente de la trace, et un total qui ne se décompose pas entièrement expose un
reste explicite (`non_attribue_ms`) au lieu d'être lissé.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore


#: Sonde de la requête en cours. `None` hors d'un contexte instrumenté.
_current_probe: ContextVar[Optional["RunProbe"]] = ContextVar("govai_run_probe", default=None)

#: Noms d'étapes attendus par le registre d'actions F02. Déclarés pour que la
#: trace puisse dire lesquels n'ont pas été relevés, au lieu de laisser croire
#: que l'étape a duré zéro.
EXPECTED_STAGES: tuple[str, ...] = (
    "percevoir",
    "comprendre",
    "deliberer",
    "agir",
    "retrieval.expand",
    "retrieval.sparse",
    "retrieval.dense.embedding",
    "retrieval.dense.search",
    "retrieval.fusion",
    "retrieval.rerank",
    "rerank.model_load",
    "rerank.predict",
    "graph.enrich",
    "web.search",
    "survey.outline",
    "session_documents.retrieve",
    "generer",
    "generation.llm",
    "verifier",
    "adapter",
)


@dataclass
class StageRecord:
    """Une étape mesurée, avec sa place dans l'arbre d'appels."""
    name: str
    started_ms: float
    duration_ms: float
    parent: Optional[str] = None
    depth: int = 0
    failed: bool = False
    error: Optional[str] = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "name": self.name,
            "started_ms": round(self.started_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "depth": self.depth,
        }
        if self.parent:
            record["parent"] = self.parent
        if self.failed:
            record["failed"] = True
            record["error"] = self.error
        if self.detail:
            record["detail"] = self.detail
        return record


@dataclass
class MarkRecord:
    """Un instant daté : premier token, modèle chargé, repli déclenché."""
    name: str
    at_ms: float
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {"name": self.name, "at_ms": round(self.at_ms, 2)}
        if self.detail:
            record["detail"] = self.detail
        return record


class ResourceSampler:
    """
    Échantillonne mémoire, CPU et VRAM pendant la requête.

    Un relevé pris seulement en fin de requête manque le pic, et c'est le pic
    qui décide si la mesure tient sous les plafonds de 2 Gio de l'API. Un fil
    d'échantillonnage à intervalle fixe le capture.

    La VRAM est relevée moins souvent que la mémoire : chaque appel à
    `nvidia-smi` crée un processus, et en échantillonner à 250 ms coûterait plus
    de CPU que ce que l'on mesure.
    """

    _VRAM_EVERY = 4  # un relevé VRAM toutes les 4 itérations

    def __init__(self, interval_ms: int = 250, sample_vram: bool = True) -> None:
        self.interval = max(interval_ms, 50) / 1000.0
        self._sample_vram = sample_vram and _nvidia_smi_available()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self.process_rss_peak = 0
        self.process_rss_start = 0
        self.system_used_peak = 0
        self.system_available_min: Optional[int] = None
        self.cpu_percent_samples: list[float] = []
        self.vram_used_peak_mib: Optional[int] = None
        self.sample_count = 0
        self.swap_used_peak = 0

    def start(self) -> None:
        if psutil is None:
            return
        process = psutil.Process(os.getpid())
        self.process_rss_start = process.memory_info().rss
        self.process_rss_peak = self.process_rss_start
        # Premier appel : amorce le calcul différentiel de psutil, dont la
        # première valeur est toujours 0,0 et doit être écartée.
        process.cpu_percent(None)
        self._thread = threading.Thread(target=self._loop, name="govai-resource-sampler", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        process = psutil.Process(os.getpid())
        iteration = 0
        while not self._stop.wait(self.interval):
            iteration += 1
            try:
                rss = process.memory_info().rss
                cpu = process.cpu_percent(None)
                memory = psutil.virtual_memory()
                swap = psutil.swap_memory()
                with self._lock:
                    self.sample_count += 1
                    self.process_rss_peak = max(self.process_rss_peak, rss)
                    self.system_used_peak = max(self.system_used_peak, memory.used)
                    self.swap_used_peak = max(self.swap_used_peak, swap.used)
                    self.system_available_min = (
                        memory.available
                        if self.system_available_min is None
                        else min(self.system_available_min, memory.available)
                    )
                    if cpu:
                        self.cpu_percent_samples.append(cpu)
                if self._sample_vram and iteration % self._VRAM_EVERY == 0:
                    used = _read_vram_used_mib()
                    if used is not None:
                        with self._lock:
                            self.vram_used_peak_mib = max(self.vram_used_peak_mib or 0, used)
            except Exception:
                # Un échantillonnage qui échoue ne doit pas faire échouer la
                # requête mesurée : on perd un point, pas la réponse.
                continue

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def to_dict(self) -> dict[str, Any]:
        if psutil is None:
            return {"sampled": False, "reason": "psutil indisponible"}
        with self._lock:
            cpu = list(self.cpu_percent_samples)
            result: dict[str, Any] = {
                "sampled": True,
                "sample_count": self.sample_count,
                "interval_ms": round(self.interval * 1000),
                "process_rss_start_bytes": self.process_rss_start,
                "process_rss_peak_bytes": self.process_rss_peak,
                "process_rss_growth_bytes": self.process_rss_peak - self.process_rss_start,
                "system_used_peak_bytes": self.system_used_peak,
                "system_available_min_bytes": self.system_available_min,
                "swap_used_peak_bytes": self.swap_used_peak,
                "cpu_percent_peak": round(max(cpu), 1) if cpu else None,
                "cpu_percent_mean": round(sum(cpu) / len(cpu), 1) if cpu else None,
            }
            if self.vram_used_peak_mib is not None:
                result["vram_used_peak_mib"] = self.vram_used_peak_mib
            elif self._sample_vram:
                result["vram_used_peak_mib"] = None
                result["vram_note"] = "aucun relevé abouti"
            else:
                result["vram_note"] = "nvidia-smi indisponible depuis ce processus"
        return result


_nvidia_smi_checked = False
_nvidia_smi_path: Optional[str] = None


def _nvidia_smi_available() -> bool:
    global _nvidia_smi_checked, _nvidia_smi_path
    if not _nvidia_smi_checked:
        _nvidia_smi_path = shutil.which("nvidia-smi")
        _nvidia_smi_checked = True
    return _nvidia_smi_path is not None


def _read_vram_used_mib() -> Optional[int]:
    if not _nvidia_smi_available():
        return None
    try:
        completed = subprocess.run(
            [_nvidia_smi_path, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if completed.returncode != 0:
            return None
        return int(float(completed.stdout.strip().splitlines()[0]))
    except (subprocess.TimeoutExpired, OSError, ValueError, IndexError):
        return None


class RunProbe:
    """
    Sonde d'une requête : étapes, instants, ressources.

    Un seul objet par requête, créé par l'orchestrateur et retrouvé par tous
    les services via `current_probe()`.
    """

    def __init__(
        self,
        trace_id: Optional[str] = None,
        label: str = "",
        sample_resources: bool = False,
        sample_interval_ms: int = 250,
    ) -> None:
        self.trace_id = trace_id or str(uuid.uuid4())
        self.label = label
        self.created_at = time.time()
        self._t0 = time.perf_counter()
        self.stages: list[StageRecord] = []
        self.marks: list[MarkRecord] = []
        self.attributes: dict[str, Any] = {}
        self._stack: list[str] = []
        self._sampler: Optional[ResourceSampler] = None
        self._report: Optional[dict[str, Any]] = None
        if sample_resources:
            self._sampler = ResourceSampler(interval_ms=sample_interval_ms)
            self._sampler.start()

    # ── Mesure ────────────────────────────────────────────────────────────────

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    @contextmanager
    def stage(self, name: str, **detail: Any) -> Iterator[dict[str, Any]]:
        """
        Mesure une étape. Le dictionnaire cédé peut être enrichi pendant
        l'exécution (nombre de candidats, taille de lot, repli utilisé…).

        Une exception est enregistrée avec la durée écoulée puis propagée : une
        étape qui a échoué après 40 s a bien consommé 40 s, et l'effacer de la
        trace ferait disparaître le coût réel des échecs.
        """
        parent = self._stack[-1] if self._stack else None
        depth = len(self._stack)
        started = self.elapsed_ms
        self._stack.append(name)
        payload: dict[str, Any] = dict(detail)
        t0 = time.perf_counter()
        try:
            yield payload
        except Exception as exc:
            self.stages.append(StageRecord(
                name=name, started_ms=started, duration_ms=(time.perf_counter() - t0) * 1000,
                parent=parent, depth=depth, failed=True,
                error=f"{type(exc).__name__}: {exc}", detail=payload,
            ))
            raise
        else:
            self.stages.append(StageRecord(
                name=name, started_ms=started, duration_ms=(time.perf_counter() - t0) * 1000,
                parent=parent, depth=depth, detail=payload,
            ))
        finally:
            self._stack.pop()

    def mark(self, name: str, **detail: Any) -> float:
        """Date un instant. Renvoie l'instant en ms depuis le début."""
        at = self.elapsed_ms
        self.marks.append(MarkRecord(name=name, at_ms=at, detail=dict(detail)))
        return at

    def set(self, **attributes: Any) -> None:
        """Attache des faits non temporels : modèle chargé, repli, compteurs."""
        self.attributes.update(attributes)

    # ── Agrégats ──────────────────────────────────────────────────────────────

    def durations_by_stage(self) -> dict[str, float]:
        """Somme des durées par nom d'étape, toutes profondeurs confondues."""
        totals: dict[str, float] = {}
        for record in self.stages:
            totals[record.name] = totals.get(record.name, 0.0) + record.duration_ms
        return {name: round(value, 2) for name, value in totals.items()}

    def top_level_durations(self) -> dict[str, float]:
        """Durées des seules étapes racines : leur somme approche le total."""
        totals: dict[str, float] = {}
        for record in self.stages:
            if record.depth == 0:
                totals[record.name] = totals.get(record.name, 0.0) + record.duration_ms
        return {name: round(value, 2) for name, value in totals.items()}

    def time_to_first_token_ms(self) -> Optional[float]:
        for record in self.marks:
            if record.name == "first_token":
                return round(record.at_ms, 2)
        return None

    def missing_stages(self) -> list[str]:
        """
        Étapes attendues par F02 et absentes de cette trace.

        Une absence est informative : elle signifie soit que la branche n'a pas
        été empruntée (pas de graphe sur une requête de bavardage), soit qu'un
        point de mesure manque. Les deux doivent être visibles, pas devinés.
        """
        measured = {record.name for record in self.stages}
        return [name for name in EXPECTED_STAGES if name not in measured]

    def finish(self) -> dict[str, Any]:
        """
        Arrête l'échantillonnage et renvoie la trace temporelle complète.

        Idempotente : le second appel renvoie le même rapport sans re-mesurer.
        La réponse diffusée peut être abandonnée par le client à n'importe quel
        `yield`, et le nettoyage se fait alors dans un `finally` qui peut
        s'exécuter après un appel normal. Sans cette garde, le total mesuré
        changerait selon le nombre d'appels.
        """
        if self._report is not None:
            return self._report

        total = self.elapsed_ms
        if self._sampler is not None:
            self._sampler.stop()

        top_level = self.top_level_durations()
        attributed = sum(top_level.values())
        report: dict[str, Any] = {
            "trace_id": self.trace_id,
            "label": self.label,
            "created_at": self.created_at,
            "total_ms": round(total, 2),
            "stages": [record.to_dict() for record in self.stages],
            "durations_by_stage_ms": self.durations_by_stage(),
            "top_level_ms": top_level,
            # Reste non attribué : ce que le pipeline a passé hors de toute
            # étape instrumentée. Exposé plutôt que réparti.
            "non_attribue_ms": round(max(total - attributed, 0.0), 2),
            "marks": [record.to_dict() for record in self.marks],
            "time_to_first_token_ms": self.time_to_first_token_ms(),
            "attributes": self.attributes,
            "stages_not_measured": self.missing_stages(),
        }
        if self._sampler is not None:
            report["resources"] = self._sampler.to_dict()
        else:
            report["resources"] = {"sampled": False, "reason": "échantillonnage désactivé"}

        self._report = report
        return report

    @property
    def finished(self) -> bool:
        return self._report is not None


# ── Accès au contexte ─────────────────────────────────────────────────────────

def current_probe() -> Optional[RunProbe]:
    """Sonde de la requête en cours, ou None hors contexte instrumenté."""
    return _current_probe.get()


@contextmanager
def use_probe(probe: RunProbe) -> Iterator[RunProbe]:
    """Installe une sonde pour la durée du bloc."""
    token = _current_probe.set(probe)
    try:
        yield probe
    finally:
        _current_probe.reset(token)


def install_probe(probe: RunProbe) -> Any:
    """
    Installe une sonde et renvoie le jeton de restauration.

    À réserver aux générateurs asynchrones, où `use_probe` ne convient pas : un
    générateur asynchrone ne possède pas de contexte propre, si bien que le
    `set` a lieu dans le contexte de l'appelant qui a demandé le premier
    élément et le `reset` dans celui qui a demandé le dernier. Pour une réponse
    diffusée, c'est la même tâche d'un bout à l'autre et l'opération est sûre ;
    le couple install/uninstall rend ce raisonnement explicite au lieu de le
    cacher derrière un `with`.
    """
    return _current_probe.set(probe)


def uninstall_probe(token: Any) -> None:
    """
    Restaure le contexte précédent.

    Un échec de restauration — jeton créé dans un autre contexte — est avalé :
    la sonde est un instrument de mesure, elle ne doit pas faire échouer une
    réponse déjà produite.
    """
    try:
        _current_probe.reset(token)
    except (ValueError, RuntimeError):
        _current_probe.set(None)


@contextmanager
def stage(name: str, **detail: Any) -> Iterator[dict[str, Any]]:
    """
    Mesure une étape sur la sonde courante, sans effet s'il n'y en a pas.

    C'est la forme à employer dans les services : ils n'ont pas à savoir si la
    requête est instrumentée.
    """
    probe = _current_probe.get()
    if probe is None:
        yield {}
        return
    with probe.stage(name, **detail) as payload:
        yield payload


def mark(name: str, **detail: Any) -> None:
    """Date un instant sur la sonde courante, sans effet s'il n'y en a pas."""
    probe = _current_probe.get()
    if probe is not None:
        probe.mark(name, **detail)


def set_attributes(**attributes: Any) -> None:
    """Attache des faits à la sonde courante, sans effet s'il n'y en a pas."""
    probe = _current_probe.get()
    if probe is not None:
        probe.set(**attributes)


def new_probe(trace_id: Optional[str] = None, label: str = "") -> RunProbe:
    """
    Crée une sonde réglée par la configuration.

    L'échantillonnage des ressources est désactivé par défaut : un fil de plus
    par requête et un `nvidia-smi` toutes les secondes sont acceptables sur un
    banc, pas en service courant. Le profil de banc l'active
    (`BENCH_RESOURCE_SAMPLING=true`).
    """
    from app.core.config import get_settings

    settings = get_settings()
    return RunProbe(
        trace_id=trace_id,
        label=label,
        sample_resources=settings.bench_resource_sampling,
        sample_interval_ms=settings.bench_sample_interval_ms,
    )
