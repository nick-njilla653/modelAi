"""
GOV-AI 2.0 — F01 · Manifeste de gel du banc de mesure.

Fige, avant toute exécution mesurée, ce dont dépend un résultat : révision du
code, paramètres effectifs, état des index, modèles réellement chargés,
matériel, et identité de chaque passage attendu par le jeu annoté.

    python scripts/bench/freeze_manifest.py
    python scripts/bench/freeze_manifest.py --dataset eval/datasets/qa_bilingual_annotated.json
    python scripts/bench/freeze_manifest.py --no-strict      # ne pas interrompre

Registre d'actions : F01 (reproductibilité et identité des données), et support
de F02/F04 — une trace n'est recalculable que rapportée à un manifeste.

**Le point dur de cette action : la vérification des IDs gold.** Le jeu de
26 questions désigne ses passages pertinents par `relevant_chunk_ids`, des UUID
produits lors d'une ingestion passée. Une réindexation en régénère d'autres. Les
métriques continuent alors de se calculer — sur une intersection vide — et
publient des zéros qui ressemblent à une contre-performance du système. Ce
script interrompt plutôt que de laisser mesurer dans le vide, conformément à la
validation exigée par F01 : « interrompre si un ID manque ».
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Noms de paramètres dont la valeur ne doit jamais entrer dans un manifeste
#: destiné à être joint à un mémoire ou versionné.
# Masquage des paramètres sensibles. Deux règles, parce qu'une seule ne suffit
# pas : le nom du paramètre, et la forme de sa valeur.
#
# Le nom est comparé **mot à mot** et non par sous-chaîne. Comparer par
# sous-chaîne masquait `llm_max_tokens`, qui contient « token » : un nombre de
# jetons, pas un secret. Le dégât passait inaperçu parce qu'il est silencieux —
# un paramètre masqué devient un dictionnaire, et `_fingerprint` ne retient que
# les valeurs scalaires. La limite de génération sortait donc de l'empreinte,
# et deux exécutions aux limites différentes étaient déclarées comparables.
_SECRET_WORDS = frozenset({
    "password", "passwords", "secret", "secrets", "credential", "credentials",
    "key", "keys", "token", "tokens", "auth", "dsn", "apikey",
})
# Noms contenant un mot sensible sans l'être : des compteurs de jetons.
_NOT_SECRET_NAMES = frozenset({
    "llm_max_tokens", "max_tokens", "num_tokens", "min_tokens",
    "tokens_per_second", "token_budget", "max_new_tokens",
})
# La valeur, ensuite : une URL de connexion porte son mot de passe dans
# l'adresse elle-même (`postgresql://user:motdepasse@hote/base`), sous un nom
# qui n'éveille aucun soupçon — `database_url`. La règle de nom ne pouvait pas
# l'attraper ; celle-ci ne dépend pas du nom. L'utilisateur, l'hôte et la base
# restent lisibles : ils décrivent la configuration mesurée. Seul le mot de
# passe est remplacé. L'utilisateur peut être vide (`redis://:motdepasse@`) :
# exiger un nom laissait justement fuir cette forme.
_URL_CREDENTIALS = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)(?P<user>[^/@\s:]*):(?P<secret>[^/@\s]*)@"
)


def _is_secret_name(name: str) -> bool:
    lowered = name.lower()
    if lowered in _NOT_SECRET_NAMES:
        return False
    return any(word in _SECRET_WORDS for word in lowered.split("_"))


def mask_url_credentials(value: Any) -> Any:
    """Remplace le mot de passe d'une URL de connexion, s'il y en a un."""
    if not isinstance(value, str):
        return value
    return _URL_CREDENTIALS.sub(
        lambda match: f"{match.group('scheme')}{match.group('user')}:***@", value
    )

DEFAULT_OUT = "metadata/bench"


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _run(command: list[str], timeout: int = 20) -> Optional[str]:
    """Exécute une commande et renvoie sa sortie, ou None si indisponible."""
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT)
        )
        return completed.stdout.strip() if completed.returncode == 0 else None
    except (subprocess.TimeoutExpired, OSError):
        return None


# ── Code ──────────────────────────────────────────────────────────────────────

def collect_code_state() -> dict[str, Any]:
    """
    Révision du code et propreté de l'arbre.

    `dirty` compte autant que la révision : une mesure prise sur un arbre
    modifié n'est pas rejouable depuis le dépôt, et c'est le cas le plus
    fréquent en développement. Le dire est moins coûteux que de le découvrir
    après coup.
    """
    revision = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["git", "status", "--porcelain"])

    if revision is None:
        # L'image applicative n'embarque pas git, et c'est dans le conteneur que
        # les mesures sont prises. Lire `.git` directement conserve au moins la
        # révision ; la propreté de l'arbre reste inconnue et doit le dire — un
        # « clean » supposé serait pire que pas d'information.
        fallback = _read_git_refs()
        return {
            "revision": fallback.get("revision"),
            "branch": fallback.get("branch"),
            "commit_date": None,
            "dirty": None,
            "dirty_unknown_reason": "binaire git absent : propreté de l'arbre non vérifiable ici",
            "modified_entries": [],
            "modified_count": None,
            "source": "lecture directe de .git",
        }

    modified = [line for line in (status or "").splitlines() if line.strip()]
    return {
        "revision": revision,
        "branch": branch,
        "commit_date": _run(["git", "log", "-1", "--format=%cI"]),
        "dirty": bool(modified),
        "modified_entries": modified[:60],
        "modified_count": len(modified),
        "source": "git",
    }


def _read_git_refs() -> dict[str, Optional[str]]:
    """Révision et branche lues dans `.git`, sans le binaire git."""
    git_dir = ROOT / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.exists():
        return {"revision": None, "branch": None}
    try:
        head = head_file.read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:].strip()
            branch = ref.rsplit("/", 1)[-1]
            ref_file = git_dir / ref
            if ref_file.exists():
                return {"revision": ref_file.read_text(encoding="utf-8").strip(), "branch": branch}
            packed = git_dir / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(f" {ref}"):
                        return {"revision": line.split()[0], "branch": branch}
            return {"revision": None, "branch": branch}
        return {"revision": head, "branch": "HEAD détachée"}
    except OSError:
        return {"revision": None, "branch": None}


# ── Paramètres effectifs ──────────────────────────────────────────────────────

def collect_effective_settings() -> dict[str, Any]:
    """
    Paramètres tels que l'application les voit, secrets masqués.

    « Effectifs » et non « déclarés » : un `.env`, une variable de
    `docker-compose.yml` et un défaut de `config.py` peuvent se contredire, et
    seul l'objet `Settings` dit qui a gagné.
    """
    from app.core.config import get_settings

    settings = get_settings()
    dumped = settings.model_dump()
    safe: dict[str, Any] = {}
    for name, value in sorted(dumped.items()):
        if _is_secret_name(name):
            text = str(value or "")
            safe[name] = {
                "redacted": True,
                "set": bool(text),
                "sha256_12": hashlib.sha256(text.encode()).hexdigest()[:12] if text else None,
            }
        else:
            safe[name] = mask_url_credentials(value)
    return safe


# ── Matériel et conteneurs ────────────────────────────────────────────────────

def collect_hardware() -> dict[str, Any]:
    """
    Matériel et plafonds effectifs.

    Les plafonds comptent plus que la capacité installée : l'API tourne sous
    2 CPU et 2 Gio quelle que soit la machine, et une latence mesurée sous ces
    plafonds ne se transpose pas à un serveur.
    """
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "in_container": Path("/.dockerenv").exists(),
    }

    try:
        import psutil  # type: ignore

        memory = psutil.virtual_memory()
        info.update({
            "cpu_cores_physical": psutil.cpu_count(logical=False),
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "ram_total_bytes": memory.total,
            "ram_available_bytes": memory.available,
        })
        disk = psutil.disk_usage(str(ROOT))
        info["disk_free_bytes"] = disk.free
        info["disk_total_bytes"] = disk.total
    except ImportError:
        info["psutil"] = "indisponible — ni RAM ni CPU relevés"

    info["cgroup_limits"] = _read_cgroup_limits()
    info["gpu"] = _read_gpu()
    info["torch"] = _read_torch()
    return info


def _read_cgroup_limits() -> dict[str, Any]:
    """
    Plafonds vus de l'intérieur du conteneur (cgroup v2 puis v1).

    `deploy.resources.limits` du compose est une déclaration ; ces fichiers sont
    ce que le noyau applique. Les deux ont divergé dans ce projet.
    """
    limits: dict[str, Any] = {}
    v2_memory = Path("/sys/fs/cgroup/memory.max")
    v1_memory = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v2_cpu = Path("/sys/fs/cgroup/cpu.max")

    try:
        if v2_memory.exists():
            raw = v2_memory.read_text().strip()
            limits["memory_max"] = None if raw == "max" else int(raw)
        elif v1_memory.exists():
            limits["memory_max"] = int(v1_memory.read_text().strip())
        if v2_cpu.exists():
            quota, period = v2_cpu.read_text().split()
            limits["cpu_quota"] = None if quota == "max" else int(quota)
            limits["cpu_period"] = int(period)
            if quota != "max":
                limits["cpu_effective"] = round(int(quota) / int(period), 2)
    except (OSError, ValueError) as exc:
        limits["error"] = str(exc)
    return limits


def _read_gpu() -> dict[str, Any]:
    output = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if not output:
        return {"available": False}
    name, total, used, driver = (part.strip() for part in output.splitlines()[0].split(","))
    return {
        "available": True,
        "name": name,
        "vram_total_mib": int(float(total)),
        "vram_used_mib": int(float(used)),
        "driver": driver,
    }


def _read_torch() -> dict[str, Any]:
    """
    Build de torch réellement installé.

    Passer `reranker_device` à « cuda » ne suffit pas si l'image embarque un
    torch CPU : le manifeste doit permettre de le constater avant l'essai,
    pas après trois heures de mesure.
    """
    try:
        import torch  # type: ignore
    except ImportError:
        return {"installed": False}
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_compiled": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "threads": torch.get_num_threads(),
    }


# ── Modèles ───────────────────────────────────────────────────────────────────

async def collect_models() -> dict[str, Any]:
    """
    Modèles réellement servis, avec leur empreinte.

    Un nom de modèle ne suffit pas : « qwen2.5:7b-instruct » peut désigner deux
    quantifications différentes. Le digest Ollama identifie les poids.
    """
    from app.core.config import get_settings

    settings = get_settings()
    result: dict[str, Any] = {
        "llm_declared": settings.llm_model,
        "embedding_declared": settings.embedding_model,
        "reranker_declared": settings.reranker_model,
        "reranker_device_declared": settings.reranker_device,
    }

    try:
        import httpx

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(f"{settings.llm_base_url}/api/tags")
            response.raise_for_status()
            served = {
                model["name"]: {
                    "digest": model.get("digest", "")[:19],
                    "size_bytes": model.get("size"),
                    "modified_at": model.get("modified_at"),
                    "family": (model.get("details") or {}).get("family"),
                    "parameter_size": (model.get("details") or {}).get("parameter_size"),
                    "quantization": (model.get("details") or {}).get("quantization_level"),
                }
                for model in response.json().get("models", [])
            }
        result["ollama_served"] = served
        result["llm_present"] = any(
            name == settings.llm_model or name.startswith(settings.llm_model.split(":")[0] + ":")
            for name in served
        )
        result["embedding_present"] = any(
            settings.embedding_model in name for name in served
        )
    except Exception as exc:
        result["ollama_error"] = f"{type(exc).__name__}: {exc}"
        result["llm_present"] = None
        result["embedding_present"] = None

    result["reranker_cache"] = _reranker_cache_state(settings)
    return result


def _reranker_cache_state(settings: Any) -> dict[str, Any]:
    """
    Présence locale du cross-encoder.

    Absent, il déclenche un téléchargement de plusieurs centaines de Mio au
    premier appel — ou le repli RRF silencieux après 45 s de délai, qui fait
    publier une mesure « B3 » obtenue sans cross-encoder.
    """
    cache = Path(settings.model_cache_path)
    if not cache.exists():
        return {"cache_path": str(cache), "exists": False}
    pattern = settings.reranker_model.replace("/", "--")
    candidates = [path for path in cache.rglob("*") if pattern in path.name]
    weights = [
        path for path in cache.rglob("*")
        if path.suffix in {".safetensors", ".bin"} and pattern in str(path)
    ]
    return {
        "cache_path": str(cache),
        "exists": True,
        "model_dir_found": bool(candidates),
        "weight_files": [
            {"name": path.name, "size_bytes": path.stat().st_size} for path in weights[:5]
        ],
    }


# ── État des données ──────────────────────────────────────────────────────────

async def collect_data_state() -> dict[str, Any]:
    """Volumétrie de chaque index, et erreur explicite quand il est injoignable."""
    state: dict[str, Any] = {}
    state["milvus"] = _milvus_state()
    state["elasticsearch"] = await _elasticsearch_state()
    state["neo4j"] = await _neo4j_state()
    state["postgres"] = await _postgres_state()
    state["corpus_manifest"] = _corpus_manifest_state()
    state["coherence"] = _index_coherence(state)
    return state


def _index_coherence(state: dict[str, Any]) -> dict[str, Any]:
    """
    Compare les volumétries des deux périmètres de recherche (action I03).

    Milvus et Elasticsearch doivent contenir le même ensemble de passages :
    c'est l'hypothèse sur laquelle repose la fusion RRF. Un écart signifie
    qu'un passage est trouvable par une voie et pas par l'autre, et que la
    comparaison B0/B1/B2 porte sur des univers différents. L'ingestion peut
    produire cet écart sans échouer : `IngestionStatus.PARTIAL` existe
    précisément pour cela, mais rien ne le remonte ici.
    """
    milvus = state.get("milvus") or {}
    elastic = state.get("elasticsearch") or {}
    postgres = state.get("postgres") or {}

    if not (milvus.get("reachable") and elastic.get("reachable")):
        return {"comparable": False, "reason": "au moins un index de recherche injoignable"}

    counts: dict[str, Optional[int]] = {
        "postgres_chunks": (postgres.get("tables") or {}).get("chunks"),
        "milvus_entities": milvus.get("num_entities"),
        "elasticsearch_docs": elastic.get("doc_count"),
    }
    measured = {name: value for name, value in counts.items() if value is not None}
    if len(measured) < 2:
        return {"comparable": False, "reason": "volumétrie indisponible", "counts": counts}

    distinct = set(measured.values())
    aligned = len(distinct) == 1
    spread = max(measured.values()) - min(measured.values())

    if aligned:
        note = "les trois dépôts portent le même nombre de passages"
    else:
        detail = ", ".join(f"{name}={value}" for name, value in measured.items())
        note = (
            f"volumétries divergentes ({detail}), écart maximal {spread}. "
            "PostgreSQL enregistre ce que l'ingestion a produit, Milvus ce qui est "
            "trouvable en dense, Elasticsearch ce qui est trouvable en lexical : "
            "trois chiffres différents signifient qu'un passage existe sans être "
            "trouvable, ou qu'il est trouvable par une seule voie. La fusion RRF "
            "suppose deux univers identiques, et B0/B1/B2 ne sont donc pas "
            "strictement comparables. Diagnostic à mener au lot L2 (I01, I02, I03)."
        )

    return {
        "comparable": True,
        "counts": counts,
        "aligned": aligned,
        "spread": spread,
        "note": note,
    }


def _milvus_state() -> dict[str, Any]:
    try:
        from app.core.config import get_settings
        from app.storage.milvus_client import connect_milvus, ensure_collection

        settings = get_settings()
        connect_milvus()
        collection = ensure_collection()
        collection.flush()
        return {
            "reachable": True,
            "collection": settings.milvus_collection_chunks,
            "num_entities": collection.num_entities,
            "index_type": settings.milvus_index_type,
            "metric_type": settings.milvus_metric_type,
            "dim": settings.milvus_dim,
        }
    except Exception as exc:
        return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}


async def _elasticsearch_state() -> dict[str, Any]:
    try:
        from app.core.config import get_settings
        from app.storage.elasticsearch_client import get_es_client

        settings = get_settings()
        client = get_es_client()
        index = settings.elasticsearch_index_chunks
        exists = await client.indices.exists(index=index)
        if not exists:
            return {"reachable": True, "index": index, "exists": False}
        count = await client.count(index=index)
        return {
            "reachable": True,
            "index": index,
            "exists": True,
            "doc_count": count["count"],
        }
    except Exception as exc:
        return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}


async def _neo4j_state() -> dict[str, Any]:
    try:
        from app.storage.neo4j_client import run_query

        nodes = await run_query("MATCH (n) RETURN count(n) AS c")
        rels = await run_query("MATCH ()-[r]->() RETURN count(r) AS c")
        labels = await run_query(
            "MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS c ORDER BY c DESC"
        )
        types = await run_query(
            "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY c DESC"
        )
        return {
            "reachable": True,
            "node_count": nodes[0]["c"] if nodes else 0,
            "relationship_count": rels[0]["c"] if rels else 0,
            "labels": {row["l"]: row["c"] for row in labels},
            "relationship_types": {row["t"]: row["c"] for row in types},
        }
    except Exception as exc:
        return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}


async def _postgres_state() -> dict[str, Any]:
    try:
        from sqlalchemy import text

        from app.storage.postgres_client import get_session_factory

        factory = get_session_factory()
        async with factory() as session:
            rows = await session.execute(text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name"
            ))
            tables = [row[0] for row in rows]
            counts: dict[str, int] = {}
            for table in tables:
                # Nom issu du catalogue de la base, pas d'une entrée externe.
                result = await session.execute(text(f'SELECT count(*) FROM "{table}"'))
                counts[table] = int(result.scalar() or 0)
        return {"reachable": True, "tables": counts}
    except Exception as exc:
        return {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}


def _corpus_manifest_state() -> dict[str, Any]:
    """Rattache le manifeste de corpus (D04) au manifeste de banc."""
    path = ROOT / "metadata/corpus/manifest_corpus.json"
    if not path.exists():
        return {"exists": False, "path": str(path)}
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return {
        "exists": True,
        "path": "metadata/corpus/manifest_corpus.json",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "generated_at": data.get("generated_at"),
        "file_count": data.get("file_count"),
        "summary": data.get("summary"),
    }


# ── Jeu annoté et IDs gold ────────────────────────────────────────────────────

async def verify_gold(dataset_path: Path) -> dict[str, Any]:
    """
    Vérifie que chaque passage attendu par le jeu annoté existe dans les index.

    C'est la validation exigée par F01. Sans elle, une réindexation rend les
    `relevant_chunk_ids` caducs et toutes les métriques de pertinence tombent à
    zéro sans qu'aucune erreur ne soit signalée : l'intersection entre les
    résultats et le gold est vide, ce qui est arithmétiquement correct et
    expérimentalement faux.
    """
    raw = dataset_path.read_bytes()
    dataset = json.loads(raw.decode("utf-8"))
    queries = dataset["queries"] if isinstance(dataset, dict) else dataset

    gold_ids: set[str] = set()
    per_query: list[dict[str, Any]] = []
    for item in queries:
        ids = list(item.get("relevant_chunk_ids") or [])
        gold_ids.update(ids)
        per_query.append({
            "id": item.get("id"),
            "language": item.get("language"),
            "gold_chunk_ids": ids,
            "relevant_articles": item.get("relevant_articles", []),
            "gold_keyword_count": len(item.get("gold_answer_keywords") or []),
        })

    report: dict[str, Any] = {
        "path": str(dataset_path.relative_to(ROOT)) if dataset_path.is_relative_to(ROOT) else str(dataset_path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "query_count": len(queries),
        "gold_chunk_id_count": len(gold_ids),
        "queries_without_gold": [q["id"] for q in per_query if not q["gold_chunk_ids"]],
        "per_query": per_query,
    }

    report["milvus"] = _check_ids_milvus(sorted(gold_ids))
    report["elasticsearch"] = await _check_ids_elasticsearch(sorted(gold_ids))

    missing = set()
    for backend in ("milvus", "elasticsearch"):
        found = report[backend].get("found_ids")
        if found is not None:
            missing |= gold_ids - set(found)
    report["missing_anywhere"] = sorted(missing)
    report["usable"] = (
        not missing
        and not report["queries_without_gold"]
        and report["milvus"].get("checked") is True
        and report["elasticsearch"].get("checked") is True
    )
    return report


def _check_ids_milvus(gold_ids: list[str]) -> dict[str, Any]:
    if not gold_ids:
        return {"checked": False, "reason": "aucun ID gold"}
    try:
        from app.storage.milvus_client import connect_milvus, ensure_collection

        connect_milvus()
        collection = ensure_collection()
        collection.load()
        found: list[str] = []
        # Par paquets : une expression `in [...]` de 200 UUID dépasse les
        # limites d'expression de Milvus.
        for batch in _batched(gold_ids, 40):
            quoted = ", ".join(f'"{identifier}"' for identifier in batch)
            rows = collection.query(
                expr=f"chunk_id in [{quoted}]", output_fields=["chunk_id"], limit=len(batch)
            )
            found.extend(row["chunk_id"] for row in rows)
        return {
            "checked": True,
            "found": len(set(found)),
            "expected": len(gold_ids),
            "found_ids": sorted(set(found)),
        }
    except Exception as exc:
        return {"checked": False, "error": f"{type(exc).__name__}: {exc}"}


async def _check_ids_elasticsearch(gold_ids: list[str]) -> dict[str, Any]:
    if not gold_ids:
        return {"checked": False, "reason": "aucun ID gold"}
    try:
        from app.core.config import get_settings
        from app.storage.elasticsearch_client import get_es_client

        settings = get_settings()
        client = get_es_client()
        index = settings.elasticsearch_index_chunks
        if not await client.indices.exists(index=index):
            return {"checked": False, "reason": f"index absent : {index}"}

        found: list[str] = []
        for batch in _batched(gold_ids, 100):
            response = await client.search(
                index=index,
                size=len(batch),
                query={"terms": {"chunk_id": batch}},
                _source=["chunk_id"],
            )
            found.extend(hit["_source"]["chunk_id"] for hit in response["hits"]["hits"])
        return {
            "checked": True,
            "found": len(set(found)),
            "expected": len(gold_ids),
            "found_ids": sorted(set(found)),
        }
    except Exception as exc:
        return {"checked": False, "error": f"{type(exc).__name__}: {exc}"}


def _batched(items: list[str], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


# ── Assemblage ────────────────────────────────────────────────────────────────

async def build_manifest(dataset_path: Optional[Path]) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "kind": "govai2.bench.manifest",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "action_ids": ["F01", "F02", "F04"],
        "code": collect_code_state(),
        "hardware": collect_hardware(),
        "settings_effective": collect_effective_settings(),
        "models": await collect_models(),
        "data_state": await collect_data_state(),
        "environment_overrides": {
            name: mask_url_credentials(value)
            for name, value in sorted(os.environ.items())
            if name.startswith(("APP_", "LLM_", "EMBEDDING_", "RERANKER_", "RETRIEVAL_",
                                "MILVUS_", "ELASTICSEARCH_", "NEO4J_", "WEB_SEARCH_",
                                "CHUNK_", "EVAL_", "BENCH_"))
            and not _is_secret_name(name)
        },
    }
    if dataset_path is not None:
        manifest["gold"] = await verify_gold(dataset_path)
    manifest["fingerprint"] = _fingerprint(manifest)
    await _close_connections()
    return manifest


async def _close_connections() -> None:
    """
    Referme les clients ouverts.

    Sans cela, le script se termine sur des avertissements « Unclosed client
    session » qui noient la sortie utile — et un manifeste dont on ne lit plus
    les conclusions ne sert à rien.
    """
    for closer in (
        "app.storage.elasticsearch_client:close_es_client",
        "app.storage.neo4j_client:close_neo4j",
        "app.storage.postgres_client:close_postgres",
    ):
        module_name, function_name = closer.split(":")
        try:
            module = __import__(module_name, fromlist=[function_name])
            await getattr(module, function_name)()
        except Exception:
            pass
    try:
        from app.storage.milvus_client import disconnect_milvus

        disconnect_milvus()
    except Exception:
        pass


def _fingerprint(manifest: dict[str, Any]) -> str:
    """
    Empreinte des seuls éléments dont dépend un résultat.

    Horodatage, mémoire disponible et compteurs d'utilisation sont exclus : ils
    varient d'une minute à l'autre sans changer ce qui est mesuré. Deux
    exécutions de même empreinte sont comparables ; des empreintes différentes
    signalent qu'un paramètre a bougé entre les deux.
    """
    relevant = {
        "revision": manifest["code"]["revision"],
        "dirty": manifest["code"]["dirty"],
        "settings": {
            name: value
            for name, value in manifest["settings_effective"].items()
            if not isinstance(value, dict)
        },
        "llm": manifest["models"].get("llm_declared"),
        "embedding": manifest["models"].get("embedding_declared"),
        "reranker": manifest["models"].get("reranker_declared"),
        "digests": {
            name: info.get("digest")
            for name, info in (manifest["models"].get("ollama_served") or {}).items()
        },
        "milvus_entities": manifest["data_state"]["milvus"].get("num_entities"),
        "es_docs": manifest["data_state"]["elasticsearch"].get("doc_count"),
        "gold_sha256": (manifest.get("gold") or {}).get("sha256"),
    }
    payload = json.dumps(relevant, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


# ── Rapport console ───────────────────────────────────────────────────────────

def print_summary(manifest: dict[str, Any]) -> None:
    code = manifest["code"]
    hardware = manifest["hardware"]
    models = manifest["models"]
    data = manifest["data_state"]

    print("\n── Manifeste de gel ────────────────────────────────────────")
    print(f"  empreinte    : {manifest['fingerprint'][:16]}")
    print(f"  révision     : {(code['revision'] or 'inconnue')[:12]} ({code['branch']})"
          + ("  ARBRE MODIFIÉ" if code["dirty"] else ""))
    if code["dirty"]:
        print(f"                 {code['modified_count']} entrées non validées — "
              "cette mesure n'est pas rejouable depuis le dépôt")

    print(f"  exécution    : {'dans un conteneur' if hardware['in_container'] else 'sur l’hôte'}")
    limits = hardware.get("cgroup_limits") or {}
    if limits.get("memory_max"):
        print(f"  plafonds     : {limits['memory_max'] / 2**30:.2f} Gio"
              + (f" · {limits['cpu_effective']} CPU" if limits.get("cpu_effective") else ""))
    if hardware.get("ram_total_bytes"):
        print(f"  RAM visible  : {hardware['ram_total_bytes'] / 2**30:.2f} Gio "
              f"({hardware['ram_available_bytes'] / 2**30:.2f} Gio disponibles)")
    if hardware.get("disk_free_bytes"):
        print(f"  disque libre : {hardware['disk_free_bytes'] / 2**30:.1f} Gio")
    gpu = hardware.get("gpu") or {}
    if gpu.get("available"):
        print(f"  GPU          : {gpu['name']} · {gpu['vram_total_mib']} Mio · pilote {gpu['driver']}")
    torch_info = hardware.get("torch") or {}
    if torch_info.get("installed"):
        print(f"  torch        : {torch_info['version']} · CUDA compilé={torch_info['cuda_compiled']} "
              f"· CUDA disponible={torch_info['cuda_available']}")

    print(f"  LLM          : {models['llm_declared']} "
          f"({'servi' if models.get('llm_present') else 'ABSENT ou injoignable'})")
    print(f"  embedding    : {models['embedding_declared']} "
          f"({'servi' if models.get('embedding_present') else 'ABSENT ou injoignable'})")
    cache = models.get("reranker_cache") or {}
    print(f"  reranker     : {models['reranker_declared']} sur {models['reranker_device_declared']} "
          f"(poids en cache : {'oui' if cache.get('weight_files') else 'non'})")

    for name, label in (("milvus", "Milvus"), ("elasticsearch", "Elasticsearch"),
                        ("neo4j", "Neo4j"), ("postgres", "PostgreSQL")):
        block = data.get(name) or {}
        if not block.get("reachable"):
            print(f"  {label:<13}: INJOIGNABLE — {block.get('error', '')[:70]}")
        elif name == "milvus":
            print(f"  {label:<13}: {block.get('num_entities')} passages")
        elif name == "elasticsearch":
            print(f"  {label:<13}: {block.get('doc_count', 'index absent')} documents")
        elif name == "neo4j":
            print(f"  {label:<13}: {block.get('node_count')} nœuds, "
                  f"{block.get('relationship_count')} relations")
        else:
            total = sum((block.get("tables") or {}).values())
            print(f"  {label:<13}: {len(block.get('tables') or {})} tables, {total} lignes")

    coherence = data.get("coherence") or {}
    if coherence.get("comparable") and not coherence.get("aligned"):
        print(f"\n  ATTENTION (I03) : {coherence['note']}")

    gold = manifest.get("gold")
    if gold:
        print(f"\n  jeu annoté   : {gold['path']}")
        print(f"                 {gold['query_count']} questions · "
              f"{gold['gold_chunk_id_count']} passages gold distincts")
        for backend, label in (("milvus", "Milvus"), ("elasticsearch", "Elasticsearch")):
            block = gold[backend]
            if block.get("checked"):
                print(f"                 {label:<14} {block['found']}/{block['expected']} IDs retrouvés")
            else:
                print(f"                 {label:<14} non vérifié — "
                      f"{block.get('error') or block.get('reason')}")
        if gold["queries_without_gold"]:
            print(f"                 questions sans gold : {gold['queries_without_gold']}")
        if gold["missing_anywhere"]:
            print(f"                 {len(gold['missing_anywhere'])} IDs gold INTROUVABLES")


def _explain_refusal(gold: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if gold["missing_anywhere"]:
        reasons.append(
            f"{len(gold['missing_anywhere'])} passages gold sur "
            f"{gold['gold_chunk_id_count']} sont absents des index. Les métriques "
            "de pertinence se calculeraient sur une intersection vide et "
            "publieraient des zéros. Exemples : "
            + ", ".join(gold["missing_anywhere"][:3])
        )
    if gold["queries_without_gold"]:
        reasons.append(
            "questions sans passage gold : "
            + ", ".join(str(identifier) for identifier in gold["queries_without_gold"])
        )
    for backend, label in (("milvus", "Milvus"), ("elasticsearch", "Elasticsearch")):
        block = gold[backend]
        if not block.get("checked"):
            reasons.append(
                f"vérification {label} impossible — {block.get('error') or block.get('reason')}. "
                "Un index injoignable produit un score nul indiscernable d'une "
                "contre-performance du système."
            )
    return reasons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F01 — Manifeste de gel du banc de mesure GOV-AI 2.0"
    )
    parser.add_argument(
        "--dataset", default="eval/datasets/qa_bilingual_annotated.json",
        help="Jeu annoté dont les IDs gold doivent être vérifiés",
    )
    parser.add_argument("--no-gold", action="store_true", help="Ne pas vérifier les IDs gold")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Dossier de sortie des manifestes")
    parser.add_argument("--label", default=None, help="Étiquette ajoutée au nom du fichier")
    parser.add_argument(
        "--no-strict", action="store_true",
        help="Écrire le manifeste et sortir en 0 même si les IDs gold manquent",
    )
    return parser.parse_args()


def main() -> int:
    _force_utf8_stdout()
    args = parse_args()

    dataset_path: Optional[Path] = None
    if not args.no_gold:
        dataset_path = Path(args.dataset)
        if not dataset_path.is_absolute():
            dataset_path = ROOT / dataset_path
        if not dataset_path.exists():
            print(f"ERREUR : jeu annoté introuvable : {dataset_path}", file=sys.stderr)
            return 2

    manifest = asyncio.run(build_manifest(dataset_path))

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.label}" if args.label else ""
    path = out_dir / f"manifeste_{stamp}{suffix}.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    latest = out_dir / "manifeste_courant.json"
    latest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print_summary(manifest)
    print(f"\n  manifeste écrit : {path}")
    print(f"  copie courante  : {latest}")

    gold = manifest.get("gold")
    if gold and not gold["usable"]:
        reasons = _explain_refusal(gold)
        print("\n  ── LE BANC N'EST PAS PRÊT ──")
        for reason in reasons:
            print(f"  · {reason}")
        print("\n  Corriger avant toute mesure : réindexer le corpus puis régénérer les")
        print("  `relevant_chunk_ids` du jeu annoté, ou désigner les passages par")
        print("  localisateur stable (document + article) plutôt que par UUID d'ingestion.")
        if not args.no_strict:
            print("\n  Interruption (F01). Utiliser --no-strict pour passer outre en connaissance de cause.")
            return 1

    print("\n  Banc prêt : les passages gold sont tous présents.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
