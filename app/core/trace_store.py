"""
GOV-AI 2.0 — F04 · Traces recalculables.

Écrit, pour chaque requête mesurée, tout ce qu'il faut pour recalculer ensuite
chaque métrique sans relancer le système : classements complets avec
identifiants et scores, contexte transmis au modèle, réponse produite,
citations, preuves du graphe, résultats web, versions des modèles et statut de
chaque module.

Registre d'actions : F04 (conserver des traces recalculables). Sa validation —
« recalculer toutes les métriques à partir des traces seules ; test avec
résultat vide et repli RRF » — est exécutée par
`scripts/bench/recompute_from_traces.py` et par `tests/test_trace_store.py`.

## Le critère qui gouverne ce module

Une trace est suffisante si, l'ayant seule, on peut répondre à :
  - quels passages ont été renvoyés, dans quel ordre, avec quels scores à
    chaque étape (dense, lexical, RRF, reranker, final) ?
  - le reranker a-t-il été appliqué, ou le système a-t-il replié sur RRF ?
  - quel texte exact le modèle a-t-il reçu ?
  - quelles assertions la réponse cite-t-elle, et vers quoi ?
  - sous quels modèles, paramètres et plafonds tout cela s'est-il passé ?

Tout champ qui ne sert aucune de ces questions n'a pas sa place ici ; tout
champ qui en sert une n'est jamais abrégé par défaut.

## Format

Un fichier JSON Lines par campagne (`traces_<étiquette>_<date>.jsonl`), une
ligne par requête. JSON Lines parce qu'une campagne B4 de 100 requêtes s'écrit
au fil de l'eau : un essai interrompu à la 60ᵉ requête laisse 60 traces
exploitables, là où un tableau JSON unique laisserait un fichier tronqué.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)

#: Verrou de processus : plusieurs requêtes concurrentes écrivent dans le même
#: fichier. L'écriture ligne par ligne sous verrou évite les lignes entrelacées,
#: qui rendraient le fichier illisible pour le recalcul.
_write_lock = threading.Lock()
_current_file: Optional[Path] = None


def _trace_file(path_root: Path, label: str) -> Path:
    """
    Fichier de la campagne en cours : un par jour et par étiquette.

    Le PID figure dans le nom : deux processus applicatifs mesurés en même
    temps produiraient sinon des lignes mêlées, et la consigne du banc est
    précisément de n'en mesurer qu'un à la fois — un nom par PID rend une
    violation de cette consigne visible dans la liste des fichiers.
    """
    global _current_file
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = f"_{label}" if label else ""
    candidate = path_root / f"traces{suffix}_{stamp}_pid{os.getpid()}.jsonl"
    _current_file = candidate
    return candidate


def current_trace_file() -> Optional[Path]:
    """Dernier fichier de trace écrit par ce processus."""
    return _current_file


def chunk_to_trace(chunk: Any, context_chars: int = 0) -> dict[str, Any]:
    """
    Réduit un passage à ce qui permet de recalculer une métrique.

    Tous les scores intermédiaires sont conservés, y compris ceux qui valent
    None : l'absence de `rerank_score` sur un passage est l'information qui
    prouve que le reranker n'est pas passé par là.
    """
    metadata = getattr(chunk, "metadata", None) or {}
    content = getattr(chunk, "content", "") or ""
    record: dict[str, Any] = {
        "chunk_id": getattr(chunk, "chunk_id", None),
        "doc_id": getattr(chunk, "doc_id", None),
        "source": getattr(chunk, "source", None),
        "page": getattr(chunk, "page", None),
        "chunk_index": getattr(chunk, "chunk_index", None),
        "language": _enum_value(getattr(chunk, "language", None)),
        "article_ref": metadata.get("article_ref") or None,
        "doc_type": metadata.get("doc_type") or None,
        "institution": metadata.get("institution") or None,
        "jurisdiction": metadata.get("jurisdiction") or None,
        "scores": {
            "dense": getattr(chunk, "dense_score", None),
            "sparse": getattr(chunk, "sparse_score", None),
            "rrf": getattr(chunk, "rrf_score", None),
            "rerank": getattr(chunk, "rerank_score", None),
            "final": getattr(chunk, "final_score", None),
        },
        "content_chars": len(content),
    }
    # context_chars == 0 conserve le passage entier. C'est le réglage du banc :
    # sans le texte, un score de groundedness ne peut pas être recalculé hors
    # ligne, et la trace cesse de remplir son office.
    record["content"] = content if context_chars <= 0 else content[:context_chars]
    record["content_truncated"] = context_chars > 0 and len(content) > context_chars
    return record


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def build_trace(
    state: Any,
    probe_report: dict[str, Any],
    manifest_fingerprint: Optional[str] = None,
    context_chars: int = 0,
) -> dict[str, Any]:
    """
    Assemble la trace d'une requête à partir de l'état de l'orchestrateur.

    `manifest_fingerprint` rattache la trace au manifeste de gel produit par
    F01 : une trace sans manifeste dit ce qui s'est passé, pas dans quelles
    conditions, et deux campagnes ne sont comparables que si leurs empreintes
    concordent.
    """
    from app.core.config import get_settings

    settings = get_settings()
    request = state.request
    response = getattr(state, "response", None)

    chunks = list(getattr(state, "retrieved_chunks", []) or [])
    citations = list(getattr(response, "citations", []) or []) if response else []

    trace: dict[str, Any] = {
        "kind": "govai2.query.trace",
        "schema_version": 1,
        "trace_id": getattr(state, "trace_id", None),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "manifest_fingerprint": manifest_fingerprint,
        "run_label": settings.bench_run_label or None,

        "request": {
            "query": request.query,
            "query_chars": len(request.query),
            "language_requested": _enum_value(getattr(request, "language", None)),
            "profile_requested": _enum_value(getattr(request, "profile", None)),
            "session_id": str(getattr(request, "session_id", "") or "") or None,
            "web_search_requested": getattr(request, "web_search", None),
            "juridical_system": _enum_value(getattr(request, "juridical_system", None)),
        },

        # Ce que PERCEVOIR et COMPRENDRE ont établi : une erreur de routage
        # explique une mauvaise réponse mieux que n'importe quel score.
        "understanding": {
            "language_detected": _enum_value(getattr(state, "language", None)),
            "intent_detected": _enum_value(getattr(state, "intent", None)),
            "profile_resolved": _enum_value(getattr(state, "profile", None)),
            "entities": list(getattr(state, "entities", []) or []),
            "safety_flags": [_enum_value(f) for f in (getattr(state, "safety_flags", []) or [])],
            "action_plan": list(getattr(state, "action_plan", []) or []),
            "session_context_chars": len(getattr(state, "session_context", "") or ""),
        },

        # Classement complet, dans l'ordre transmis au modèle.
        "retrieval": {
            "returned_count": len(chunks),
            "retrieval_score": getattr(state, "retrieval_score", None),
            "ranking": [chunk_to_trace(chunk, context_chars) for chunk in chunks],
            "session_chunks": getattr(state, "session_chunks", 0),
            "parameters": {
                "dense_top_k": settings.retrieval_dense_top_k,
                "sparse_top_k": settings.retrieval_sparse_top_k,
                "final_top_k": settings.retrieval_final_top_k,
                "reranker_top_k": settings.reranker_top_k,
                "rrf_k": settings.rrf_k,
                "weight_score": settings.reranker_weight_score,
                "weight_meta": settings.reranker_weight_meta,
            },
        },

        # Les trois sources de contexte restent séparées : leur statut
        # probatoire diffère, et les additionner interdirait de mesurer
        # l'apport de chacune (essais E5, E6, E7).
        "context_sources": {
            "corpus_chars": sum(len(getattr(c, "content", "") or "") for c in chunks),
            "graph_context_chars": len(getattr(state, "kg_context_str", "") or ""),
            "graph_evidence_count": len(getattr(state, "kg_evidence", []) or []),
            "graph_evidence": _serialize_evidence(getattr(state, "kg_evidence", []) or []),
            "web_context_chars": len(getattr(state, "web_context_str", "") or ""),
            "web_results": _serialize_web(getattr(state, "web_results", []) or []),
            "survey_outline_chars": len(getattr(state, "survey_outline", "") or ""),
        },

        "generation": {
            "answer": getattr(response, "answer", None) if response else None,
            "answer_chars": len(getattr(response, "answer", "") or "") if response else 0,
            "citation_count": len(citations),
            "citations": [_serialize_citation(citation) for citation in citations],
            "warnings": list(getattr(response, "warnings", []) or []) if response else [],
            "response_safety_flags": (
                [_enum_value(f) for f in (getattr(response, "safety_flags", []) or [])]
                if response else []
            ),
        },

        "verification": {
            "confidence_score": getattr(state, "confidence_score", None),
            # Nommer la provenance du score interdit de le lire comme un
            # groundedness : l'orchestrateur recopie aujourd'hui le score de
            # recherche (action G01 du registre, lot L1).
            "confidence_source": "copie du score de recherche (state.retrieval_score)",
            "escalation_needed": getattr(state, "escalation_needed", None),
            "confidence_threshold": settings.confidence_threshold,
            "escalation_threshold": settings.escalation_threshold,
            "calibrated": False,
        },

        # Statut de chaque module : ce qui distingue « le graphe n'a rien
        # apporté » de « le graphe était injoignable ».
        "modules": _module_statuses(state, probe_report),

        "models": {
            "llm": settings.llm_model,
            "llm_num_ctx": settings.llm_num_ctx,
            "llm_max_tokens": settings.llm_max_tokens,
            "llm_temperature": settings.llm_temperature,
            "embedding": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "reranker": settings.reranker_model,
            "reranker_device": settings.reranker_device,
        },

        "timing": probe_report,
    }
    return trace


def _module_statuses(state: Any, probe_report: dict[str, Any]) -> dict[str, Any]:
    """
    Dit pour chaque module s'il a été sollicité, s'il a répondu, et sinon
    pourquoi.

    L'audit relève qu'« un appel KNOWLEDGE_GRAPH sans preuve utile n'est pas
    compté comme succès ». Distinguer « non sollicité », « sollicité sans
    résultat » et « en échec » est la condition pour ne pas compter un échec
    comme une abstention.
    """
    attributes = probe_report.get("attributes") or {}
    measured = set((probe_report.get("durations_by_stage_ms") or {}).keys())
    plan = [str(step) for step in (getattr(state, "action_plan", []) or [])]

    def _status(stage_name: str, planned: bool, produced: bool,
                failure: Optional[str]) -> dict[str, Any]:
        if failure:
            outcome = "en_echec"
        elif stage_name in measured:
            outcome = "sollicite_avec_resultat" if produced else "sollicite_sans_resultat"
        else:
            outcome = "non_sollicite"
        return {
            "planifie": planned,
            "mesure": stage_name in measured,
            "resultat": produced,
            "statut": outcome,
            "erreur": failure,
        }

    reranker_applied = attributes.get("reranker_applique")
    return {
        "retrieval_dense": _status(
            "retrieval.dense.search",
            True,
            any(
                (entry.get("detail") or {}).get("resultats", 0) > 0
                for entry in (probe_report.get("stages") or [])
                if entry["name"] == "retrieval.dense.search"
            ),
            attributes.get("dense_failed") or attributes.get("dense_unavailable"),
        ),
        "retrieval_sparse": _status(
            "retrieval.sparse",
            True,
            any(
                (entry.get("detail") or {}).get("resultats", 0) > 0
                for entry in (probe_report.get("stages") or [])
                if entry["name"] == "retrieval.sparse"
            ),
            None,
        ),
        "reranker": {
            "planifie": True,
            "mesure": "rerank.predict" in measured,
            "applique": bool(reranker_applied),
            "repli": attributes.get("reranker_repli"),
            "raison_repli": attributes.get("reranker_raison"),
            "statut": (
                "applique" if reranker_applied
                else "repli_rrf" if reranker_applied is False
                else "non_sollicite"
            ),
            "max_length": attributes.get("reranker_max_length"),
            "candidats": attributes.get("reranker_candidats"),
        },
        "knowledge_graph": _status(
            "graph.enrich",
            any("KNOWLEDGE_GRAPH" in step for step in plan),
            bool(getattr(state, "kg_evidence", []) or []),
            attributes.get("graph_failed"),
        ),
        "web_search": _status(
            "web.search",
            any("WEB" in step.upper() for step in plan),
            bool(getattr(state, "web_results", []) or []),
            attributes.get("web_failed"),
        ),
        "generation": {
            "planifie": True,
            "mesure": "generation.llm" in measured or bool(attributes.get("generation_stream")),
            "stream": bool(attributes.get("generation_stream")),
            "tokens_sortie": attributes.get("ollama_output_tokens"),
            "tokens_par_seconde": attributes.get("ollama_tokens_par_seconde"),
            "essai_froid": attributes.get("ollama_essai_froid"),
            "reponse_tronquee": attributes.get("ollama_reponse_tronquee", False),
        },
    }


def _serialize_citation(citation: Any) -> dict[str, Any]:
    return {
        "source": getattr(citation, "source", None),
        "article": getattr(citation, "article", None),
        "page": getattr(citation, "page", None),
        "chunk_id": getattr(citation, "chunk_id", None),
        "excerpt_chars": len(getattr(citation, "excerpt", "") or ""),
        "excerpt": getattr(citation, "excerpt", None),
        "confidence": getattr(citation, "confidence", None),
    }


def _serialize_evidence(evidence: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for item in evidence[:50]:
        if isinstance(item, dict):
            serialized.append(item)
        elif hasattr(item, "model_dump"):
            serialized.append(item.model_dump(mode="json"))
        else:
            serialized.append({"repr": str(item)[:500]})
    return serialized


def _serialize_web(results: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for item in results[:20]:
        if not isinstance(item, dict):
            serialized.append({"repr": str(item)[:300]})
            continue
        serialized.append({
            "url": item.get("url"),
            "title": item.get("title"),
            "domain": item.get("domain") or item.get("source"),
            "snippet_chars": len(item.get("snippet") or item.get("content") or ""),
        })
    return serialized


def write_trace(trace: dict[str, Any]) -> Optional[Path]:
    """
    Ajoute une trace au fichier de la campagne.

    Toute erreur d'écriture est journalisée et avalée : perdre une trace est
    regrettable, faire échouer la réponse d'un usager parce qu'un disque est
    plein ne l'est pas moins et serait pire.
    """
    from app.core.config import get_settings

    settings = get_settings()
    if not settings.bench_trace_enabled:
        return None

    try:
        root = Path(settings.bench_trace_path)
        root.mkdir(parents=True, exist_ok=True)
        path = _trace_file(root, settings.bench_run_label)
        line = json.dumps(trace, ensure_ascii=False, default=str)
        with _write_lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return path
    except Exception as exc:
        logger.warning("trace_write_failed", error=str(exc))
        return None


def record(
    state: Any,
    probe_report: dict[str, Any],
    manifest_fingerprint: Optional[str] = None,
) -> Optional[Path]:
    """Construit puis écrit la trace d'une requête, si le banc est actif."""
    from app.core.config import get_settings

    settings = get_settings()
    if not settings.bench_trace_enabled:
        return None
    try:
        trace = build_trace(
            state,
            probe_report,
            manifest_fingerprint=manifest_fingerprint,
            context_chars=settings.bench_trace_context_chars,
        )
    except Exception as exc:
        logger.warning("trace_build_failed", error=str(exc))
        return None
    return write_trace(trace)


def load_manifest_fingerprint() -> Optional[str]:
    """
    Empreinte du manifeste de gel courant, s'il existe.

    Lue une fois et mémorisée : relire le manifeste à chaque requête
    ajouterait une lecture disque à une mesure de latence.
    """
    global _manifest_fingerprint
    if _manifest_fingerprint is not _UNSET:
        return _manifest_fingerprint

    path = Path("metadata/bench/manifeste_courant.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        _manifest_fingerprint = data.get("fingerprint")
    except Exception:
        _manifest_fingerprint = None
    return _manifest_fingerprint


_UNSET = object()
_manifest_fingerprint: Any = _UNSET
