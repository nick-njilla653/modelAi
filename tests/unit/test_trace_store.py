"""
GOV-AI 2.0 — Tests des traces recalculables (F04).

La validation inscrite au registre pour F04 est : « recalculer toutes les
métriques à partir des traces seules ; test avec résultat vide et repli RRF ».
Ces deux cas limites sont couverts ici, parce que ce sont eux qui faisaient
publier des chiffres faux : un classement vide donnait zéro sans dire pourquoi,
et un repli RRF était présenté comme un reranking.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pytest

from app.core.instrumentation import RunProbe
from app.core.trace_store import build_trace, chunk_to_trace, write_trace


# ── Doublures minimales : la trace se construit par lecture d'attributs ───────

@dataclass
class FakeChunk:
    chunk_id: str
    doc_id: str = "doc-1"
    content: str = "Le crime ou délit flagrant est celui qui se commet actuellement."
    source: str = "Code de Procédure Pénale.pdf"
    page: Optional[int] = 12
    chunk_index: int = 3
    language: str = "fr"
    dense_score: Optional[float] = 0.81
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = 0.032
    rerank_score: Optional[float] = 4.2
    final_score: float = 3.65
    metadata: dict[str, Any] = field(default_factory=lambda: {
        "article_ref": "Article 103", "doc_type": "loi",
        "institution": "assemblee_nationale", "jurisdiction": "civil_law",
    })


@dataclass
class FakeCitation:
    source: str = "Code de Procédure Pénale.pdf"
    article: Optional[str] = "Article 103"
    page: Optional[int] = 12
    chunk_id: Optional[str] = "c-1"
    excerpt: str = "se commet actuellement"
    confidence: Optional[float] = 0.9


@dataclass
class FakeResponse:
    answer: str = "Un crime flagrant se commet actuellement [Source: Code de Procédure Pénale.pdf]."
    citations: list = field(default_factory=lambda: [FakeCitation()])
    warnings: list = field(default_factory=list)
    safety_flags: list = field(default_factory=list)


@dataclass
class FakeRequest:
    query: str = "Qu'est-ce qu'un crime ou délit flagrant ?"
    language: str = "fr"
    profile: str = "citizen"
    session_id: Optional[str] = None
    web_search: Optional[bool] = False
    juridical_system: Optional[str] = None


@dataclass
class FakeState:
    request: FakeRequest = field(default_factory=FakeRequest)
    trace_id: str = "trace-1"
    language: str = "fr"
    intent: str = "normative"
    profile: str = "citizen"
    entities: list = field(default_factory=lambda: ["flagrant"])
    safety_flags: list = field(default_factory=list)
    action_plan: list = field(default_factory=lambda: ["HYBRID_RAG", "KNOWLEDGE_GRAPH"])
    session_context: str = ""
    retrieved_chunks: list = field(default_factory=lambda: [FakeChunk("c-1"), FakeChunk("c-2")])
    retrieval_score: float = 0.72
    kg_context_str: str = "Article 103 — Code de Procédure Pénale"
    kg_evidence: list = field(default_factory=lambda: [{"type": "article", "ref": "103"}])
    web_context_str: str = ""
    web_results: list = field(default_factory=list)
    survey_outline: str = ""
    session_chunks: int = 0
    response: Any = field(default_factory=FakeResponse)
    confidence_score: float = 0.72
    escalation_needed: bool = False


def _probe_report(**attributes: Any) -> dict[str, Any]:
    probe = RunProbe(trace_id="trace-1")
    with probe.stage("agir"):
        with probe.stage("retrieval.sparse") as payload:
            payload["resultats"] = 20
        with probe.stage("retrieval.dense.search") as payload:
            payload["resultats"] = 20
        with probe.stage("retrieval.fusion"):
            pass
        with probe.stage("rerank.predict"):
            pass
    with probe.stage("generation.llm"):
        pass
    probe.set(**attributes)
    return probe.finish()


# ── Complétude de la trace ────────────────────────────────────────────────────

def test_trace_conserve_tous_les_scores_intermediaires():
    """
    Les cinq scores doivent être présents, None compris.

    L'absence de `rerank` sur un passage est l'information qui prouve que le
    cross-encoder n'est pas passé par là : la remplacer par un zéro la perdrait.
    """
    record = chunk_to_trace(FakeChunk("c-1"))
    assert set(record["scores"]) == {"dense", "sparse", "rrf", "rerank", "final"}
    assert record["scores"]["sparse"] is None
    assert record["scores"]["rerank"] == 4.2


def test_trace_conserve_le_texte_entier_par_defaut():
    """Sans le texte, aucun score d'ancrage ne peut être recalculé hors ligne."""
    chunk = FakeChunk("c-1", content="x" * 5000)
    entier = chunk_to_trace(chunk, context_chars=0)
    assert len(entier["content"]) == 5000
    assert entier["content_truncated"] is False

    tronque = chunk_to_trace(chunk, context_chars=100)
    assert len(tronque["content"]) == 100
    assert tronque["content_truncated"] is True
    # La longueur réelle reste connue même tronquée.
    assert tronque["content_chars"] == 5000


def test_trace_permet_de_recalculer_le_classement():
    trace = build_trace(FakeState(), _probe_report(reranker_applique=True))
    ranking = trace["retrieval"]["ranking"]
    assert [entry["chunk_id"] for entry in ranking] == ["c-1", "c-2"]
    assert trace["retrieval"]["parameters"]["rrf_k"] is not None


def test_trace_separe_les_trois_sources_de_contexte():
    """
    Corpus, graphe et web comptés séparément.

    Les additionner interdirait de mesurer l'apport de chacun — ce que les
    essais E5, E6 et E7 ont précisément pour objet.
    """
    trace = build_trace(FakeState(), _probe_report())
    sources = trace["context_sources"]
    assert sources["corpus_chars"] > 0
    assert sources["graph_context_chars"] > 0
    assert sources["web_context_chars"] == 0
    assert sources["graph_evidence_count"] == 1


def test_trace_nomme_la_provenance_du_score_de_confiance():
    """
    Le score ne doit pas pouvoir se lire comme un groundedness.

    L'orchestrateur recopie aujourd'hui le score de recherche (action G01) ;
    la trace doit le dire pour que personne ne publie ce chiffre comme une
    mesure d'ancrage.
    """
    trace = build_trace(FakeState(), _probe_report())
    verification = trace["verification"]
    assert "score de recherche" in verification["confidence_source"]
    assert verification["calibrated"] is False


# ── Cas limites exigés par la validation de F04 ───────────────────────────────

def test_cas_limite_classement_vide():
    state = FakeState()
    state.retrieved_chunks = []
    state.retrieval_score = 0.0
    trace = build_trace(state, _probe_report())

    assert trace["retrieval"]["returned_count"] == 0
    assert trace["retrieval"]["ranking"] == []
    assert trace["context_sources"]["corpus_chars"] == 0
    # La trace existe quand même : une abstention est un résultat mesurable.
    assert trace["trace_id"] == "trace-1"


def test_cas_limite_repli_rrf_est_distingue_du_reranking():
    """
    Un classement RRF présenté comme reclassé est un résultat faux.

    C'est ce qui permettait de publier une mesure « B3 » obtenue sans
    cross-encoder : la trace doit porter le repli et sa raison.
    """
    applique = build_trace(FakeState(), _probe_report(
        reranker_applique=True, reranker_max_length=512, reranker_candidats=20,
    ))
    assert applique["modules"]["reranker"]["statut"] == "applique"
    assert applique["modules"]["reranker"]["applique"] is True

    repli = build_trace(FakeState(), _probe_report(
        reranker_applique=False,
        reranker_repli="rrf",
        reranker_raison="délai de chargement dépassé (45 s)",
    ))
    reranker = repli["modules"]["reranker"]
    assert reranker["statut"] == "repli_rrf"
    assert reranker["applique"] is False
    assert "45 s" in reranker["raison_repli"]


def test_modules_distinguent_echec_et_absence_de_resultat():
    """
    « Le graphe n'a rien apporté » et « le graphe était injoignable » appellent
    des décisions opposées et ne doivent pas être confondus.
    """
    state = FakeState()
    state.kg_evidence = []
    sans_resultat = build_trace(state, _probe_report())["modules"]["knowledge_graph"]
    assert sans_resultat["statut"] == "non_sollicite"

    en_echec = build_trace(
        state, _probe_report(graph_failed="ServiceUnavailable: Neo4j injoignable")
    )["modules"]["knowledge_graph"]
    assert en_echec["statut"] == "en_echec"
    assert "Neo4j" in en_echec["erreur"]


def test_reponse_tronquee_est_signalee():
    """
    Une réponse coupée à num_predict est incomplète par construction.

    La juger sur sa complétude sans le savoir attribuerait au modèle une
    lacune qui vient du plafond de tokens.
    """
    trace = build_trace(FakeState(), _probe_report(
        ollama_reponse_tronquee=True, ollama_output_tokens=2048,
    ))
    assert trace["modules"]["generation"]["reponse_tronquee"] is True


def test_trace_porte_les_modeles_et_parametres():
    trace = build_trace(FakeState(), _probe_report())
    models = trace["models"]
    assert models["llm"]
    assert models["embedding"]
    assert models["reranker"]
    assert models["llm_num_ctx"] > 0


# ── Écriture ──────────────────────────────────────────────────────────────────

def test_ecriture_desactivee_ne_produit_rien(monkeypatch, tmp_path):
    from app.core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "bench_trace_enabled", False)
    assert write_trace({"kind": "test"}) is None


def test_ecriture_produit_une_ligne_json_par_trace(monkeypatch, tmp_path: Path):
    from app.core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "bench_trace_enabled", True)
    monkeypatch.setattr(settings, "bench_trace_path", str(tmp_path))
    monkeypatch.setattr(settings, "bench_run_label", "essai")

    trace = build_trace(FakeState(), _probe_report(reranker_applique=True))
    path = write_trace(trace)
    assert path is not None
    write_trace(trace)

    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    # Chaque ligne doit être lisible seule : une campagne interrompue laisse
    # un fichier exploitable.
    for line in lines:
        parsed = json.loads(line)
        assert parsed["kind"] == "govai2.query.trace"
        assert parsed["trace_id"] == "trace-1"


def test_echec_d_ecriture_ne_leve_pas(monkeypatch):
    """Perdre une trace est regrettable ; faire échouer une réponse serait pire."""
    from app.core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "bench_trace_enabled", True)
    monkeypatch.setattr(settings, "bench_trace_path", "\x00chemin/impossible")
    assert write_trace({"kind": "test"}) is None
