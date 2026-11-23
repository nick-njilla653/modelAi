"""
Tests unitaires — Service d'évaluation et mesure d'exactitude.

Ces tests portent sur ce qui décide des chiffres présentés : une mesure qui
récompense un refus, ou un rapport qui affiche « contrainte non respectée » pour
une génération jamais mesurée, produirait un justificatif faux.
"""
import pytest

from app.services.evaluation.evaluation_service import (
    EvaluationReport,
    EvaluationService,
    _first_relevant_rank,
)
from app.services.evaluation.generation_metrics import (
    GenerationMetrics,
    aggregate_generation_metrics,
    keyword_recall_score,
)


class TestRappelDesMotsCles:

    def test_ignore_casse_et_accents(self):
        """Le modèle écrit parfois « prorogee » pour « prorogée »."""
        answer = "La DETENTION peut etre PROROGEE par ordonnance motivee."
        assert keyword_recall_score(answer, ["prorogée", "ordonnance motivée"]) == 1.0

    def test_rappel_partiel(self):
        assert keyword_recall_score("Le délai est de six (6) mois.", ["six (6) mois", "prorogée"]) == 0.5

    def test_sans_mots_cles(self):
        assert keyword_recall_score("Une réponse.", []) == 0.0

    def test_apostrophe_typographique(self):
        assert keyword_recall_score("Le juge d’instruction décide.", ["juge d'instruction"]) == 1.0


class TestAgregation:

    def test_une_abstention_ne_gonfle_pas_la_qualite_mais_baisse_la_couverture(self):
        """
        Convention révisée au lot L1 (actions G03 et P03).

        Le risque que ce test gardait reste entier : un système qui se tait ne
        doit pas obtenir un bon score. Mais la réponse donnée était mauvaise —
        compter l'abstention comme un rappel de mots-clés nul mêle deux
        grandeurs. Le plan d'action prescrit la forme correcte :

            couverture = réponses délivrées / demandes
            risque     = réponses incorrectes / réponses délivrées

        La qualité est donc conditionnée à la délivrance, et l'abstention se lit
        dans la couverture. Un système muet obtient un risque excellent et une
        couverture déplorable : c'est le couple qu'il faut lire, et c'est ce que
        ce test vérifie désormais.
        """
        responses = [
            {"answer": "Le délai est de dix (10) jours.",
             "context_chunks": ["délai de dix (10) jours"],
             "retrieved_source_names": [], "language": "fr",
             "gold_keywords": ["dix (10) jours"]},
            # Aucun passage récupéré : abstention, non refus ni panne.
            {"answer": "", "context_chunks": [], "retrieved_source_names": [],
             "language": "fr", "gold_keywords": ["une année"]},
        ]
        metrics = aggregate_generation_metrics(responses)

        # La qualité ne porte que sur la réponse délivrée.
        assert metrics.num_responses == 2
        assert metrics.num_measurable == 1
        assert metrics.keyword_recall.macro.value == pytest.approx(1.0)

        # L'abstention est comptée, et elle fait tomber la couverture à 50 %.
        issues = metrics.outcomes
        assert issues["counts"]["abstention_faute_de_passages"] == 1
        assert issues["couverture"]["value"] == pytest.approx(0.5)
        assert issues["taux_abstention"]["value"] == pytest.approx(0.5)
        # Et aucun « taux de refus » global n'est publié (action G03).
        assert "refusal_rate" not in issues

    def test_rappel_expose_dans_le_rapport(self):
        """Le rappel figure dans le rapport, avec son dénominateur."""
        metrics = aggregate_generation_metrics([
            {"answer": "Le délai est de dix (10) jours.",
             "context_chunks": ["délai de dix (10) jours"],
             "retrieved_source_names": [], "language": "fr",
             "gold_keywords": ["dix (10) jours"]},
        ])
        published = metrics.to_dict()
        assert "keyword_recall" in published["proxies_lexicaux"]
        assert published["proxies_lexicaux"]["keyword_recall"]["macro"]["value"] == pytest.approx(1.0)


class TestRapport:

    def test_recherche_seule_sans_generation_ni_contraintes(self):
        """
        B0 à B3 ne génèrent rien : afficher des métriques de génération à zéro
        ferait lire « contrainte non respectée » là où rien n'a été mesuré.
        """
        data = EvaluationReport(baseline_id="B2", baseline_description="…", mode="retrieval").to_dict()
        assert data["generation"] is None
        assert data["constraints_met"] == {}
        assert "retrieval" in data["system"] and "end_to_end" not in data["system"]

    def test_bout_en_bout_expose_les_contraintes(self):
        """
        Les contraintes sont exposées, mais valent `None` sans annotation.

        Avant le lot L1, elles étaient tranchées à partir d'indicateurs
        lexicaux : la précision des citations se décidait sur une
        correspondance de noms de fichiers. `None` dit qu'il n'y a pas de
        mesure, ce qui est l'état réel avant le lot L5.
        """
        report = EvaluationReport(
            baseline_id="B4", baseline_description="…", mode="end_to_end",
            generation=aggregate_generation_metrics([
                {"answer": "Réponse citée [Source: a.pdf].",
                 "context_chunks": ["un contexte assez long pour produire des bigrammes"],
                 "retrieved_source_names": ["a.pdf"], "language": "fr"},
            ]),
        )
        data = report.to_dict()
        assert "end_to_end" in data["system"]
        assert "citation_precision_ge_95pct" in data["constraints_met"]
        assert data["constraints_met"]["citation_precision_ge_95pct"] is None
        assert data["constraints_met"]["groundedness_ge_95pct"] is None


class TestRangDuPremierBonPassage:

    def test_rang(self):
        assert _first_relevant_rank(["a", "b", "c"], {"c"}) == 3

    def test_absent(self):
        assert _first_relevant_rank(["a", "b"], {"z"}) is None


class TestBaselines:

    def test_baseline_inconnue_refusee(self):
        import asyncio
        with pytest.raises(ValueError):
            asyncio.run(EvaluationService().run_evaluation(baseline_id="B9"))

    def test_chaque_baseline_de_recherche_a_son_etape(self):
        """B0 à B3 doivent mesurer une étape distincte, pas cinq fois le pipeline."""
        from app.services.evaluation.evaluation_service import _STAGES
        assert _STAGES == {"B0": "bm25", "B1": "dense", "B2": "rrf", "B3": "rerank"}
