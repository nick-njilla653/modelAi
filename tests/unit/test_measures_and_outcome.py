"""
GOV-AI 2.0 — Tests des conventions de mesure (P03) et de la classification (G03).

Le plan d'action énumère les cas que les indicateurs doivent savoir
distinguer : « réponse vide, absence d'assertions, synonymie sans bigrammes
communs, négation à fort recouvrement lexical, article incorrect dans le bon
document, citation sans localisateur, panne technique et refus explicite. Ces
exemples doivent prouver que les indicateurs distinguent les situations avant
de produire les nouveaux tableaux. »

Ce fichier est cette preuve. Deux des cas sont des **échecs connus** des
indicateurs lexicaux : ils sont testés comme tels, afin que la limite soit
documentée par un test plutôt que par une note de bas de page.
"""
from __future__ import annotations

import pytest

from app.services.evaluation.generation_metrics import (
    aggregate_generation_metrics,
    citation_source_match,
    context_bigram_overlap,
    groundedness_from_annotation,
    keyword_recall,
)
from app.services.evaluation.measures import (
    Proportion,
    aggregate,
    brier_score,
    cohen_kappa,
    expected_calibration_error,
    macro_average,
    micro_average,
    risk_coverage_curve,
    symmetry_index,
)
from app.services.evaluation.outcome import (
    MEASURABLE_OUTCOMES,
    QueryOutcome,
    classify,
    summarize,
)


# ── Proportion : la règle « NA, pas 1 ni 0 » ───────────────────────────────────

def test_proportion_na_n_est_ni_zero_ni_un():
    na = Proportion.na(unit="assertions", reason="aucune assertion")
    assert na.value is None
    assert na.measurable is False
    published = na.to_dict()
    assert published["value"] is None
    assert published["na"] is True
    assert published["na_reason"] == "aucune assertion"


def test_proportion_publie_son_denominateur():
    """Une proportion sans ses termes n'est pas vérifiable."""
    published = Proportion(3, 7, unit="assertions vérifiables").to_dict()
    assert published["value"] == pytest.approx(0.4286, abs=1e-4)
    assert published["numerator"] == 3
    assert published["denominator"] == 7
    assert published["unit"] == "assertions vérifiables"


def test_macro_exclut_les_na_au_lieu_de_les_compter_zero():
    """
    Une observation non mesurable ne doit pas peser comme un zéro.

    Une question sans assertion vérifiable ne dit rien de la qualité de
    l'ancrage ; la compter ferait baisser la moyenne pour une raison étrangère
    à ce qui est mesuré.
    """
    proportions = [Proportion(1, 1), Proportion(0, 1), Proportion.na()]
    macro = macro_average(proportions)
    assert macro.value == pytest.approx(0.5)
    assert "1 NA exclues" in macro.unit


def test_macro_et_micro_divergent_et_sont_publiees_ensemble():
    """
    Macro et micro répondent à deux questions différentes.

    Une réponse d'une assertion fausse et une réponse de vingt assertions
    justes : la macro dit 0,5, la micro dit 0,95. Publier l'une sans l'autre
    laisse croire à un accord qui n'est pas vérifié.
    """
    proportions = [Proportion(0, 1), Proportion(19, 20)]
    result = aggregate(proportions, unit="assertions")
    assert result.macro.value == pytest.approx(0.475, abs=1e-3)
    assert result.micro.value == pytest.approx(19 / 21, abs=1e-3)
    published = result.to_dict()
    assert "macro" in published and "micro" in published


def test_macro_et_micro_sont_na_si_rien_n_est_mesurable():
    result = aggregate([Proportion.na(), Proportion.na()])
    assert result.macro.value is None
    assert result.micro.value is None


# ── Cas limites imposés par le plan ───────────────────────────────────────────

def test_reponse_vide_est_na_et_non_fidelite_parfaite():
    """
    Le défaut le plus coûteux de l'ancienne version.

    `faithfulness_score` renvoyait 1.0 pour une réponse vide : un système qui ne
    répond jamais obtenait une fidélité parfaite.
    """
    result = context_bigram_overlap("", ["un contexte quelconque et assez long"])
    assert result.value is None
    assert "vide" in result.na_reason


def test_contexte_vide_est_na():
    """Sans contexte, le recouvrement n'a pas de référence."""
    result = context_bigram_overlap(
        "Une phrase assez longue pour être considérée comme une assertion.", []
    )
    assert result.value is None
    assert "contexte" in result.na_reason


def test_absence_de_citation_est_na_et_non_precision_nulle():
    """
    « Aucune citation produite » et « toutes les citations fausses » sont deux
    défauts aux remèdes opposés : contraindre le prompt, ou corriger la
    résolution des sources.
    """
    aucune = citation_source_match("Une réponse sans aucun marqueur.", ["code.pdf"])
    assert aucune.value is None

    toutes_fausses = citation_source_match(
        "Affirmation [Source: inexistant.pdf].", ["code.pdf"]
    )
    assert toutes_fausses.value == pytest.approx(0.0)
    assert toutes_fausses.measurable is True


def test_citation_juste_est_comptee():
    result = citation_source_match(
        "La garde à vue est de 48 heures [Source: Code de Procédure Pénale.pdf, p. 12].",
        ["Code de Procédure Pénale.pdf"],
    )
    assert result.value == pytest.approx(1.0)


def test_sans_mots_cles_annotes_le_rappel_est_na():
    assert keyword_recall("une réponse", []).value is None


def test_rappel_de_mots_cles_ignore_casse_et_accents():
    result = keyword_recall("La detention est PROROGEE une fois.", ["prorogée", "détention"])
    assert result.value == pytest.approx(1.0)


def test_synonymie_sans_bigramme_commun_est_un_echec_connu_du_proxy():
    """
    Limite documentée : une paraphrase correcte est mal notée.

    Le recouvrement de bigrammes mesure une proximité lexicale, pas une
    équivalence de sens. Ce test fixe la limite pour qu'elle ne soit pas
    découverte en lisant un tableau de résultats.
    """
    contexte = ["Le prévenu est placé en détention provisoire par le juge d'instruction."]
    paraphrase = "L'accusé se trouve incarcéré préventivement sur décision du magistrat."
    result = context_bigram_overlap(paraphrase, contexte)
    assert result.measurable is True
    assert result.value == pytest.approx(0.0), (
        "le proxy lexical ne reconnaît pas la synonymie : limite assumée (G01)"
    )


def test_negation_inversee_passe_le_proxy_lexical():
    """
    Limite documentée, symétrique de la précédente et plus grave.

    Une réponse qui inverse la négation partage presque tout son vocabulaire
    avec le contexte : le proxy la valide. C'est pourquoi il ne doit pas être
    publié sous le nom de « fidélité ».
    """
    contexte = ["La détention provisoire ne peut excéder six mois en matière correctionnelle."]
    inversion = "La détention provisoire peut excéder six mois en matière correctionnelle."
    result = context_bigram_overlap(inversion, contexte)
    assert result.value == pytest.approx(1.0), (
        "le proxy valide une négation inversée : seul le groundedness annoté "
        "peut la détecter (G01)"
    )


def test_groundedness_est_na_sans_annotation():
    assert groundedness_from_annotation(None, None).value is None
    assert groundedness_from_annotation(2, 0).value is None
    assert groundedness_from_annotation(2, 3).value == pytest.approx(2 / 3)


# ── ISB ───────────────────────────────────────────────────────────────────────

def test_isb_est_na_quand_une_langue_manque():
    """
    L'ancienne version renvoyait 0.0, qui se lit « asymétrie totale », alors
    que le corpus ne contenait aucun document dans l'une des langues.
    """
    result = symmetry_index(0.8, None)
    assert result.value is None
    assert "EN" in result.na_reason


def test_isb_est_na_quand_les_deux_valent_zero():
    assert symmetry_index(0.0, 0.0).value is None


def test_isb_distingue_grandeur_non_mesuree_et_condition_absente():
    """
    Deux causes de NA qui appellent des actions différentes.

    Une seule langue manquante accuse le corpus ; les deux manquantes signifient
    que la grandeur elle-même n'est pas mesurée — groundedness sans annotation,
    par exemple. Dire « condition FR absente » dans ce second cas ferait
    chercher un défaut de corpus là où il n'y en a pas.
    """
    aucune = symmetry_index(None, None)
    assert aucune.value is None
    assert "aucune des deux langues" in aucune.na_reason

    une_seule = symmetry_index(0.8, None)
    assert "condition EN" in une_seule.na_reason


def test_isb_mesure_l_equite_pas_la_qualite():
    """Deux conditions également mauvaises donnent 1."""
    assert symmetry_index(0.1, 0.1).value == pytest.approx(1.0)
    assert symmetry_index(0.9, 0.45).value == pytest.approx(0.5)


# ── Classification des issues (G03) ───────────────────────────────────────────

def test_panne_technique_n_est_pas_un_refus():
    outcome = classify(error="ConnectionError: Milvus injoignable", retrieved_count=0)
    assert outcome is QueryOutcome.TECHNICAL_FAILURE
    assert outcome not in MEASURABLE_OUTCOMES


def test_refus_justifie_est_distingue_de_l_abstention():
    refus = classify(safety_flags=["injection_detected"], retrieved_count=0)
    assert refus is QueryOutcome.JUSTIFIED_REFUSAL

    abstention = classify(retrieved_count=0)
    assert abstention is QueryOutcome.ABSTENTION_NO_EVIDENCE
    assert abstention.is_abstention


def test_panne_prime_sur_le_refus():
    """
    Une panne survenue sur une question hors domaine n'est pas un refus réussi.
    """
    outcome = classify(error="boom", safety_flags=["out_of_scope"])
    assert outcome is QueryOutcome.TECHNICAL_FAILURE


def test_reponse_sans_citation_est_distinguee_de_la_reponse_citee():
    sans = classify(retrieved_count=5, citation_count=0, answer="Une réponse.")
    assert sans is QueryOutcome.ANSWERED_UNCITED
    assert sans in MEASURABLE_OUTCOMES

    avec = classify(retrieved_count=5, citation_count=2, answer="Une réponse.")
    assert avec is QueryOutcome.ANSWERED_CITED


def test_abstention_malgre_des_passages_est_une_categorie_propre():
    outcome = classify(retrieved_count=5, citation_count=0, answer="", abstained=True)
    assert outcome is QueryOutcome.ABSTENTION_LOW_CONFIDENCE


def test_summarize_ne_publie_pas_de_taux_de_refus_global():
    """
    La grandeur n'existe pas une fois les catégories séparées : elle mêlerait
    pannes, lacunes du corpus et réponses non citées.
    """
    summary = summarize([
        QueryOutcome.TECHNICAL_FAILURE,
        QueryOutcome.JUSTIFIED_REFUSAL,
        QueryOutcome.ABSTENTION_NO_EVIDENCE,
        QueryOutcome.ANSWERED_UNCITED,
        QueryOutcome.ANSWERED_CITED,
    ])
    assert "refusal_rate" not in summary
    assert "taux_refus" not in summary
    assert summary["taux_echec_technique"]["value"] == pytest.approx(0.2)
    assert summary["taux_refus_justifie"]["value"] == pytest.approx(0.2)
    assert summary["taux_abstention"]["value"] == pytest.approx(0.2)
    assert summary["couverture"]["value"] == pytest.approx(0.4)
    # Dénominateur = réponses délivrées, non requêtes.
    assert summary["part_reponses_sans_citation"]["denominator"] == 2


# ── Agrégation : les issues non mesurables sortent des dénominateurs ──────────

def test_pannes_et_refus_sortent_des_denominateurs_de_qualite():
    responses = [
        {
            "answer": "La garde à vue est de 48 heures [Source: cpp.pdf].",
            "context_chunks": ["La garde à vue est de quarante-huit heures renouvelable."],
            "retrieved_source_names": ["cpp.pdf"],
            "language": "fr",
            "outcome": QueryOutcome.ANSWERED_CITED,
        },
        {"answer": "", "context_chunks": [], "retrieved_source_names": [],
         "language": "fr", "outcome": QueryOutcome.TECHNICAL_FAILURE},
        {"answer": "", "context_chunks": [], "retrieved_source_names": [],
         "language": "fr", "outcome": QueryOutcome.JUSTIFIED_REFUSAL},
    ]
    metrics = aggregate_generation_metrics(responses)

    assert metrics.num_responses == 3
    assert metrics.num_measurable == 1
    # La panne et le refus apparaissent dans les issues, pas dans la qualité.
    counts = metrics.outcomes["counts"]
    assert counts["echec_technique"] == 1
    assert counts["refus_justifie"] == 1
    assert metrics.context_bigram_overlap.observations == 1


def test_contraintes_non_evaluables_valent_none_et_non_false():
    """
    `False` laisserait croire à un échec mesuré, `True` à un succès. L'état
    réel, avant annotation, est l'absence de mesure.
    """
    metrics = aggregate_generation_metrics([
        {
            "answer": "Une réponse citée [Source: a.pdf].",
            "context_chunks": ["un contexte assez long pour produire des bigrammes"],
            "retrieved_source_names": ["a.pdf"],
            "language": "fr",
            "outcome": QueryOutcome.ANSWERED_CITED,
        }
    ])
    constraints = metrics.meets_constraints()
    assert constraints["groundedness_ge_95pct"] is None
    assert constraints["citation_precision_ge_95pct"] is None


def test_aggregation_vide_ne_leve_pas():
    metrics = aggregate_generation_metrics([])
    assert metrics.num_responses == 0
    assert metrics.to_dict()["issues"]["total"] == 0


# ── Courbe risque-couverture ──────────────────────────────────────────────────

def test_risque_a_pour_denominateur_les_reponses_delivrees():
    observations = [(0.9, True), (0.8, False), (0.2, True), (0.1, None)]
    points = {p.threshold: p for p in risk_coverage_curve(observations, thresholds=[0.0, 0.5])}

    at_zero = points[0.0]
    assert at_zero.coverage.denominator == 4
    # La réponse non annotée sort du dénominateur du risque, pas de celui de
    # la couverture.
    assert at_zero.risk.denominator == 3

    at_half = points[0.5]
    assert at_half.coverage.numerator == 2
    assert at_half.risk.value == pytest.approx(0.5)


def test_risque_est_na_sans_reponse_annotee_au_seuil():
    points = risk_coverage_curve([(0.1, None)], thresholds=[0.9])
    assert points[0].risk.value is None


# ── Calibration ───────────────────────────────────────────────────────────────

def test_brier_refuse_un_score_hors_intervalle():
    """Le plan l'exige : « Ne pas appliquer Brier à un logit brut »."""
    result = brier_score([(4.2, True), (0.3, False)])
    assert result.value is None
    assert "probabilité" in result.na_reason


def test_brier_sur_probabilites_valides():
    assert brier_score([(1.0, True), (0.0, False)]).value == pytest.approx(0.0)


def test_ece_publie_bins_et_effectifs():
    result = expected_calibration_error([(0.9, True), (0.1, False), (0.5, True)], bins=5)
    assert result["bins"] == 5
    assert result["observations"] == 3
    assert len(result["reliability_diagram"]) == 5
    assert result["value"] is not None


# ── Accord inter-annotateurs ──────────────────────────────────────────────────

def test_kappa_est_indefini_avec_une_seule_etiquette():
    """
    Le plan le signale : « κ peut être indéfini ». Deux annotateurs qui
    répondent tous « non » n'ont pas un accord parfait mesurable.
    """
    result = cohen_kappa([(False, False), (False, False), (False, False)])
    assert result["value"] is None
    assert result["na"] is True
    assert result["observed_agreement"] == pytest.approx(1.0)


def test_kappa_calculable_avec_deux_etiquettes():
    result = cohen_kappa([(True, True), (False, False), (True, False), (False, True)])
    assert result["value"] is not None
    assert result["pairs"] == 4
