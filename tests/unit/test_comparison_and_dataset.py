"""
GOV-AI 2.0 — Tests de la comparaison appariée (F05) et des jeux de questions
(D01, D02, D03, D05).

Les propriétés vérifiées ici sont celles dont dépend la validité d'une
conclusion comparative : l'appariement, le verdict « non concluant », la
reproductibilité de la randomisation, et l'absence de fuite entre partitions.
"""
from __future__ import annotations

import pytest

from app.services.evaluation.comparison import (
    block_randomized_order,
    bootstrap_ci,
    compare_paired,
    decide_verdict,
    split_cold_warm,
)
from app.services.evaluation.dataset import (
    AnnotationStatus,
    ScenarioType,
    Split,
    assign_splits,
    bilingual_conditions,
    check_leakage,
    document_family,
    migrate_to_v3,
    scenario_coverage,
    validate,
)


# ── F05 · comparaison appariée ────────────────────────────────────────────────

def test_comparaison_exclut_les_questions_mesurees_d_un_seul_cote():
    """
    Une question en échec d'un seul côté n'a pas de différence appariée.

    La compter zéro inventerait une égalité là où il n'y a pas de mesure.
    """
    result = compare_paired(
        metric="rang_reciproque",
        baseline={"q1": 1.0, "q2": 0.5, "q3": 0.2},
        variant={"q1": 1.0, "q2": 0.5, "q3": None},
    )
    assert result.n_pairs == 2
    assert result.excluded_pairs == 1


def test_comparaison_sans_paire_est_non_mesurable():
    result = compare_paired(
        metric="mrr", baseline={"q1": None}, variant={"q1": 0.5},
    )
    assert result.verdict == "non_mesurable"
    assert result.mean_difference is None


def test_verdict_non_concluant_quand_l_intervalle_traverse_la_marge():
    """
    Exigence explicite du plan : « Si l'intervalle de différence traverse la
    marge, résultat inconclusif plutôt que victoire. »
    """
    assert decide_verdict(-0.05, 0.03, margin=0.02, higher_is_better=True) == "non_concluant"
    assert decide_verdict(-0.01, 0.04, margin=0.02, higher_is_better=True) == "non_regression"
    assert decide_verdict(-0.10, -0.05, margin=0.02, higher_is_better=True) == "regression"


def test_verdict_sans_marge_tranche_le_signe():
    assert decide_verdict(0.01, 0.05, margin=None, higher_is_better=True) == "amelioration"
    assert decide_verdict(-0.05, -0.01, margin=None, higher_is_better=True) == "degradation"
    assert decide_verdict(-0.02, 0.02, margin=None, higher_is_better=True) == "ecart_non_significatif"


def test_verdict_inverse_quand_plus_petit_vaut_mieux():
    """Pour une latence, la tolérance porte sur une hausse."""
    # Variante 10 ms plus rapide : non-régression.
    assert decide_verdict(-15.0, -5.0, margin=20.0, higher_is_better=False) == "non_regression"
    # Variante 50 ms plus lente, au-delà de la marge : régression.
    assert decide_verdict(40.0, 60.0, margin=20.0, higher_is_better=False) == "regression"


def test_bootstrap_est_reproductible_a_graine_fixee():
    """
    Deux exécutions du même rapport doivent publier les mêmes bornes, sans quoi
    comparer deux rapports devient douteux pour une raison étrangère au système.

    La propriété testée est la **reproductibilité**, non la sensibilité à la
    graine : sur sept valeurs, les bornes de percentiles tombent sur les mêmes
    moyennes rééchantillonnées pour des graines différentes, et c'est normal.
    """
    values = [0.1, -0.2, 0.3, 0.0, -0.1, 0.25, 0.05]
    first = bootstrap_ci(values, seed=42, resamples=500)
    assert first == bootstrap_ci(values, seed=42, resamples=500)
    assert first == bootstrap_ci(values, seed=42, resamples=500)


def test_bootstrap_depend_bien_du_tirage():
    """
    Sur un échantillon assez dispersé, deux graines donnent des bornes
    distinctes : le rééchantillonnage a lieu, il n'est pas court-circuité.
    """
    values = [i / 40 for i in range(40)]
    assert bootstrap_ci(values, seed=1, resamples=400) != \
           bootstrap_ci(values, seed=999, resamples=400)


def test_bootstrap_sur_valeur_unique_ne_leve_pas():
    low, high = bootstrap_ci([0.5])
    assert low == high == pytest.approx(0.5)


def test_comparaison_travaille_sur_les_differences_par_question():
    """
    Le plan interdit la soustraction de deux agrégats : la différence des
    médianes n'est pas la médiane des différences.

    Ici, chaque question gagne exactement +0,1 : la médiane des différences
    vaut 0,1, alors que les médianes des deux séries diffèrent de 0,2.
    """
    baseline = {"q1": 0.2, "q2": 0.4, "q3": 0.4, "q4": 0.9}
    variant = {key: value + 0.1 for key, value in baseline.items()}
    result = compare_paired(
        metric="mrr", baseline=baseline, variant=variant, resamples=500,
    )
    assert result.median_difference == pytest.approx(0.1)
    assert result.ci_low == pytest.approx(0.1)
    assert result.ci_high == pytest.approx(0.1)


def test_regroupement_thematique_signale_les_effectifs_trop_faibles():
    """Un intervalle sur trois questions n'a aucune portée : il doit le dire."""
    baseline = {"fr1": 0.5, "fr2": 0.5, "fr3": 0.5, "en1": 0.5}
    variant = {"fr1": 0.6, "fr2": 0.6, "fr3": 0.6, "en1": 0.1}
    groups = {"fr1": "fr", "fr2": "fr", "fr3": "fr", "en1": "en"}
    result = compare_paired(
        metric="mrr", baseline=baseline, variant=variant,
        groups=groups, resamples=300,
    )
    assert "avertissement" in result.per_group["fr"]
    assert "avertissement" in result.per_group["en"]
    # Le gain moyen masque une perte sur l'anglais : c'est l'objet du
    # regroupement thématique.
    assert result.per_group["fr"]["mean_difference"] > 0
    assert result.per_group["en"]["mean_difference"] < 0


# ── F05 · randomisation par blocs ─────────────────────────────────────────────

def test_chaque_bloc_contient_chaque_configuration_une_fois():
    """
    Sans blocs, la dérive temporelle — chauffe, pression mémoire, cache —
    s'ajouterait tout entière à la configuration exécutée en dernier.
    """
    order = block_randomized_order(["B2", "B3"], repetitions=3, seed=1)
    assert len(order) == 6
    for block in range(3):
        configurations = [c for b, c in order if b == block]
        assert sorted(configurations) == ["B2", "B3"]


def test_ordre_randomise_est_reproductible():
    assert block_randomized_order(["A", "B", "C"], 2, seed=7) == \
           block_randomized_order(["A", "B", "C"], 2, seed=7)
    assert block_randomized_order(["A", "B", "C"], 2, seed=7) != \
           block_randomized_order(["A", "B", "C"], 2, seed=8)


def test_essais_froids_et_chauds_sont_separes():
    measurements = [
        {"cold": True, "total_ms": 279000},
        {"cold": False, "total_ms": 180000},
        {"cold": False, "total_ms": 175000},
    ]
    result = split_cold_warm(measurements)
    assert len(result["froids"]) == 1
    assert len(result["chauds"]) == 2


# ── D05 · familles de textes et fuites ────────────────────────────────────────

def test_familles_de_textes_distinguent_les_deux_codes():
    assert document_family("Code de Procédure Pénale (Loi n° 2005/007)") == "procedure_penale"
    assert document_family("Code Pénal — version anglaise (Law No. 2016/007)") == "code_penal"
    assert document_family("Criminal Procedure Code") == "procedure_penale"


def test_decoupage_garde_une_famille_entiere_du_meme_cote():
    """
    L'unité de découpage est le document, non la question : régler un seuil sur
    des questions d'un code puis évaluer sur d'autres questions du même code
    mesure la mémorisation de ce code.
    """
    queries = [
        {"id": f"a{i}", "relevant_sources": ["Code de Procédure Pénale"], "split": "unassigned"}
        for i in range(4)
    ] + [
        {"id": f"b{i}", "relevant_sources": ["Code Pénal"], "split": "unassigned"}
        for i in range(4)
    ]
    assign_splits(queries, development_ratio=0.5, seed=3, keep_regression=False)

    by_family: dict[str, set[str]] = {}
    for item in queries:
        family = document_family(item["relevant_sources"][0])
        by_family.setdefault(family, set()).add(item["split"])
    for splits in by_family.values():
        assert len(splits) == 1, "une famille a été répartie des deux côtés"

    assert check_leakage(queries)["propre"] is True


def test_fuite_par_famille_est_detectee():
    queries = [
        {"id": "a", "relevant_sources": ["Code Pénal"], "split": Split.DEVELOPMENT.value},
        {"id": "b", "relevant_sources": ["Code Pénal"], "split": Split.TEST.value},
    ]
    result = check_leakage(queries)
    assert result["propre"] is False
    assert "code_penal" in result["familles_partagees"]


def test_fuite_par_passage_est_detectee():
    queries = [
        {"id": "a", "relevant_sources": ["X"], "relevant_chunk_ids": ["c1"],
         "split": Split.DEVELOPMENT.value},
        {"id": "b", "relevant_sources": ["Y"], "relevant_chunk_ids": ["c1"],
         "split": Split.TEST.value},
    ]
    result = check_leakage(queries)
    assert result["propre"] is False
    assert result["passages_partages_total"] == 1


def test_regression_n_est_pas_comptee_comme_fuite():
    """La régression recoupe volontairement développement et test."""
    queries = [
        {"id": "a", "relevant_sources": ["Code Pénal"], "split": Split.REGRESSION.value},
        {"id": "b", "relevant_sources": ["Code Pénal"], "split": Split.TEST.value},
    ]
    assert check_leakage(queries)["propre"] is True


def test_decoupage_avertit_quand_les_familles_sont_trop_peu_nombreuses():
    queries = [
        {"id": "a", "relevant_sources": ["Code Pénal"], "split": "unassigned"},
        {"id": "b", "relevant_sources": ["Code Pénal"], "split": "unassigned"},
    ]
    result = assign_splits(queries, keep_regression=False)
    assert result["avertissement"] is not None
    assert "famille" in result["avertissement"]


# ── Migration et validation ───────────────────────────────────────────────────

def test_migration_marque_tout_comme_provisoire_et_regression():
    """
    Les 26 questions ont été rédigées par un annotateur unique : les marquer
    validées serait l'erreur que ce lot corrige.
    """
    migrated = migrate_to_v3([
        {
            "id": "fr01", "query": "Qu'est-ce qu'un crime flagrant ?", "language": "fr",
            "relevant_chunk_ids": ["c1"], "relevant_sources": ["Code de Procédure Pénale"],
        }
    ])
    assert migrated[0]["status"] == AnnotationStatus.PROVISIONAL.value
    assert migrated[0]["split"] == Split.REGRESSION.value
    assert migrated[0]["scenario_type"] == ScenarioType.NORMATIVE_LOOKUP.value
    assert "annotateur unique" in migrated[0]["provenance"]["limite"]


def test_validation_refuse_une_question_sans_passage_ni_abstention():
    result = validate([
        {"id": "q1", "query": "une question", "language": "fr", "relevant_chunk_ids": []}
    ])
    assert result["valide"] is False
    assert any("aucun passage de référence" in e for e in result["erreurs"])


def test_validation_accepte_une_abstention_attendue_sans_passage():
    result = validate([
        {
            "id": "q1", "query": "une question hors corpus", "language": "fr",
            "relevant_chunk_ids": [], "expect_abstention": True,
            "relevant_sources": [],
        }
    ])
    assert result["valide"] is True


def test_validation_refuse_abstention_et_passages_simultanes():
    result = validate([
        {
            "id": "q1", "query": "q", "language": "fr",
            "relevant_chunk_ids": ["c1"], "expect_abstention": True,
        }
    ])
    assert result["valide"] is False
    assert any("les deux ne peuvent pas être vrais" in e for e in result["erreurs"])


def test_validation_detecte_un_statut_incoherent_avec_les_annotations():
    result = validate([
        {
            "id": "q1", "query": "q", "language": "fr", "relevant_chunk_ids": ["c1"],
            "status": AnnotationStatus.DOUBLE_ANNOTATED.value,
            "annotations": [{"annotator": "a"}],
        }
    ])
    assert result["valide"] is False
    assert any("annotee_deux_fois" in e for e in result["erreurs"])


def test_validation_signale_l_absence_de_reference_utilisable():
    result = validate([
        {"id": "q1", "query": "q", "language": "fr", "relevant_chunk_ids": ["c1"]}
    ])
    assert result["references_utilisables"] == 0
    assert any("provisoires" in w for w in result["avertissements"])


def test_identifiants_en_double_sont_une_erreur():
    result = validate([
        {"id": "q1", "query": "a", "language": "fr", "relevant_chunk_ids": ["c1"]},
        {"id": "q1", "query": "b", "language": "fr", "relevant_chunk_ids": ["c2"]},
    ])
    assert result["valide"] is False
    assert any("double" in e for e in result["erreurs"])


# ── D02 · conditions bilingues ────────────────────────────────────────────────

def test_paire_bilingue_incoherente_est_signalee():
    """
    Deux versions visant des articles différents mêleraient l'effet de la
    langue et celui du document.
    """
    result = bilingual_conditions([
        {"id": "fr1", "language": "fr", "bilingual_pair_id": "p1",
         "relevant_articles": ["Article 103"]},
        {"id": "en1", "language": "en", "bilingual_pair_id": "p1",
         "relevant_articles": ["Section 74"]},
    ])
    assert result["paires_completes"] == []
    assert len(result["paires_incoherentes"]) == 1
    assert "mêmes articles" in result["paires_incoherentes"][0]["probleme"]


def test_paire_bilingue_coherente_est_acceptee():
    result = bilingual_conditions([
        {"id": "fr1", "language": "fr", "bilingual_pair_id": "p1",
         "relevant_articles": ["Article 103"]},
        {"id": "en1", "language": "en", "bilingual_pair_id": "p1",
         "relevant_articles": ["Article 103"]},
    ])
    assert result["paires_completes"] == ["p1"]


def test_questions_non_appariees_sont_comptees():
    result = bilingual_conditions([
        {"id": "fr1", "language": "fr"},
        {"id": "en1", "language": "en"},
    ])
    assert len(result["questions_non_appariees"]) == 2
    assert result["conditions"]["fr_vers_en"] == 0


# ── D03 · couverture des scénarios ────────────────────────────────────────────

def test_couverture_signale_les_lacunes_du_jeu_actuel():
    queries = [
        {
            "id": f"q{i}", "language": "fr", "profile": "citizen",
            "scenario_type": ScenarioType.NORMATIVE_LOOKUP.value,
            "relevant_sources": ["Code de Procédure Pénale"],
        }
        for i in range(26)
    ]
    coverage = scenario_coverage(queries)

    assert coverage["cas_d_abstention_attendue"] == 0
    assert len(coverage["scenarios_absents"]) == len(ScenarioType) - 1
    findings = " ".join(coverage["constats"])
    assert "un seul profil" in findings
    assert "abstention" in findings
    assert "un seul type de scénario" in findings


def test_couverture_ne_signale_rien_sur_un_jeu_varie():
    queries = [
        {"id": "q1", "language": "fr", "profile": "citizen",
         "scenario_type": ScenarioType.PROCEDURAL.value,
         "relevant_sources": ["Code de Procédure Pénale"], "difficulty": "facile"},
        {"id": "q2", "language": "en", "profile": "agent",
         "scenario_type": ScenarioType.NO_ANSWER_EXPECTED.value,
         "expect_abstention": True, "relevant_sources": ["Loi fiscalité locale"]},
        {"id": "q3", "language": "fr", "profile": "jurist",
         "scenario_type": ScenarioType.COMPARATIVE.value,
         "relevant_sources": ["Acte uniforme OHADA"]},
        {"id": "q4", "language": "fr", "profile": "citizen",
         "scenario_type": ScenarioType.TEMPORAL.value,
         "relevant_sources": ["Constitution"]},
    ]
    coverage = scenario_coverage(queries)
    findings = " ".join(coverage["constats"])
    assert "un seul profil" not in findings
    assert "aucune question dont la réponse attendue est l'abstention" not in findings
    # Le constat sur l'effectif subsiste : quatre questions ne font pas un jeu.
    assert "questions" in findings
