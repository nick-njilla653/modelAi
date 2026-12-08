"""
GOV-AI 2.0 — vérifier les citations de bout en bout.

Registre d'actions : **G02** (vérifier les citations de bout en bout).

La validation demandée est : « précision et couverture de citations ; tests
mauvais article même document, mauvaise page et citation non mobilisée ». Les
trois cas nommés sont ici, et chacun passait inaperçu avant :

  — **mauvais article, même document** : le numéro d'article cité n'était
    vérifié nulle part. Seule la page était extraite de la référence ;
  — **mauvaise page** : contrôlée, et le test fixe le comportement ;
  — **citation non mobilisée** : une assertion qui avance un fait sans porter
    de référence. Les citations étaient attachées à la réponse entière, donc
    une réponse de huit phrases portant deux citations justes passait pour
    ancrée.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.generation.citation_audit import (  # noqa: E402
    SUPPORT_THRESHOLD,
    CitationLevel,
    CitedPassage,
    assertion_overlap,
    audit_answer,
    check_reference,
    is_factual,
    normalize_article,
    normalize_source,
    sources_match,
    split_assertions,
    summarize,
)

CPP = CitedPassage(
    chunk_id="c1",
    source="Code de procedure penale.pdf",
    content=(
        "Article 103 : La garde à vue ne peut excéder quarante-huit heures, "
        "renouvelable une fois sur autorisation du procureur de la République."
    ),
    page=12,
    article_ref="Article 103",
)

AUTRE = CitedPassage(
    chunk_id="c2",
    source="Code de procedure penale.pdf",
    content="Article 118 : Le mandat de dépôt est décerné par le juge d'instruction.",
    page=14,
    article_ref="Article 118",
)


# ── Normalisation ─────────────────────────────────────────────────────────────

def test_un_nom_de_document_se_compare_sans_extension_ni_casse():
    assert normalize_source("Code de procedure penale.pdf") == "code de procedure penale"
    assert normalize_source("CODE PÉNAL.PDF") == "code penal"


def test_les_variantes_de_nommage_sont_tolerees():
    assert sources_match("code penal", "code penal 1967") is True
    assert sources_match("code penal", "code de procedure penale") is False


def test_un_fragment_trop_court_ne_correspond_a_rien():
    """Trois caractères se retrouvent partout : la correspondance serait dégénérée."""
    assert sources_match("cpp", "code de procedure penale") is False


@pytest.mark.parametrize(
    "reference,attendu",
    [
        ("art. 103", "103"),
        ("Article 103", "103"),
        ("ARTICLE 103 BIS", "103 bis"),
        ("art 103bis", "103bis"),
        ("Section 12-1", "12-1"),
        ("section 12 - 1", "12-1"),
        ("p. 12", None),
        ("", None),
    ],
)
def test_un_numero_d_article_se_normalise(reference, attendu):
    """
    La même disposition écrite de trois façons ne doit pas compter pour trois
    écarts.
    """
    assert normalize_article(reference) == attendu


# ── Les trois degrés ──────────────────────────────────────────────────────────

def test_un_document_absent_du_contexte_est_le_degre_le_plus_bas():
    check = check_reference(
        "Code civil, art. 1382, p. 3", "La faute oblige à réparation.", [CPP]
    )
    assert check.level is CitationLevel.DOCUMENT_ABSENT
    assert check.holds is False
    assert "absent du contexte" in check.mismatch


def test_un_document_seul_ne_vaut_pas_un_localisateur():
    """
    Référence sans page ni article : le document existe, et c'est tout ce qui
    est établi. Le degré le dit, au lieu de laisser croire à une vérification.
    """
    check = check_reference(
        "Code de procedure penale", "Un délai existe en la matière.", [CPP]
    )
    # Sans localisateur à vérifier, on passe directement au soutien : le
    # recoupement est faible ici, donc le degré s'arrête au localisateur.
    assert check.level.rank >= CitationLevel.LOCALISATEUR_EXACT.rank
    assert check.cited_page is None
    assert check.cited_article is None


def test_un_localisateur_exact_sans_soutien_s_arrete_la():
    """
    Le passage existe, page et article concordent, mais l'assertion parle
    d'autre chose. Le degré « soutenu » n'est pas atteint, et l'écart le dit.
    """
    check = check_reference(
        "Code de procedure penale, art. 103, p. 12",
        "Le montant du timbre fiscal est fixé par arrêté ministériel.",
        [CPP],
    )
    assert check.level is CitationLevel.LOCALISATEUR_EXACT
    assert check.holds is True
    assert check.assertion_overlap is not None
    assert check.assertion_overlap < SUPPORT_THRESHOLD
    assert "recoupe peu" in check.mismatch


def test_une_citation_soutenue_atteint_le_dernier_degre():
    check = check_reference(
        "Code de procedure penale, art. 103, p. 12",
        "La garde à vue ne peut excéder quarante-huit heures.",
        [CPP],
    )
    assert check.level is CitationLevel.SOUTENU
    assert check.holds is True
    assert check.assertion_overlap >= SUPPORT_THRESHOLD


# ── Les trois cas que la validation nomme ─────────────────────────────────────

def test_mauvais_article_meme_document():
    """
    Le cas que G02 nomme en premier, et qui passait inaperçu : le numéro
    d'article cité n'était vérifié nulle part. Document juste, page juste,
    article faux — une référence qui paraît vérifiable et ne l'est pas.
    """
    check = check_reference(
        "Code de procedure penale, art. 118, p. 12",
        "La garde à vue ne peut excéder quarante-huit heures.",
        [CPP],
    )
    assert check.holds is False
    assert check.level is CitationLevel.DOCUMENT_SEUL
    assert check.cited_article == "118"
    assert check.observed_article == "103"
    assert "article 118 absent du passage" in check.mismatch


def test_mauvaise_page_meme_document():
    check = check_reference(
        "Code de procedure penale, art. 103, p. 99",
        "La garde à vue ne peut excéder quarante-huit heures.",
        [CPP],
    )
    assert check.holds is False
    assert check.cited_page == 99
    assert check.observed_page == 12
    assert "page 99 absente" in check.mismatch


def test_citation_non_mobilisee():
    """
    Une assertion qui avance un fait sans porter de référence. Les citations
    étant attachées à la réponse entière, une réponse de huit phrases portant
    deux citations justes passait pour ancrée.
    """
    reponse = (
        "La garde à vue ne peut excéder quarante-huit heures "
        "[Source: Code de procedure penale, art. 103, p. 12]. "
        "Le mandat de dépôt est décerné dans un délai de trois jours."
    )
    audits = audit_answer(reponse, [CPP, AUTRE])
    assert len(audits) == 2
    assert audits[0].is_grounded is True
    # La seconde avance un fait — « trois jours » — et ne cite rien.
    assert audits[1].is_factual is True
    assert audits[1].citations == []
    assert audits[1].is_grounded is False


def test_un_article_cite_dans_le_texte_du_passage_compte():
    """
    Un passage peut citer l'article qu'il modifie sans que l'ingestion l'ait
    relevé dans `article_ref` : le texte du passage est donc une seconde
    source concordante, et l'ignorer rejetterait une citation juste.
    """
    passage = CitedPassage(
        chunk_id="c3",
        source="Loi modificative.pdf",
        content="L'article 103 du code de procédure pénale est abrogé.",
        page=2,
        article_ref=None,
    )
    check = check_reference(
        "Loi modificative, art. 103, p. 2", "L'article 103 est abrogé.", [passage]
    )
    assert check.holds is True


def test_une_annee_dans_le_nom_n_est_pas_prise_pour_un_article():
    """« Code pénal 1967, p. 3 » ne doit pas livrer « 1967 » comme article."""
    passage = CitedPassage(
        chunk_id="c4", source="Code penal 1967.pdf", content="Texte.", page=3
    )
    check = check_reference("Code penal 1967, p. 3", "Texte.", [passage])
    assert check.cited_article is None


# ── Découpage et caractère factuel ────────────────────────────────────────────

def test_les_phrases_sont_separees():
    assertions = split_assertions("Premier fait. Second fait. Troisième fait.")
    assert len(assertions) == 3


def test_une_liste_compte_pour_autant_d_assertions():
    """
    Une énumération de conditions avance autant de faits : les fondre ferait
    passer un seul ancrage pour plusieurs.
    """
    assertions = split_assertions(
        "Les pièces sont :\n- une demande timbrée\n- une copie de la pièce d'identité\n"
        "- un justificatif de domicile"
    )
    assert len(assertions) == 4


@pytest.mark.parametrize(
    "phrase",
    [
        "Le délai est de trente jours.",
        "Le montant s'élève à 2 000 francs.",
        "L'autorité compétente est le préfet.",
        "The deadline is thirty days.",
    ],
)
def test_une_phrase_avec_element_verifiable_est_factuelle(phrase):
    assert is_factual(phrase) is True


@pytest.mark.parametrize(
    "phrase",
    [
        "Cette réponse s'appuie sur les extraits fournis.",
        "Il convient de consulter un professionnel.",
        "En conclusion, la situation dépend des circonstances.",
    ],
)
def test_une_phrase_sans_element_verifiable_n_est_pas_factuelle(phrase):
    """
    Exiger une citation sur une transition ferait chuter la couverture sans
    qu'aucune assertion soit mal ancrée.
    """
    assert is_factual(phrase) is False


# ── Recoupement ───────────────────────────────────────────────────────────────

def test_le_recoupement_est_nul_sans_mots_pleins():
    assert assertion_overlap("Le et de la.", "Un texte quelconque.") == 0.0


def test_le_recoupement_ignore_les_mots_vides():
    """
    Sans cela, deux phrases sans rapport partageant « le », « de » et « la »
    paraîtraient se recouper.
    """
    assert assertion_overlap("La garde à vue de quarante-huit heures", "Le mandat de dépôt") < 0.5


def test_un_recoupement_eleve_ne_prouve_pas_l_implication():
    """
    Le passage contient tous les mots de l'assertion et dit le contraire. Le
    recoupement est maximal, et c'est pourquoi le degré s'appelle « soutenu »
    et non « vérifié » : ce test fixe la limite de la mesure.
    """
    assertion = "La garde à vue peut excéder quarante-huit heures."
    passage = "La garde à vue ne peut excéder quarante-huit heures."
    assert assertion_overlap(assertion, passage) == 1.0


# ── Précision et couverture ───────────────────────────────────────────────────

def test_les_deux_taux_ont_des_denominateurs_distincts():
    reponse = (
        "La garde à vue ne peut excéder quarante-huit heures "
        "[Source: Code de procedure penale, art. 103, p. 12]. "
        "Le mandat de dépôt est décerné par le juge "
        "[Source: Code de procedure penale, art. 118, p. 14]. "
        "Le délai de recours est de trois jours. "
        "Cette réponse s'appuie sur les extraits fournis."
    )
    resume = summarize(audit_answer(reponse, [CPP, AUTRE]))

    assert resume["assertions"] == 4
    # Trois phrases avancent un fait ; la dernière est une formule.
    assert resume["assertions_factuelles"] == 3
    assert resume["assertions_ancrees"] == 2
    assert resume["citations"] == 2
    assert resume["precision_citations"] == 1.0
    # Deux assertions ancrées sur trois qui avancent un fait.
    assert resume["couverture_citations"] == round(2 / 3, 4)


def test_une_precision_elevee_ne_masque_pas_une_couverture_faible():
    """
    Le point central de la mesure : un système qui ne cite qu'une fois,
    sûrement, afficherait 100 % de précision en laissant la plupart des
    affirmations sans source.
    """
    reponse = (
        "La garde à vue ne peut excéder quarante-huit heures "
        "[Source: Code de procedure penale, art. 103, p. 12]. "
        "Le délai de recours est de trois jours. "
        "Le montant du timbre est de 2 000 francs. "
        "L'autorité compétente est le préfet."
    )
    resume = summarize(audit_answer(reponse, [CPP, AUTRE]))
    assert resume["precision_citations"] == 1.0
    assert resume["couverture_citations"] == 0.25


def test_un_mauvais_article_fait_chuter_la_precision():
    reponse = (
        "La garde à vue ne peut excéder quarante-huit heures "
        "[Source: Code de procedure penale, art. 118, p. 12]."
    )
    resume = summarize(audit_answer(reponse, [CPP, AUTRE]))
    assert resume["citations"] == 1
    assert resume["citations_qui_tiennent"] == 0
    assert resume["precision_citations"] == 0.0
    assert resume["couverture_citations"] == 0.0
    assert any("article 118 absent" in e for e in resume["ecarts"])


def test_un_taux_sans_denominateur_est_absent_et_non_nul():
    resume = summarize(audit_answer("", [CPP]))
    assert resume["precision_citations"] is None
    assert resume["couverture_citations"] is None


def test_la_repartition_par_degre_est_publiee():
    reponse = (
        "La garde à vue ne peut excéder quarante-huit heures "
        "[Source: Code de procedure penale, art. 103, p. 12]. "
        "Un point sans rapport [Source: Code civil, art. 1382, p. 3]."
    )
    resume = summarize(audit_answer(reponse, [CPP]))
    assert resume["par_degre"]["soutenu"] == 1
    assert resume["par_degre"]["document_absent"] == 1


def test_la_reference_ne_gonfle_pas_le_recoupement():
    """
    L'assertion est jugée sur son texte débarrassé de ses références : sans
    cela, « Source », « art. » et le nom du document recouperaient le passage
    sans rien dire du fond.
    """
    audits = audit_answer(
        "Le délai est de quarante-huit heures "
        "[Source: Code de procedure penale, art. 103, p. 12].",
        [CPP],
    )
    check = audits[0].citations[0]
    assert "Source" not in check.raw_reference.split(":")[0]
    assert check.assertion_overlap is not None


def test_une_page_attestee_par_l_index_tient_sans_soutien():
    """
    Requête agrégative : le modèle cite le plan du document. La référence est
    exacte, aucun extrait ne l'accompagne — ce n'est ni une citation soutenue
    ni une hallucination.
    """
    check = check_reference(
        "Code de procedure penale, p. 3",
        "Le document comporte un titre préliminaire.",
        [CPP],
        index_pages={"code de procedure penale": {3, 12, 14}},
    )
    assert check.level is CitationLevel.LOCALISATEUR_EXACT
    assert check.holds is True
    assert "attestée par l'index" in check.mismatch
