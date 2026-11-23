"""
GOV-AI 2.0 — Tests de l'identification documentaire (actions D04, I03, I04).

Le classement de 572 actes repose entièrement sur ces règles : le type, le
numéro, la date et le domaine en sortent. Les cas rassemblés ici sont ceux qui
ont réellement été mal classés avant correction, chacun documentant la raison.
"""
from __future__ import annotations

import pytest

from scripts.corpus.corpus_identity import (
    _detect_domain,
    _detect_type,
    _extract_act_number,
    _extract_date,
    _extract_title,
    _name_as_text,
    _preamble,
    normalize_act_number,
    slugify,
)


# ── Préambule : la frontière avec les visas ───────────────────────────────────

def test_preambule_s_arrete_au_premier_visa():
    """
    Tout ce qui suit le premier « Vu » désigne d'autres textes.

    Sans cette coupure, un arrêté du MINADER était étiqueté « loi 93/015 du
    22 décembre 1993 » — le numéro et la date de la première loi qu'il cite.
    """
    head = (
        "ARRETE N°2011/A/MINADER/CAB DU 15 MARS 2011 portant cahier des charges\n"
        "LE MINISTRE DE L'AGRICULTURE,\n"
        "Vu la Constitution ;\n"
        "Vu la loi n° 93/015 du 22 décembre 1993 relative aux Groupements ;\n"
    )
    preamble = _preamble(head)
    assert "MINADER" in preamble
    assert "93/015" not in preamble
    assert _extract_act_number(preamble) == "2011/A/MINADER/CAB"


def test_preambule_vide_quand_le_texte_commence_par_les_visas():
    """
    Dans plusieurs scans, la colonne des « Vu » forme un bloc distinct que
    PyMuPDF restitue après les textes cités : la page commence alors par
    « la Constitution ; la loi n° 2000/11 du … ». Rien ne signale plus la
    frontière, et le premier texte cité serait pris pour l'acte lui-même.
    """
    head = (
        "la Constitution ;\n"
        "la loi n02000/11 du 19 décembre 2000 relative au droit d'auteur ;\n"
        "la loi n02004/017 du 22 juillet 2004 d'orientation de la décentralisation ;\n"
    )
    assert _preamble(head) == ""


def test_preambule_coupe_avant_le_premier_article():
    head = "DECRET N° 2013/287 du 04 septembre 2013 portant organisation\nArticle 1er : Les services…"
    preamble = _preamble(head)
    assert "2013/287" in preamble
    assert "Article 1er" not in preamble


# ── Type : le premier mot de type, non le plus spécifique ─────────────────────

@pytest.mark.parametrize("texte, attendu", [
    ("CIRCULAIRE N° 001 relative à l'exécution de la loi de finances 2025", "circulaire"),
    ("MINISTÈRE DES FINANCES CIREX 2025 relative à l'exécution des budgets", "circulaire"),
    ("DÉCRET N° 2013/287 du 04 septembre 2013 portant organisation", "decret"),
    ("LOI N° 2024/020 du 23 décembre 2024 portant fiscalité locale", "loi"),
    ("ARRÊTÉ N° 2011/A/MINADER portant cahier des charges", "arrete"),
    ("LOI ORGANIQUE N° 2018/011 relative au code de transparence", "loi_organique"),
    ("ORDONNANCE N° 81/02 du 29 juin 1981 portant organisation", "ordonnance"),
    ("DECREE No. 2024/100 to ratify the loan agreement", "decret"),
])
def test_type_suit_la_position_et_non_la_specificite(texte, attendu):
    """
    Un acte se nomme lui-même avant de citer les autres.

    Retenir la règle la plus spécifique faisait l'inverse : « loi » l'emportait
    sur « circulaire », et les circulaires d'exécution budgétaire du MINFI
    étaient classées parmi les lois.
    """
    assert _detect_type(texte) == attendu


def test_revision_de_la_constitution_est_classee_constitution():
    """
    Formellement une loi, mais c'est la Constitution que l'on cherche : le
    classement suit l'usage documentaire.
    """
    assert _detect_type(
        "LOI N° 96/06 du 18 janvier 1996 portant révision de la Constitution du 02 juin 1972"
    ) == "constitution"
    assert _detect_type("CONSTITUTION DE LA RÉPUBLIQUE DU CAMEROUN") == "constitution"


@pytest.mark.parametrize("texte", [
    "DÉCRET N° 2017/13441/PM la Constitution ; portant création",
    "REPUBLIC OF CAMEROON DECREE No 2022/310 la Constitution",
    "ARRÊTÉ N° 0019 portant cahier des charges la Constitution",
])
def test_un_visa_qui_a_fui_ne_fait_pas_une_constitution(texte):
    """
    « Constitution » doit désigner l'objet de l'acte, non un visa résiduel.

    Un motif large plaçait dans `01_constitution` tout décret dont le préambule
    mal découpé laissait passer « Vu la Constitution ; » — trois des quatre
    fichiers du dossier. La conséquence dépassait le rangement :
    `RerankingService._compute_metadata_weight` pondère le type
    « constitution » à 1,0, et ces décrets surclassaient de vraies lois dans
    les résultats de recherche.
    """
    assert _detect_type(texte) != "constitution"


def test_sans_mot_de_type_le_texte_ne_tranche_pas():
    """
    Un préambule sans désignation propre ne doit rien affirmer : `identify` se
    rabat alors sur le nom de fichier, et `doc_type_source` le consigne.
    """
    assert _detect_type(
        "portant incorporation au domaine privé de l'Etat de terrains la Constitution ;"
    ) is None


def test_arrete_d_application_d_un_decret_reste_un_arrete():
    """Les amorces « pour l'application de » sont retirées avant détection."""
    assert _detect_type(
        "ARRÊTÉ N° 0136 pour l'application du décret n° 2004/275 portant Code des marchés"
    ) == "arrete"


# ── Numéro ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("texte, attendu", [
    ("DÉCRET N° 2013/287 du 04 septembre", "2013/287"),
    # Le « ° » ressort en « 0 » ou en « " » après OCR.
    ("la loi n02004/017 du 22 juillet 2004", "2004/017"),
    ("la loi n\"2004/018 du 22 juillet", "2004/018"),
    # Formes anglophones et noms de fichiers des portails officiels : « No. »
    # avec point, tiret bas en séparateur, suffixe d'autorité.
    ("Decree No. 2024/100 of 3 April 2024", "2024/100"),
    ("Décret N_2020_773 of 24 December 2020", "2020/773"),
    ("DÉCRET N 2023_08500_PM OF 01 DEC 2023", "2023/08500/PM"),
    # Nom de fichier sans séparateur : le numéro doit s'arrêter avant l'objet,
    # et conserver ses zéros de tête — qui sont significatifs ici.
    ("ARRETE N 000062AMINDDEVEL DU 18 AVR 2022 fixant la nomenclature", "000062AMINDDEVEL"),
])
def test_extraction_du_numero(texte, attendu):
    assert _extract_act_number(texte) == attendu


def test_le_zero_mis_pour_un_degre_est_distingue_d_un_zero_significatif():
    """
    Le « ° » rendu en « 0 » par l'OCR ne doit pas être confondu avec les zéros
    de tête d'un vrai numéro.

    Admettre « 0 » comme variante du « ° » dans le motif amputait
    « N 000062AMINDDEVEL » de deux zéros. Le départage se fait sur un critère
    vérifiable : un zéro suivi d'un millésime et d'un séparateur est un « ° »
    mal lu, aucun numéro d'acte ne commençant par un zéro suivi d'une année.
    """
    assert _extract_act_number("la loi n02004/017 du 22 juillet") == "2004/017"
    assert _extract_act_number("ARRETE N 000062AMINDDEVEL DU 18") == "000062AMINDDEVEL"


def test_annee_isolee_n_est_pas_un_numero():
    """« n° 2011 » sans séquence est un reste de tampon ou d'OCR tronqué."""
    assert _extract_act_number("ARRETE N° 2011 portant création") is None


def test_un_mot_courant_ne_produit_pas_de_numero():
    """La tolérance au « No. » ne doit pas transformer « nombre » en numéro."""
    assert _extract_act_number("le nombre de 2024 agents de l'État") is None


def test_le_nom_d_origine_prime_sur_le_slug_d_un_classement_anterieur():
    """
    Le classement renomme les fichiers sous une forme canonique, plus pauvre
    que le nom d'origine. Rejouer l'inventaire sur une arborescence déjà
    classée faisait perdre numéros et dates : le registre d'identité
    (`identity_ledger.py`) rend le nom d'origine, qui reprend la main.
    """
    from pathlib import Path

    slug = Path("docs/corpus/07_decret/autre/decret-2020-10-02-on-the-establishment.pdf")
    original = "Decree No. 2022_170 of 23 May 2022 to ratify the Framework Agreement.pdf"

    depuis_slug = _name_as_text(slug)
    assert _extract_act_number(depuis_slug) is None
    assert _extract_date(depuis_slug) is None

    depuis_origine = _name_as_text(slug, original)
    # Comparaison sur la forme normalisée : le rendu lisible du nom de fichier
    # transforme les tirets bas en espaces, si bien que « 2022_170 » ressort
    # « 2022170 ». C'est la clé normalisée qui sert à comparer et à dédupliquer.
    assert normalize_act_number(_extract_act_number(depuis_origine)) == \
           normalize_act_number("2022/170")
    assert _extract_date(depuis_origine) == "2022-05-23"


def test_normalisation_rapproche_deux_graphies_du_meme_acte():
    """
    Un même arrêté lu dans le texte et dans un nom de fichier donne deux
    graphies ; sans normalisation, la déduplication les manque.
    """
    assert normalize_act_number("0011/A/MINDDEVEL") == \
           normalize_act_number("00011AMINDDEVEL") == "11AMINDDEVEL"
    assert normalize_act_number(None) is None


# ── Date ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("texte, attendu", [
    ("DÉCRET du 04 septembre 2013 portant", "2013-09-04"),
    ("DECREE of 23 December 2024 to lay down", "2024-12-23"),
    ("ARRÊTÉ du 1er mars 2011", "2011-03-01"),
])
def test_extraction_de_la_date(texte, attendu):
    assert _extract_date(texte) == attendu


def test_aucune_date_n_est_inventee():
    assert _extract_date("ARRÊTÉ N° 0019 portant cahier des charges") is None


def test_la_date_ancree_sur_du_prime_sur_une_date_nue():
    """
    Une date nue peut être un tampon d'enregistrement. La forme « du … » suit
    la désignation de l'acte et l'identifie.
    """
    assert _extract_date("0 6 1 8 ARRÊTÉ N° 2011 DU 15 mars 2011 portant") == "2011-03-15"


# ── Domaine ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("texte, attendu", [
    ("to ratify the loan agreement for the financing of the Ebolowa Road", "relations_internationales"),
    ("fixant les règles de police d'aérodrome et d'aviation civile", "transport_aviation"),
    ("relative à la création et l'utilisation des sites internet gouvernementaux", "numerique_telecoms"),
    ("fixant les attributions du Conseil Économique et Social", "electoral_institutionnel"),
    ("portant fiscalité locale des collectivités territoriales décentralisées", "decentralisation"),
    ("portant organisation du système d'enregistrement des faits d'état civil", "etat_civil"),
])
def test_detection_du_domaine(texte, attendu):
    assert _detect_domain(texte) == attendu


def test_domaine_inconnu_reste_autre():
    """« autre » est un domaine légitime, non un fourre-tout masqué."""
    assert _detect_domain("portant nomination de monsieur X") == "autre"


# ── Nom de fichier ────────────────────────────────────────────────────────────

def test_nom_de_fichier_separe_le_type_du_numero_colle():
    """
    « ARRETEN°000011AMINDDEVEL » : sans séparation, aucun motif de type ne
    s'applique et le fichier tombe dans « autre » alors que son nom dit
    exactement ce qu'il est.
    """
    from pathlib import Path

    rendered = _name_as_text(Path("docs/ARRETEN°000011AMINDDEVEL-DU-16-FEV-2021-fixant.pdf"))
    assert _detect_type(rendered) == "arrete"


def test_suffixe_de_copie_est_retire():
    from pathlib import Path

    assert "(1)" not in _name_as_text(Path("docs/Loi_N°96_06 (1).pdf"))


# ── Intitulé et slug ──────────────────────────────────────────────────────────

def test_intitule_commence_a_la_proposition_caracteristique():
    titre = _extract_title(
        "DÉCRET N° 2013/287 du 04 septembre 2013 portant organisation des services "
        "du Contrôle supérieur de l'Etat"
    )
    assert titre is not None
    assert titre.lower().startswith("portant organisation")


def test_slug_est_portable():
    assert slugify("Décret n° 2015/1374/PM — Équipement & Jeunesse") == \
           "decret-n-2015-1374-pm-equipement-jeunesse"
    assert slugify("") == "sans-titre"
