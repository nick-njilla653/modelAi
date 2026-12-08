"""
GOV-AI 2.0 — provenance des textes, et sens des relations affichées.

Registre d'actions : **D04** (versionner les textes et la provenance) et
**K04** (afficher correctement les relations).

## D04

La validation demandée : « audit de localisateurs sur échantillon ; cas de deux
articles 103 et version amendée ; aucune actualité juridique inférée de
l'ingestion ». Les trois sont ici.

Le modèle portait une seule date — `date_document`, une chaîne qui ne disait
pas laquelle des quatre elle était —, pas d'empreinte, et un `version` valant
« 1.0 » pour tous les documents.

## K04

La validation demandée : « tests des libellés ; aucun changement de sens entre
API et interface ». Le défaut constaté : l'interface affichait « art. 103 » en
laissant tomber le document, alors que l'API transmet `doc_title` et que
l'identité d'un article dans le graphe est le couple (document, numéro). Le
corpus contient deux codes pénaux.

S'y ajoute la collision relevée par la réconciliation des stockages :
« Chapter 1 » et « Section 1 » menaient tous deux au nœud « {doc}:1 ».
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ingestion.provenance import (  # noqa: E402
    LegalDates,
    LegalStatus,
    Locator,
    detect_printed_page,
    file_digest,
    page_offset,
    same_article_different_texts,
)
from app.services.knowledge_graph.graph_builder import article_number  # noqa: E402


# ── D04 : les quatre dates, distinctes ────────────────────────────────────────

def test_aucune_actualite_juridique_ne_se_deduit_de_l_ingestion():
    """
    L'exigence que D04 nomme. Un document ingéré il y a une heure peut être
    abrogé depuis dix ans : la date d'ingestion mesure le travail du système,
    pas l'état du droit.
    """
    dates = LegalDates(
        accessed_at=datetime.now(timezone.utc),
        ingested_at=datetime.now(timezone.utc),
    )
    assert dates.has_legal_date is False
    assert dates.legal_status() is LegalStatus.INCONNUE


def test_la_description_nomme_l_ingestion_pour_ce_qu_elle_est():
    """
    Quand aucune date juridique n'est connue, la phrase affichée doit le dire —
    et ne pas laisser la date d'ingestion passer pour une date de texte.
    """
    dates = LegalDates(ingested_at=datetime(2026, 12, 4, tzinfo=timezone.utc))
    phrase = dates.describe()
    assert "aucune date juridique établie" in phrase
    assert "ne dit rien de son actualité" in phrase


def test_un_texte_promulgue_et_applicable_est_en_vigueur():
    dates = LegalDates(
        promulgated_on=date(2005, 7, 27), applicable_from=date(2007, 1, 1)
    )
    assert dates.legal_status(at=date(2026, 12, 8)) is LegalStatus.EN_VIGUEUR


def test_un_texte_pas_encore_applicable_se_distingue():
    """
    Un décret pris en décembre peut n'entrer en vigueur qu'au 1er janvier : les
    deux dates ne disent pas la même chose, et les confondre ferait appliquer
    un texte avant l'heure.
    """
    dates = LegalDates(
        promulgated_on=date(2026, 12, 1), applicable_from=date(2027, 1, 1)
    )
    assert dates.legal_status(at=date(2026, 12, 8)) is LegalStatus.PAS_ENCORE_APPLICABLE


def test_une_version_amendee_se_distingue_de_l_originale():
    """
    Le cas « version amendée » que D04 nomme. Sans ce lien, les deux textes
    paraissent sans rapport, et le plus ancien peut être cité comme s'il était
    toujours le droit applicable.
    """
    dates = LegalDates(promulgated_on=date(2005, 7, 27))
    assert dates.legal_status(at=date(2026, 1, 1)) is LegalStatus.EN_VIGUEUR
    assert (
        dates.legal_status(at=date(2026, 1, 1), amended_by="doc-2019")
        is LegalStatus.MODIFIE
    )


def test_la_description_separe_les_deux_dates_juridiques():
    dates = LegalDates(
        promulgated_on=date(2005, 7, 27), applicable_from=date(2007, 1, 1)
    )
    phrase = dates.describe()
    assert "pris le 2005-07-27" in phrase
    assert "applicable depuis le 2007-01-01" in phrase


def test_une_date_identique_n_est_pas_repetee():
    dates = LegalDates(
        promulgated_on=date(2005, 7, 27), applicable_from=date(2005, 7, 27)
    )
    assert dates.describe().count("2005-07-27") == 1


def test_la_serialisation_nomme_chaque_date():
    dates = LegalDates(
        accessed_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        ingested_at=datetime(2026, 11, 2, tzinfo=timezone.utc),
        promulgated_on=date(2005, 7, 27),
    )
    publie = dates.as_dict()
    assert set(publie) == {
        "accede_le",
        "ingere_le",
        "pris_le",
        "applicable_depuis",
        "actualite_juridique",
    }
    assert publie["applicable_depuis"] is None


# ── D04 : deux articles 103 ───────────────────────────────────────────────────

CPP = "Code de procédure pénale"
PENAL = "Code pénal"


def test_un_article_sans_document_est_ambigu():
    """
    Le cas que D04 nomme : le corpus contient deux codes pénaux, et « art. 103 »
    y désigne deux dispositions différentes.
    """
    locator = Locator(doc_title="", article="art. 103")
    assert locator.is_ambiguous is True
    with pytest.raises(ValueError, match="ambigu"):
        locator.cite()


def test_le_document_vient_toujours_en_premier():
    """C'est lui qui donne son sens au numéro d'article."""
    locator = Locator(doc_title=CPP, article="art. 103", physical_page=12, printed_page=8)
    reference = locator.cite()
    assert reference.startswith(CPP)
    assert "art. 103" in reference


def test_deux_articles_103_dans_deux_codes_sont_reperes():
    locators = [
        Locator(doc_title=CPP, article="103"),
        Locator(doc_title=PENAL, article="103"),
        Locator(doc_title=CPP, article="118"),
    ]
    assert same_article_different_texts(locators) == ["103"]


def test_un_numero_propre_a_un_seul_texte_n_est_pas_signale():
    locators = [
        Locator(doc_title=CPP, article="118"),
        Locator(doc_title=PENAL, article="200"),
    ]
    assert same_article_different_texts(locators) == []


# ── D04 : page physique et page imprimée ──────────────────────────────────────

def test_la_page_imprimee_est_citee_et_la_page_fichier_suit():
    """
    Un PDF à page de garde et sommaire décale la pagination. Citer « p. 12 »
    envoie le lecteur à la page 8 de l'ouvrage ; citer « p. 8 » rend le passage
    introuvable dans le fichier. Les deux sont donc données.
    """
    locator = Locator(doc_title=CPP, article="art. 103", physical_page=12, printed_page=8)
    reference = locator.cite()
    assert "p. 8" in reference
    assert "page 12 du fichier" in reference


def test_une_pagination_non_lue_est_annoncee_comme_telle():
    """
    Fréquent sur un scan. Le localisateur dit qu'il donne la page du fichier,
    plutôt que de la faire passer pour celle de l'ouvrage.
    """
    locator = Locator(doc_title=CPP, article="art. 103", physical_page=12)
    reference = locator.cite()
    assert "page 12 du fichier" in reference
    assert "p. 12," not in reference


def test_pas_de_mention_redondante_quand_les_pages_coincident():
    locator = Locator(doc_title=CPP, physical_page=8, printed_page=8)
    reference = locator.cite()
    assert "p. 8" in reference
    assert "du fichier" not in reference


@pytest.mark.parametrize(
    "texte,attendu",
    [
        ("Article 103 : texte de la disposition.\n\n8", 8),
        ("- 8 -\nArticle 103 : texte.", 8),
        ("[12]\nTexte.", 12),
        ("Texte.\npage 8", 8),
        ("Texte.\n8 / 240", 8),
    ],
)
def test_un_numero_de_page_isole_est_lu(texte, attendu):
    assert detect_printed_page(texte) == attendu


def test_un_numero_d_article_n_est_pas_pris_pour_une_page():
    """
    Le motif exige que le nombre soit seul sur sa ligne, ou explicitement
    étiqueté. Sans cela, « Article 103 » livrerait la page 103.
    """
    assert detect_printed_page("Article 103 : la garde à vue ne peut excéder…") is None


def test_un_montant_au_milieu_du_texte_n_est_pas_une_page():
    assert detect_printed_page("Le montant est de 750000 francs selon le texte.") is None


def test_une_page_sans_pagination_lisible_rend_none():
    assert detect_printed_page("") is None
    assert detect_printed_page("   \n  \n ") is None


def test_le_decalage_se_calcule_et_se_constate():
    """
    Constant sur la plupart des ouvrages. L'outil ne l'applique pas tout seul
    — un ouvrage à pagination multiple en serait faussé — mais l'expose pour
    qu'un audit d'échantillon le constate.
    """
    assert page_offset(12, 8) == 4
    assert page_offset(12, None) is None


# ── D04 : empreinte ───────────────────────────────────────────────────────────

def test_l_empreinte_identifie_le_contenu_et_non_le_nom(tmp_path):
    """
    Seule identité qui survive au renommage et au déplacement : c'est elle qui
    a permis au registre du corpus de retrouver 547 noms d'origine après
    classement.
    """
    premier = tmp_path / "loi.pdf"
    premier.write_bytes(b"contenu de controle")
    renomme = tmp_path / "loi-96-06-renommee.pdf"
    renomme.write_bytes(b"contenu de controle")
    autre = tmp_path / "autre.pdf"
    autre.write_bytes(b"contenu different")

    assert file_digest(premier) == file_digest(renomme)
    assert file_digest(premier) != file_digest(autre)
    assert len(file_digest(premier)) == 64


def test_l_empreinte_se_lit_par_tranches(tmp_path):
    """Un code scanné pèse des dizaines de mégaoctets : on ne le charge pas."""
    gros = tmp_path / "gros.pdf"
    gros.write_bytes(b"x" * (3 << 20))
    assert file_digest(gros, chunk_bytes=1024) == file_digest(gros)


# ── K04 : un libellé de division n'est pas une disposition ────────────────────

@pytest.mark.parametrize("libelle", ["Article 103", "Section 1", "art. 103 bis", "ARTICLE 12"])
def test_une_disposition_livre_son_numero(libelle):
    assert article_number(libelle) is not None


@pytest.mark.parametrize(
    "libelle",
    [
        "Chapter 1",
        "Chapitre II",
        "Titre préliminaire 1",
        "Title 3",
        "Livre 2",
        "Book 1",
        "Partie 1",
        "Annexe 2",
    ],
)
def test_un_libelle_de_division_ne_livre_aucun_numero(libelle):
    """
    La collision relevée par la réconciliation : « Chapter 1 » et « Section 1 »
    menaient tous deux au nœud « {doc}:1 ». Un passage retrouvé sous l'un
    traversait alors vers la disposition de l'autre, sans erreur visible.
    """
    assert article_number(libelle) is None


def test_la_collision_chapter_section_est_resolue():
    assert article_number("Chapter 1") != article_number("Section 1")
    assert article_number("Section 1") == "1"


def test_un_article_qui_nomme_un_chapitre_reste_un_article():
    """
    Le motif est ancré au début du libellé : c'est le premier mot qui dit ce
    que le libellé désigne.
    """
    assert article_number("Article 5 du chapitre II") == "5"


def test_une_continuation_n_a_toujours_pas_de_noeud():
    """Garde sur le comportement antérieur, que la correction ne doit pas casser."""
    assert article_number("Section 10 (cont.)") is None
    assert article_number("Article 636 (suite)") is None


# ── K04 : aucun changement de sens entre API et interface ─────────────────────

def test_l_interface_affiche_le_texte_avec_chaque_article():
    """
    Garde sur la source de l'interface : elle affichait « art. 103 » en
    laissant tomber `doc_title`, que l'API transmet pourtant. Avec deux codes
    pénaux au corpus, le numéro seul désigne deux dispositions — l'interface
    disait donc autre chose que l'API.
    """
    source = (ROOT / "frontend" / "src" / "components" / "Message.tsx").read_text(
        encoding="utf-8"
    )
    assert "a.doc_title ? `art. ${a.number} (${a.doc_title})`" in source


def test_l_interface_ne_presente_pas_une_mention_comme_une_competence():
    source = (ROOT / "frontend" / "src" / "components" / "Message.tsx").read_text(
        encoding="utf-8"
    )
    assert "une mention n'établit pas une compétence" in source
    # Le décompte de relations ne doit pas se lire comme un degré de confiance.
    assert "non un" in source and "degré" in source


def test_l_interface_distingue_l_autorite_signataire_de_la_mention():
    """
    « Émettrice » est une relation établie — l'autorité signataire relevée au
    préambule — et se distingue d'une simple mention. Les deux portent donc
    des libellés différents.
    """
    source = (ROOT / "frontend" / "src" / "components" / "Message.tsx").read_text(
        encoding="utf-8"
    )
    assert "Autorité signataire de" in source
    assert "Nommée par les dispositions retrouvées" in source
