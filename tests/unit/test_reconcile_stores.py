"""
GOV-AI 2.0 — la règle de décision de la réconciliation des stockages.

Registre d'actions : **I03** (vérifier les deux périmètres).

Les accès réseau sont hors de ces tests : ce qui doit être juste, c'est la
comparaison. Trois choses s'y jouent, et chacune a déjà été prise de travers :

  — l'égalité des **totaux** ne prouve rien. Le cas provoqué le 4 décembre 2026
    sur la pile réelle : PostgreSQL 1 226, Elasticsearch 1 226, et pourtant un
    chunk manquant et un orphelin. Un comptage ne pouvait pas le voir ;
  — le graphe ne vit pas dans le même espace de clés que les chunks.
    Comparer « Section 10 » à « 10 » annonçait 1 185 articles manquants et 987
    orphelins là où les deux stockages désignaient le même ensemble ;
  — une fuite du périmètre conversationnel n'est pas un écart d'index. Elle
    doit faire échouer le contrôle pour elle-même, même si les trois stockages
    concordent parfaitement.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ingest.reconcile_stores import (  # noqa: E402
    PerimeterCheck,
    compare_identifiers,
    graph_identifiers,
    overall_verdict,
)


# ── Comparaison d'un stockage ─────────────────────────────────────────────────

def test_memes_identifiants_donne_coherent():
    comparison = compare_identifiers("milvus", {"a", "b"}, {"a", "b"})
    assert comparison.coherent is True
    assert comparison.missing == []
    assert comparison.orphans == []


def test_des_totaux_egaux_ne_suffisent_pas():
    """
    Le cas constaté : autant d'entrées de part et d'autre, et deux ensembles
    différents. C'est la raison d'être de cet outil.
    """
    comparison = compare_identifiers("elasticsearch", {"a", "b"}, {"a", "c"})
    assert comparison.truth_count == comparison.store_count == 2
    assert comparison.coherent is False
    assert comparison.missing == ["b"]
    assert comparison.orphans == ["c"]


def test_les_deux_directions_sont_distinguees():
    """
    Un manquant se réindexe, un orphelin se purge. Les confondre dans un unique
    « écart » laisse choisir la mauvaise réparation.
    """
    comparison = compare_identifiers("elasticsearch", {"a", "b", "c"}, {"a", "d"})
    assert comparison.missing == ["b", "c"]
    assert comparison.orphans == ["d"]


def test_un_stockage_injoignable_n_est_pas_coherent():
    """
    Un stockage dont on n'a rien pu lire est inconnu, non conforme. Le déclarer
    cohérent ferait passer une panne pour un succès — même convention que les
    mesures du lot L1, où un manque n'est pas un zéro.
    """
    comparison = compare_identifiers(
        "milvus", {"a", "b"}, set(), unavailable="ConnectionError: refusée"
    )
    assert comparison.coherent is False
    assert comparison.unavailable is not None
    assert comparison.as_dict()["indisponible"] == "ConnectionError: refusée"


def test_un_stockage_vide_face_a_une_verite_peuplee():
    comparison = compare_identifiers("elasticsearch", {"a", "b", "c"}, set())
    assert comparison.missing == ["a", "b", "c"]
    assert comparison.coherent is False


# ── Espace de clés du graphe ──────────────────────────────────────────────────

DOC = "7866590d-e00f-4723-ad03-2499415d5958"


def test_un_libelle_devient_l_identifiant_du_noeud():
    """
    « Section 10 » dans PostgreSQL, « {doc}:10 » dans le graphe. La traduction
    passe par `article_number`, la fonction qu'emploie le peuplement.
    """
    expected, _, _ = graph_identifiers({(DOC, "Section 10")})
    assert expected == {f"{DOC}:10"}


def test_une_continuation_n_a_pas_de_noeud():
    """
    « (cont.) » et « (suite) » désignent le même article que le passage
    précédent : leur créer un nœud dupliquerait la disposition. Elles sont donc
    rapportées à part, et non comptées comme manquantes.
    """
    expected, _, unnumbered = graph_identifiers({(DOC, "Section 10 (cont.)")})
    assert expected == set()
    assert unnumbered == [(DOC, "Section 10 (cont.)")]


def test_les_collisions_de_libelles_sont_rapportees():
    """
    Deux libellés distincts menant au même nœud : un passage retrouvé sous
    l'un traverserait vers la disposition de l'autre, sans erreur visible.

    Ce test a changé d'exemple deux fois, et chaque fois parce qu'un correctif
    avait supprimé la collision précédente :

      — « Chapter 1 » / « Section 1 » : écarté par l'action K04, un libellé
        de division ne livrant plus de numéro ;
      — « Article 103 » / « Section 103 » : reconnu comme la même disposition
        en deux langues, ce qu'il est dans un acte bilingue.

    Reste le cas où les libellés diffèrent par autre chose que le mot qui
    nomme la disposition : « Article 103 » et « Article 103 modifié » désignent
    peut-être deux versions, et les réunir en un nœud fait perdre la
    distinction.
    """
    expected, collisions, _ = graph_identifiers(
        {(DOC, "Article 103"), (DOC, "Article 103 modifié")}
    )
    assert expected == {f"{DOC}:103"}
    assert collisions == {f"{DOC}:103": {"Article 103", "Article 103 modifié"}}


def test_un_libelle_de_division_ne_collisionne_plus_avec_une_disposition():
    """
    La collision corrigée, vérifiée ici du côté de l'outil de réconciliation :
    « Chapter 1 » n'a plus de nœud, et se retrouve parmi les libellés sans
    numéro plutôt que de partager celui de « Section 1 ».
    """
    expected, collisions, unnumbered = graph_identifiers(
        {(DOC, "Chapter 1"), (DOC, "Section 1")}
    )
    assert expected == {f"{DOC}:1"}
    assert collisions == {}
    assert (DOC, "Chapter 1") in unnumbered


def test_deux_articles_distincts_ne_collisionnent_pas():
    _, collisions, _ = graph_identifiers({(DOC, "Section 1"), (DOC, "Section 2")})
    assert collisions == {}


def test_un_meme_numero_dans_deux_documents_reste_distinct():
    """
    L'article 103 de deux textes différents est deux dispositions : le document
    fait partie de la clé, sans quoi la traversée mélangerait deux codes.
    """
    autre = "7b7f4632-56bf-4745-93cd-c4377f51531d"
    expected, collisions, _ = graph_identifiers(
        {(DOC, "Article 103"), (autre, "Article 103")}
    )
    assert expected == {f"{DOC}:103", f"{autre}:103"}
    assert collisions == {}


# ── Verdict d'ensemble ────────────────────────────────────────────────────────

def _sealed(count: int = 12) -> PerimeterCheck:
    return PerimeterCheck(session_chunk_count=count)


def test_tout_concordant_et_etanche_est_conforme():
    comparisons = [
        compare_identifiers("milvus", {"a"}, {"a"}),
        compare_identifiers("elasticsearch", {"a"}, {"a"}),
    ]
    verdict = overall_verdict(comparisons, _sealed())
    assert verdict["conforme"] is True
    assert verdict["motifs"] == []


def test_une_fuite_suffit_a_faire_echouer():
    """
    Une pièce jointe de conversation retrouvée dans l'index global serait lue
    dans la réponse d'un autre utilisateur. Ce n'est pas un écart d'index, et
    des stockages par ailleurs parfaits ne l'excusent pas.
    """
    comparisons = [compare_identifiers("milvus", {"a"}, {"a"})]
    fuite = PerimeterCheck(session_chunk_count=12, leaked_to_milvus=["s1"])
    verdict = overall_verdict(comparisons, fuite)
    assert verdict["conforme"] is False
    assert any("fuite" in motif for motif in verdict["motifs"])


def test_une_etancheite_non_verifiable_n_est_pas_une_etancheite():
    comparisons = [compare_identifiers("milvus", {"a"}, {"a"})]
    inconnue = PerimeterCheck(session_chunk_count=12, unavailable="ES injoignable")
    verdict = overall_verdict(comparisons, inconnue)
    assert verdict["conforme"] is False
    assert any("non vérifiable" in motif for motif in verdict["motifs"])


def test_le_motif_nomme_les_stockages_en_ecart():
    comparisons = [
        compare_identifiers("milvus", {"a"}, {"a"}),
        compare_identifiers("elasticsearch", {"a", "b"}, {"a"}),
    ]
    verdict = overall_verdict(comparisons, _sealed())
    assert verdict["conforme"] is False
    assert "elasticsearch" in verdict["motifs"][0]
    assert "milvus" not in verdict["motifs"][0]


def test_un_perimetre_sans_piece_jointe_est_etanche():
    verdict = overall_verdict([compare_identifiers("milvus", set(), set())], _sealed(0))
    assert verdict["conforme"] is True


# ── Traduction bilingue contre ambiguïté réelle ───────────────────────────────

def test_un_acte_bilingue_ne_produit_pas_de_collision():
    """
    Un acte camerounais bilingue porte « Article 10 » en français et
    « Section 10 » en anglais : deux écritures de la **même** disposition, et
    les réunir en un nœud est juste.

    Vérifié sur le corpus : « Article 10." En cas de refus de déclaration… »
    et « Section 10: In the event of refusal to declare… » sont le même
    article de la loi de 2006 sur la déclaration des biens.

    Sans ce discernement, l'outil signalait 49 collisions sur 25 documents,
    toutes attendues. Noyer les vraies ambiguïtés sous des faux positifs
    revient à n'en signaler aucune.
    """
    _, collisions, _ = graph_identifiers({(DOC, "Article 10"), (DOC, "Section 10")})
    assert collisions == {}


def test_une_subdivision_reste_une_ambiguite():
    """
    « Alinéa 6 » et « Article 6 » ne sont pas deux langues : un alinéa est une
    subdivision d'un article. Relevé sur le corpus élargi, et c'est la seule
    collision qui restait une fois les traductions écartées.

    `article_number` écarte désormais les alinéas, si bien que le couple ne
    produit plus qu'un seul identifiant — mais la règle de détection doit
    rester capable de distinguer ce cas d'une traduction.
    """
    from scripts.ingest.reconcile_stores import _meme_disposition_deux_langues

    assert _meme_disposition_deux_langues({"Article 10", "Section 10"}) is True
    assert _meme_disposition_deux_langues({"Alinéa 6", "Article 6"}) is False
    assert _meme_disposition_deux_langues({"Chapter 1", "Section 1"}) is False
