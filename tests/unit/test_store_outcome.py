"""
GOV-AI 2.0 — un succès partiel ne doit pas pouvoir se lire comme un succès.

Registre d'actions : **I01** (rendre les succès partiels explicites).

Les cas vérifiés ici sont ceux qui se sont réellement produits sur la pile, et
chacun était silencieux :

  — un index non sollicité faute de service d'embedding, le document étant
    malgré tout déclaré ingéré ;
  — une écriture partielle, dont le nombre n'était comparé à rien ;
  — une suppression qui ne supprimait rien et répondait « deleted ».

Le module ne rend pas les écritures plus fiables : il interdit d'appeler
« complet » ce qui ne l'est pas. Ce sont donc ces interdictions que l'on teste.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ingestion.store_outcome import (  # noqa: E402
    StoreName,
    StoreOutcome,
    StoreWrite,
    WriteStatus,
)


# ── Issue d'un stockage ───────────────────────────────────────────────────────

def test_tout_ecrit_est_complet():
    write = StoreWrite(store=StoreName.MILVUS, expected=300, written=300)
    assert write.status is WriteStatus.COMPLET
    assert write.shortfall == 0


def test_une_ecriture_partielle_est_partielle():
    write = StoreWrite(store=StoreName.ELASTICSEARCH, expected=300, written=298)
    assert write.status is WriteStatus.PARTIEL
    assert write.shortfall == 2


def test_une_absence_de_confirmation_n_est_pas_un_succes():
    """
    Même convention que les mesures du lot L1 : un manque n'est pas un zéro, et
    une absence de preuve n'est pas une preuve. `written=None` signifie que le
    stockage n'a rien confirmé — l'issue est inconnue, pas réussie.
    """
    write = StoreWrite(store=StoreName.MILVUS, expected=300, written=None)
    assert write.status is WriteStatus.INCONNU
    assert write.shortfall is None


def test_une_erreur_est_un_echec_meme_avec_des_ecritures():
    """
    Une erreur survenue après des écritures laisse le stockage dans un état que
    personne n'a voulu. L'appeler « partiel » suggérerait qu'il suffit de
    compléter ; c'est un échec, et il faut réconcilier.
    """
    write = StoreWrite(
        store=StoreName.ELASTICSEARCH, expected=300, written=120, error="timeout"
    )
    assert write.status is WriteStatus.ECHEC


def test_un_stockage_non_sollicite_porte_son_motif():
    write = StoreWrite(
        store=StoreName.MILVUS,
        expected=300,
        skipped_reason="aucun service d'embedding configuré",
    )
    assert write.status is WriteStatus.NON_SOLLICITE
    assert write.shortfall is None


# ── Verdict d'ensemble ────────────────────────────────────────────────────────

def _outcome(*writes: StoreWrite) -> StoreOutcome:
    outcome = StoreOutcome(operation="indexation du document d1")
    for write in writes:
        outcome.add(write)
    return outcome


def test_tous_complets_donne_complet():
    outcome = _outcome(
        StoreWrite(store=StoreName.POSTGRES, expected=10, written=10),
        StoreWrite(store=StoreName.MILVUS, expected=10, written=10),
        StoreWrite(store=StoreName.ELASTICSEARCH, expected=10, written=10),
    )
    assert outcome.status is WriteStatus.COMPLET
    assert outcome.complete is True
    assert outcome.warnings() == []


def test_un_seul_index_partiel_empeche_le_complet():
    outcome = _outcome(
        StoreWrite(store=StoreName.POSTGRES, expected=10, written=10),
        StoreWrite(store=StoreName.MILVUS, expected=10, written=10),
        StoreWrite(store=StoreName.ELASTICSEARCH, expected=10, written=7),
    )
    assert outcome.status is WriteStatus.PARTIEL
    assert outcome.complete is False


def test_un_echec_domine_un_partiel():
    """
    Le verdict est celui du pire stockage requis, non une moyenne : il sert à
    décider quoi faire, et c'est le pire cas qui le commande.
    """
    outcome = _outcome(
        StoreWrite(store=StoreName.MILVUS, expected=10, error="connexion refusée"),
        StoreWrite(store=StoreName.ELASTICSEARCH, expected=10, written=7),
    )
    assert outcome.status is WriteStatus.ECHEC


def test_un_stockage_requis_non_sollicite_est_un_echec():
    """
    Le cas constaté : sans service d'embedding, ni Milvus ni Elasticsearch
    n'étaient écrits, et l'ingestion répondait « completed ». Le document
    existait sans être retrouvable, et rien ne le disait.
    """
    outcome = _outcome(
        StoreWrite(store=StoreName.POSTGRES, expected=10, written=10),
        StoreWrite(
            store=StoreName.MILVUS,
            expected=10,
            skipped_reason="aucun service d'embedding configuré",
        ),
        StoreWrite(
            store=StoreName.ELASTICSEARCH,
            expected=10,
            skipped_reason="aucun service d'embedding configuré",
        ),
    )
    assert outcome.status is WriteStatus.ECHEC
    assert outcome.complete is False


def test_un_stockage_facultatif_en_echec_ne_fait_pas_echouer():
    """
    Le graphe dégrade les réponses par son absence, il ne les fausse pas : son
    échec est rapporté sans invalider l'ingestion.
    """
    outcome = _outcome(
        StoreWrite(store=StoreName.POSTGRES, expected=10, written=10),
        StoreWrite(store=StoreName.MILVUS, expected=10, written=10),
        StoreWrite(store=StoreName.ELASTICSEARCH, expected=10, written=10),
        StoreWrite(
            store=StoreName.GRAPH, expected=0, error="neo4j indisponible", required=False
        ),
    )
    assert outcome.status is WriteStatus.COMPLET
    assert "facultatif" in outcome.message()


def test_une_issue_sans_stockage_requis_est_inconnue():
    outcome = _outcome(
        StoreWrite(store=StoreName.GRAPH, expected=0, written=0, required=False)
    )
    assert outcome.status is WriteStatus.INCONNU


# ── Message exploitable ───────────────────────────────────────────────────────

def test_le_message_nomme_le_stockage_et_le_manque():
    """
    La validation demandée par I01 est que le message soit exploitable. « Échec
    partiel » n'indique ni quoi réessayer ni ce qui est déjà écrit ; le nom du
    stockage et les deux nombres l'indiquent.
    """
    outcome = _outcome(
        StoreWrite(store=StoreName.MILVUS, expected=300, written=300),
        StoreWrite(store=StoreName.ELASTICSEARCH, expected=300, written=298),
    )
    message = outcome.message()
    assert "elasticsearch" in message
    assert "298/300" in message
    assert "milvus" not in message  # ce qui va bien n'encombre pas le message


def test_le_message_complet_donne_le_volume():
    outcome = _outcome(StoreWrite(store=StoreName.MILVUS, expected=42, written=42))
    assert "42" in outcome.message()


def test_le_message_d_un_non_sollicite_donne_le_motif():
    outcome = _outcome(
        StoreWrite(
            store=StoreName.ELASTICSEARCH,
            expected=10,
            skipped_reason="aucun service d'embedding configuré",
        )
    )
    assert "aucun service d'embedding configuré" in outcome.message()


# ── Suppression : le défaut prouvé sur la pile ────────────────────────────────

def test_une_suppression_sans_effet_ne_passe_pas_pour_un_succes():
    """
    Le défaut mesuré le 4 décembre 2026 : la route de suppression interrogeait
    `doc_id.keyword`, champ absent du mapping, et Elasticsearch supprimait zéro
    entrée en rendant 200. La route répondait `{"status": "deleted"}`.

    Le nombre attendu relevé dans PostgreSQL avant la suppression est ce qui
    rend l'écart visible : sans lui, « 0 supprimé » est indiscernable d'un
    succès.
    """
    outcome = StoreOutcome(operation="suppression du document d1")
    outcome.add(StoreWrite(store=StoreName.POSTGRES, expected=2, written=2))
    outcome.add(StoreWrite(store=StoreName.MILVUS, expected=2, written=2))
    outcome.add(StoreWrite(store=StoreName.ELASTICSEARCH, expected=2, written=0))

    assert outcome.complete is False
    assert outcome.status is WriteStatus.PARTIEL
    assert "elasticsearch 0/2" in outcome.message()


def test_une_suppression_deja_faite_est_complete():
    """
    Idempotence : supprimer deux fois le même document ne doit pas échouer. Le
    second appel ne trouve rien à supprimer nulle part, et zéro attendu pour
    zéro supprimé est une issue complète, non une anomalie.
    """
    outcome = StoreOutcome(operation="suppression du document d1")
    for store in (StoreName.POSTGRES, StoreName.MILVUS, StoreName.ELASTICSEARCH):
        outcome.add(StoreWrite(store=store, expected=0, written=0))
    assert outcome.complete is True


def test_la_serialisation_porte_le_detail_par_stockage():
    outcome = _outcome(
        StoreWrite(store=StoreName.MILVUS, expected=10, written=10),
        StoreWrite(store=StoreName.ELASTICSEARCH, expected=10, written=0),
    )
    published = outcome.as_dict()
    assert published["complet"] is False
    assert published["statut"] == "partiel"
    assert {s["stockage"] for s in published["stockages"]} == {"milvus", "elasticsearch"}
    es = next(s for s in published["stockages"] if s["stockage"] == "elasticsearch")
    assert es["manquant"] == 10


@pytest.mark.parametrize(
    "ecrit,attendu_statut",
    [(0, WriteStatus.PARTIEL), (5, WriteStatus.PARTIEL), (10, WriteStatus.COMPLET)],
)
def test_le_statut_suit_le_nombre_ecrit(ecrit, attendu_statut):
    write = StoreWrite(store=StoreName.MILVUS, expected=10, written=ecrit)
    assert write.status is attendu_statut


def test_un_surplus_ecrit_ne_compte_pas_comme_un_manque():
    """
    Un stockage qui rend plus que demandé est anormal, mais le manque est nul :
    `shortfall` ne doit pas devenir négatif et masquer le signe de l'écart.
    """
    write = StoreWrite(store=StoreName.ELASTICSEARCH, expected=10, written=12)
    assert write.shortfall == 0
    assert write.status is WriteStatus.PARTIEL
