"""
GOV-AI 2.0 — ce qui est versionné ne doit porter ni chemin de machine ni secret.

Le dépôt conserve la chaîne de provenance du corpus : le registre d'identité et
les journaux de classement. Ces pièces sont relues sur une autre machine, et
publiées avec le mémoire. Deux façons de les rendre inutilisables ou indiscrètes
sont vérifiées ici :

  — un chemin absolu, qui inscrit le nom de session de la machine ayant classé
    et ne désigne rien ailleurs (`portable_path`, `relocate_journal`) ;
  — un secret recopié dans le gel des conditions de mesure, que le masquage par
    nom de paramètre ne voyait pas quand il était logé dans une URL de
    connexion (`mask_url_credentials`).

Les deux défauts ont été constatés sur des fichiers réels avant d'être corrigés.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.bench.freeze_manifest import (  # noqa: E402
    _is_secret_name,
    mask_url_credentials,
)
from scripts.corpus.identity_ledger import build_from_journals  # noqa: E402
from scripts.corpus.organize_corpus import (  # noqa: E402
    portable_path,
    relocate_journal,
    resolve_journal_path,
)

SEPARATEUR_WINDOWS = chr(92)


# ── Chemins portables ─────────────────────────────────────────────────────────

def test_un_chemin_du_depot_devient_relatif():
    rendu = portable_path(ROOT / "docs" / "corpus" / "03_loi" / "acte.pdf")
    assert rendu == "docs/corpus/03_loi/acte.pdf"


def test_un_chemin_relatif_n_emploie_pas_le_separateur_de_la_machine():
    """Un journal écrit sous Windows doit se relire sous Linux, et inversement."""
    rendu = portable_path(ROOT / "docs" / "corpus" / "acte.pdf")
    assert SEPARATEUR_WINDOWS not in rendu


def test_un_chemin_hors_depot_reste_absolu(tmp_path):
    """
    Un corpus placé ailleurs ne peut pas être relativisé : le chemin absolu est
    alors la seule indication exacte, et vaut mieux qu'une forme portable fausse.
    """
    dehors = tmp_path / "corpus_externe" / "acte.pdf"
    assert Path(portable_path(dehors)).is_absolute()


def test_le_chemin_consigne_se_relit_ici():
    origine = ROOT / "docs" / "corpus" / "08_arrete" / "acte.pdf"
    assert resolve_journal_path(portable_path(origine)) == origine


def test_un_ancien_journal_absolu_reste_annulable(tmp_path):
    """
    Les journaux antérieurs à la forme portable portent des chemins absolus ;
    ils doivent rester exploitables, sinon la correction détruirait la
    possibilité d'annuler les classements déjà faits.
    """
    absolu = tmp_path / "acte.pdf"
    assert resolve_journal_path(str(absolu)) == absolu


# ── Relocalisation d'un journal déjà écrit ────────────────────────────────────

def _journal_absolu(tmp_path: Path) -> Path:
    source = ROOT / "docs" / "ToChunks" / "Loi n 96-06.pdf"
    destination = ROOT / "docs" / "corpus" / "03_loi" / "loi-96-06.pdf"
    journal = tmp_path / "classement_20260101_000000.json"
    journal.write_text(
        json.dumps({
            "executed_at": "2026-01-01T00:00:00+00:00",
            "manifest": str(ROOT / "metadata" / "corpus" / "manifest_corpus.json"),
            "operation_count": 1,
            "operations": [{
                "action": "déplacé",
                "source": str(source),
                "destination": str(destination),
                "sha256": "a" * 64,
            }],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return journal


def test_relocaliser_remplace_les_chemins_et_garde_la_piece(tmp_path):
    journal = _journal_absolu(tmp_path)
    resultat = relocate_journal(journal)

    data = json.loads(journal.read_text(encoding="utf-8"))
    operation = data["operations"][0]

    assert resultat["chemins_reecrits"] == 3
    assert operation["source"] == "docs/ToChunks/Loi n 96-06.pdf"
    assert operation["destination"] == "docs/corpus/03_loi/loi-96-06.pdf"
    assert data["manifest"] == "metadata/corpus/manifest_corpus.json"
    # L'action, l'empreinte et l'horodatage sont la pièce elle-même.
    assert operation["action"] == "déplacé"
    assert operation["sha256"] == "a" * 64
    assert data["executed_at"] == "2026-01-01T00:00:00+00:00"


def test_relocaliser_sans_apply_ne_touche_pas_au_fichier(tmp_path):
    journal = _journal_absolu(tmp_path)
    avant = journal.read_text(encoding="utf-8")
    resultat = relocate_journal(journal, apply=False)
    assert resultat["chemins_reecrits"] == 3
    assert journal.read_text(encoding="utf-8") == avant


def test_relocaliser_est_idempotent(tmp_path):
    journal = _journal_absolu(tmp_path)
    relocate_journal(journal)
    assert relocate_journal(journal)["chemins_reecrits"] == 0


def test_le_nom_d_origine_survit_a_la_relocalisation(tmp_path):
    """
    Le registre se reconstitue des journaux : si la relocalisation leur faisait
    perdre le nom reçu, elle détruirait ce qu'elle est censée rendre conservable.
    """
    journal = _journal_absolu(tmp_path)
    relocate_journal(journal)
    resultat = build_from_journals(tmp_path, tmp_path / "ledger.json")
    entries = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))["entries"]

    assert resultat["noms_recuperes"] == 1
    assert entries["a" * 64]["original_filename"] == "Loi n 96-06.pdf"


# ── Masquage dans le gel des conditions de mesure ─────────────────────────────

@pytest.mark.parametrize("nom", [
    "jwt_secret_key", "neo4j_password", "elasticsearch_password",
    "openai_api_key", "hf_token", "database_dsn",
])
def test_un_parametre_sensible_est_masque(nom):
    assert _is_secret_name(nom) is True


@pytest.mark.parametrize("nom", [
    "llm_max_tokens", "max_new_tokens", "llm_num_ctx",
    "milvus_collection_chunks", "embedding_dim", "keyword_weight",
])
def test_un_compteur_de_jetons_n_est_pas_un_secret(nom):
    """
    Le masquage par sous-chaîne attrapait « token » dans `llm_max_tokens`. Un
    paramètre masqué devient un dictionnaire, et l'empreinte ne retient que les
    scalaires : la limite de génération sortait de l'empreinte, et deux
    exécutions aux limites différentes se déclaraient comparables.
    """
    assert _is_secret_name(nom) is False


def test_le_mot_de_passe_d_une_url_est_remplace():
    """
    Forme de `database_url`, le paramètre qui a motivé cette règle : son nom
    n'éveille aucun soupçon, et le masquage par nom le laissait passer entier.
    """
    masque = mask_url_credentials(
        "postgresql+asyncpg://govai:motdepasse@postgres:5432/govai2"
    )
    assert masque == "postgresql+asyncpg://govai:***@postgres:5432/govai2"
    assert "motdepasse" not in masque


def test_une_url_sans_nom_d_utilisateur_est_masquee_aussi():
    """Forme courante de Redis ; exiger un nom d'utilisateur la laissait fuir."""
    assert mask_url_credentials("redis://:motdepasse@cache:6379/0") == (
        "redis://:***@cache:6379/0"
    )


@pytest.mark.parametrize("valeur", [
    "bolt://neo4j:7687",
    "http://elasticsearch:9200",
    "http://ollama:11434",
    "./storage/documents",
])
def test_une_adresse_sans_secret_reste_lisible(valeur):
    """Hôte, port et chemin décrivent la configuration mesurée : on les garde."""
    assert mask_url_credentials(valeur) == valeur


@pytest.mark.parametrize("valeur", [12345, None, 0.1])
def test_une_valeur_non_textuelle_passe_inchangee(valeur):
    assert mask_url_credentials(valeur) == valeur


# ── Garde sur l'état réel du dépôt ────────────────────────────────────────────

def test_aucun_journal_versionne_ne_porte_de_chemin_absolu():
    """
    Garde sur les fichiers eux-mêmes, et non sur la fonction : c'est l'état du
    dépôt qui importe. Échoue si un classement est consigné depuis une machine
    dont les chemins absolus se retrouveraient publiés.
    """
    journaux = sorted((ROOT / "metadata" / "corpus" / "journaux").glob("classement_*.json"))
    if not journaux:
        pytest.skip("aucun journal dans ce dépôt de travail")

    fautifs: list[str] = []
    for journal in journaux:
        data = json.loads(journal.read_text(encoding="utf-8"))
        chemins = [data.get("manifest", "")]
        for operation in data.get("operations", []):
            chemins.extend([operation.get("source", ""), operation.get("destination", "")])
        for chemin in chemins:
            if chemin and Path(chemin).is_absolute():
                fautifs.append(f"{journal.name} : {chemin}")

    assert not fautifs, "chemins absolus consignés : " + "; ".join(fautifs[:3])
