"""
GOV-AI 2.0 — contrôle de configuration avant déploiement.

Registre d'actions : **O01** (préparer un déploiement institutionnel).

La validation demandée est un « contrôle configuration », et ce contrôle doit
lui-même être juste : un contrôle qui crie au loup sur sa propre correction
finit par être ignoré, et un contrôle qui laisse passer un secret ne sert à
rien. Les deux sens sont donc éprouvés sur des fichiers fabriqués.

S'y ajoutent deux gardes sur l'état réel du dépôt : le compose ne publie qu'un
port et ne porte aucun secret en clair. Si quelqu'un rouvre un port ou
réintroduit un mot de passe, un test tombe — plutôt qu'un déploiement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.admin.check_deployment import (  # noqa: E402
    FICHIER_MOTS_DE_PASSE_REFUSES,
    FLUX_WEB_SORTANTS,
    verifier_ports,
    verifier_secrets,
    verifier_versions,
)


# ── Ports ─────────────────────────────────────────────────────────────────────

def _compose(tmp_path: Path, contenu: str) -> Path:
    chemin = tmp_path / "docker-compose.yml"
    chemin.write_text(contenu, encoding="utf-8")
    return chemin


def test_un_seul_port_publie_est_tenu(tmp_path):
    point = verifier_ports(
        _compose(tmp_path, 'services:\n  api:\n    ports:\n      - "8000:8000"\n')
    )
    assert point.tenu is True


def test_plusieurs_ports_publies_ne_sont_pas_tenus(tmp_path):
    """
    L'état constaté avant correction : dix ports sur 0.0.0.0, dont
    Elasticsearch, Neo4j, Milvus et Ollama, sans authentification. Toute
    machine du réseau pouvait lire les index et le graphe.
    """
    point = verifier_ports(
        _compose(
            tmp_path,
            'services:\n'
            '  api:\n    ports:\n      - "8000:8000"\n'
            '  db:\n    ports:\n      - "5432:5432"\n'
            '  es:\n    ports:\n      - "9200:9200"\n',
        )
    )
    assert point.tenu is False
    assert "5432:5432" in " ".join(point.details)


def test_un_port_lie_a_la_boucle_locale_ne_compte_pas(tmp_path):
    """
    Il ne sort pas de la machine : c'est le compromis de la surcouche de
    développement, et le contrôle doit le reconnaître pour ce qu'il est.
    """
    point = verifier_ports(
        _compose(
            tmp_path,
            'services:\n'
            '  api:\n    ports:\n      - "8000:8000"\n'
            '  es:\n    ports:\n      - "127.0.0.1:9200:9200"\n',
        )
    )
    assert point.tenu is True
    assert "boucle locale" in point.constat


# ── Versions ──────────────────────────────────────────────────────────────────

def test_une_image_en_latest_n_est_pas_tenue(tmp_path):
    """
    Un tag flottant rend le déploiement irreproductible : la pile du mois
    prochain n'est pas celle qui a été éprouvée.
    """
    point = verifier_versions(
        _compose(tmp_path, "services:\n  o:\n    image: ollama/ollama:latest\n")
    )
    assert point.tenu is False
    assert "latest" in " ".join(point.details)


def test_une_image_sans_tag_n_est_pas_tenue(tmp_path):
    """Sans tag, Docker prend `latest` sans le dire."""
    point = verifier_versions(
        _compose(tmp_path, "services:\n  o:\n    image: postgres\n")
    )
    assert point.tenu is False


def test_des_images_a_version_fixee_sont_tenues(tmp_path):
    point = verifier_versions(
        _compose(
            tmp_path,
            "services:\n"
            "  o:\n    image: ollama/ollama:0.5.7\n"
            "  p:\n    image: postgres:15-alpine\n"
            "  e:\n    image: quay.io/coreos/etcd:v3.5.18\n",
        )
    )
    assert point.tenu is True
    assert "3 images" in point.constat


# ── Secrets ───────────────────────────────────────────────────────────────────

def test_le_controle_des_secrets_porte_sur_les_fichiers_suivis():
    """
    Sur les fichiers **suivis**, et non sur le disque : un `.env` local est
    normal et ignoré, tandis qu'un secret dans `docker-compose.yml` est publié
    dès le premier `git push`. C'est ce qui s'est produit.
    """
    point = verifier_secrets()
    assert point.nom == "secrets hors dépôt"
    # Sur ce dépôt, le point doit être tenu : c'est la correction de l'action.
    assert point.tenu is True, f"secrets en clair : {point.details}"


# ── Flux web ──────────────────────────────────────────────────────────────────

def test_l_inventaire_des_flux_nomme_la_recherche_et_les_modeles():
    """
    Un pare-feu institutionnel n'ouvre que ce qui est inventorié. Les deux
    sorties qu'on oublie sont les téléchargements du premier démarrage.
    """
    hotes = " ".join(FLUX_WEB_SORTANTS)
    assert "duckduckgo" in hotes
    assert "huggingface" in hotes
    assert "ollama" in hotes


def test_chaque_flux_porte_sa_raison():
    """Une destination sans motif est une destination que personne n'a décidée."""
    for hote, raison in FLUX_WEB_SORTANTS.items():
        assert raison.strip(), f"{hote} sans raison"
        assert len(raison) > 20, f"{hote} : raison trop courte pour être une raison"


# ── Mots de passe connus ──────────────────────────────────────────────────────

def test_la_liste_de_refus_vit_hors_du_depot():
    """
    Une liste de refus écrite dans le code serait une liste d'identifiants
    ajoutée au dépôt — c'est-à-dire le défaut même que cette action corrige.
    Elle est donc lue d'un fichier que l'exploitant tient hors du dépôt.

    Première rédaction : les valeurs étaient en dur dans le script. Le constat
    s'est imposé en le relisant.
    """
    assert FICHIER_MOTS_DE_PASSE_REFUSES.endswith(".txt")
    # Le chemin est sous /metadata, ignoré par git à l'exception de la
    # provenance du corpus.
    assert FICHIER_MOTS_DE_PASSE_REFUSES.startswith("metadata/")

    source = (ROOT / "scripts" / "admin" / "check_deployment.py").read_text(
        encoding="utf-8"
    )
    # Le script ne doit porter aucune valeur de mot de passe.
    assert "mots_de_passe_refuses()" in source


def test_aucun_secret_par_defaut_utilisable_dans_la_configuration():
    """
    `config.py` portait des mots de passe fonctionnels comme valeurs par
    défaut : même une fois le fichier compose assaini, l'application y
    retombait dès qu'une variable d'environnement manquait. Un secret avec un
    défaut qui marche est un secret du dépôt.
    """
    source = (ROOT / "app" / "core" / "config.py").read_text(encoding="utf-8")
    for ligne in source.splitlines():
        nue = ligne.strip()
        if not nue or nue.startswith("#"):
            continue
        if ": str = " not in nue:
            continue
        nom, _, valeur = nue.partition(": str = ")
        if any(
            mot in nom.lower() for mot in ("password", "secret", "access_key", "_key")
        ):
            assert valeur.strip() in ('""', "''"), (
                f"{nom.strip()} a une valeur par défaut : {valeur.strip()}"
            )


# ── Gardes sur l'état réel du dépôt ───────────────────────────────────────────

def test_le_compose_du_depot_ne_publie_qu_un_port():
    """
    Garde sur le fichier lui-même : si quelqu'un rouvre un port, ce test tombe
    plutôt qu'un déploiement.
    """
    point = verifier_ports(ROOT / "docker-compose.yml")
    assert point.tenu is True, point.details


def test_le_compose_du_depot_fixe_toutes_ses_versions():
    point = verifier_versions(ROOT / "docker-compose.yml")
    assert point.tenu is True, point.details


def test_le_compose_exige_ses_secrets_de_l_environnement():
    """
    `${VAR:?}` fait refuser le démarrage plutôt que tourner avec un secret par
    défaut, et l'erreur nomme la variable manquante.
    """
    texte = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for variable in ("POSTGRES_PASSWORD", "NEO4J_PASSWORD", "MINIO_ACCESS_KEY"):
        assert f"${{{variable}:?" in texte, f"{variable} sans exigence"


def test_milvus_recoit_les_identifiants_minio():
    """
    Piège rencontré : Milvus n'en recevait aucun et employait les valeurs par
    défaut de sa configuration — les mêmes que celles du compose. Sortir le secret du
    dépôt sans les lui transmettre coupe son accès au stockage des vecteurs.
    """
    texte = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "MINIO_ACCESS_KEY_ID" in texte
    assert "MINIO_SECRET_ACCESS_KEY" in texte


def test_l_exemple_de_configuration_ne_porte_aucune_valeur_utilisable():
    """
    `.env.example` est suivi, donc publié. Il portait les secrets réellement
    en service, recopiés depuis le fichier compose.
    """
    for ligne in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        nue = ligne.strip()
        if nue.startswith("#") or "=" not in nue:
            continue
        cle, _, valeur = nue.partition("=")
        if any(m in cle.upper() for m in ("PASSWORD", "SECRET", "ACCESS_KEY")):
            assert valeur.strip() == "", f"{cle} porte une valeur : {valeur!r}"


def test_la_surcouche_de_developpement_ne_lie_que_la_boucle_locale():
    """
    Elle existe pour inspecter un index sans rouvrir la pile au réseau. Un
    port sans adresse y annulerait tout l'intérêt du fichier de base.
    """
    chemin = ROOT / "docker-compose.dev.yml"
    assert chemin.is_file()
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        nue = ligne.strip()
        if nue.startswith('- "') and ":" in nue:
            assert nue.startswith('- "127.0.0.1:'), f"port non lié localement : {nue}"


def test_la_doc_de_deploiement_refuse_la_souverainete_deduite_du_llm_local():
    """
    L'inférence que la validation de O01 interdit explicitement. Elle est
    tentante — le modèle est local, donc les données ne sortent pas, donc tout
    est maîtrisé — et les trois maillons sont faux.
    """
    texte = (ROOT / "docs" / "deploiement_institutionnel.md").read_text(encoding="utf-8")
    assert "ne rend pas le\nsystème souverain" in texte or "ne rend pas le système souverain" in texte
    # Les quatre démentis nommés.
    assert "Alibaba Cloud" in texte
    assert "registry.ollama.ai" in texte
    assert "DuckDuckGo" in texte
    assert "30 %" in texte


def test_la_doc_de_deploiement_donne_une_restauration_verifiable():
    """
    Une sauvegarde non restaurée n'est pas une sauvegarde. La procédure doit
    donc finir par un contrôle, et non par un `pg_restore` réussi.
    """
    texte = (ROOT / "docs" / "deploiement_institutionnel.md").read_text(encoding="utf-8")
    assert "pg_dump" in texte
    assert "pg_restore" in texte
    assert "reconcile_stores.py" in texte
    assert "govai2-restauration" in texte


def test_la_doc_de_deploiement_consigne_ce_qui_reste_ouvert():
    """
    Un document de déploiement qui ne dit pas ce qui manque se lit comme une
    attestation de conformité.
    """
    texte = (ROOT / "docs" / "deploiement_institutionnel.md").read_text(encoding="utf-8")
    assert "Ce qui reste ouvert" in texte
    for sujet in ("root", "TLS", "sha256", "DNS"):
        assert sujet in texte, f"{sujet} non mentionné parmi les limites"
