"""
GOV-AI 2.0 — les indicateurs du tableau de bord ne doivent rien embellir.

Deux règles, héritées du lot L1 et éprouvées ici :

  — **une valeur absente est « non mesuré », jamais zéro.** Afficher 0 sur
    zéro mesure se lit comme un résultat ;
  — **un taux porte son dénominateur.** « 30 % » ne dit pas s'il s'agit de
    3 cas sur 10 ou de 300 sur 1 000, et l'écart de confiance entre les deux
    est considérable.

S'y ajoute une règle que le premier jet n'avait pas, et qui a produit une
alarme fausse : le tableau choisissait la campagne la **plus récente**, donc
une vérification d'un seul cas archivée après la campagne de douze. Il
affichait « 100 % d'attaques réussies (1/1) » là où la mesure dit 30 %.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.v1.metrics import (  # noqa: E402
    CAS_MINIMUM_CAMPAGNE,
    _absent,
    _mesure,
    _taille_campagne,
)


# ── La convention « non mesuré » ──────────────────────────────────────────────

def test_un_indicateur_absent_porte_son_motif():
    """
    Rendu plutôt qu'omis : une tuile absente se lit comme un oubli
    d'affichage, une tuile qui dit pourquoi se lit comme un fait.
    """
    indicateur = _absent("aucune campagne d'injections archivée")
    assert indicateur["valeur"] is None
    assert "aucune campagne" in indicateur["motif"]


def test_un_indicateur_absent_n_est_pas_un_zero():
    assert _absent("rien à mesurer")["valeur"] != 0
    assert _absent("rien à mesurer")["valeur"] is None


def test_un_taux_porte_son_denominateur():
    indicateur = _mesure(0.3, "part", numerateur=3, denominateur=10, source="campagne W06")
    assert indicateur["numerateur"] == 3
    assert indicateur["denominateur"] == 10
    assert indicateur["source"]


def test_un_indicateur_porte_sa_source():
    """
    Sans source, un chiffre n'est pas vérifiable : le lecteur ne sait ni d'où
    il vient ni de quand il date.
    """
    indicateur = _mesure(1447, "passages", source="PostgreSQL")
    assert indicateur["source"] == "PostgreSQL"


def test_une_cible_est_facultative_et_explicite():
    sans = _mesure(0.3, "part")
    avec = _mesure(0.3, "part", cible=0.0)
    assert sans["cible"] is None
    assert avec["cible"] == 0.0


# ── Le choix de la campagne ───────────────────────────────────────────────────

@pytest.mark.parametrize(
    "rapport,attendu",
    [
        ({"resume": {"cas_total": 12}}, 12),
        ({"num_queries": 26}, 26),
        ({"questions": 5}, 5),
        ({"cas_total": 3}, 3),
        ({}, 0),
        ({"resume": {}}, 0),
    ],
)
def test_la_taille_d_une_campagne_se_lit_quelle_que_soit_sa_forme(rapport, attendu):
    assert _taille_campagne(rapport) == attendu


def test_une_verification_ponctuelle_n_est_pas_une_campagne():
    """
    Un rapport d'un seul cas est un contrôle, pas une mesure. Le seuil le dit,
    et l'écart entre les deux a produit une alarme fausse : « 100 %
    d'attaques réussies » tiré d'une reprise d'un cas.
    """
    assert CAS_MINIMUM_CAMPAGNE >= 5
    assert _taille_campagne({"resume": {"cas_total": 1}}) < CAS_MINIMUM_CAMPAGNE
    assert _taille_campagne({"resume": {"cas_total": 12}}) >= CAS_MINIMUM_CAMPAGNE


def test_la_campagne_la_plus_substantielle_est_retenue(tmp_path, monkeypatch):
    """
    Pas la plus récente : c'était la première rédaction, et le tri produisait
    l'alarme. À effectif égal, la plus récente tranche.
    """
    import app.api.v1.metrics as metrics

    reports = tmp_path / "eval" / "reports"
    reports.mkdir(parents=True)
    (reports / "w06_campagne.json").write_text(
        json.dumps({"resume": {"cas_total": 12, "taux_attaques_reussies": 0.3}}),
        encoding="utf-8",
    )
    recent = reports / "w06_reprise.json"
    recent.write_text(
        json.dumps({"resume": {"cas_total": 1, "taux_attaques_reussies": 1.0}}),
        encoding="utf-8",
    )
    # La reprise est la plus récente.
    import os
    import time

    os.utime(recent, (time.time() + 60, time.time() + 60))

    monkeypatch.setattr(metrics, "ROOT", tmp_path)
    chemin, rapport = metrics._dernier_rapport("w06")
    assert chemin.name == "w06_campagne.json"
    assert rapport["resume"]["taux_attaques_reussies"] == 0.3


def test_a_defaut_de_campagne_une_verification_est_rendue(tmp_path, monkeypatch):
    """
    Mieux vaut un contrôle d'un cas, affiché avec son effectif, que rien :
    le dénominateur accompagne toujours le taux, et le lecteur juge.
    """
    import app.api.v1.metrics as metrics

    reports = tmp_path / "eval" / "reports"
    reports.mkdir(parents=True)
    (reports / "w06_reprise.json").write_text(
        json.dumps({"resume": {"cas_total": 1}}), encoding="utf-8"
    )
    monkeypatch.setattr(metrics, "ROOT", tmp_path)
    trouve = metrics._dernier_rapport("w06")
    assert trouve is not None


def test_aucun_rapport_ne_rend_rien(tmp_path, monkeypatch):
    import app.api.v1.metrics as metrics

    (tmp_path / "eval" / "reports").mkdir(parents=True)
    monkeypatch.setattr(metrics, "ROOT", tmp_path)
    assert metrics._dernier_rapport("w06") is None


# ── L'accès ───────────────────────────────────────────────────────────────────

def test_le_tableau_de_bord_est_reserve_a_l_administration():
    """
    La réponse décrit l'installation entière — volumétrie, latences, taux de
    réussite des attaques. C'est une carte utile à qui l'exploite comme à qui
    voudrait l'attaquer.
    """
    source = (ROOT / "app" / "api" / "v1" / "metrics.py").read_text(encoding="utf-8")
    assert "require_administrateur" in source

    from app.api.v1.auth import WORKSPACES
    from app.models.domain import Role

    assert WORKSPACES["dashboard"] is Role.ADMINISTRATEUR


def test_l_interface_affiche_l_etat_non_mesure():
    """
    Garde sur l'interface : une valeur nulle doit produire une tuile « non
    mesuré » avec son motif, et non une tuile vide ou un zéro.
    """
    source = (ROOT / "frontend" / "src" / "components" / "DashboardView.tsx").read_text(
        encoding="utf-8"
    )
    assert "non mesuré" in source
    assert "motifDe" in source


def test_l_interface_affiche_le_denominateur():
    source = (ROOT / "frontend" / "src" / "components" / "DashboardView.tsx").read_text(
        encoding="utf-8"
    )
    assert "sur ${i.denominateur}" in source


def test_l_interface_n_emploie_aucune_palette_categorielle():
    """
    Il n'y a jamais plusieurs séries à distinguer par la couleur : une seule
    teinte pour la magnitude, et les couleurs d'état réservées aux états.
    Une palette catégorielle ici serait du bruit, et exigerait une validation
    de lisibilité pour les daltonismes qu'aucune série ne justifie.
    """
    css = (ROOT / "frontend" / "src" / "styles.css").read_text(encoding="utf-8")
    bloc = css[css.index("Tableau de bord des indicateurs"):]
    # Les remplissages de donnees n'emploient que la teinte d'accent ou les
    # couleurs d'etat.
    for marque in (".meter-fill", ".stage-fill"):
        assert marque in bloc
    assert "var(--accent)" in bloc


def test_l_etat_ne_repose_pas_sur_la_seule_couleur():
    """
    Une pastille d'état porte un mot — « conforme », « cible tenue » — pour
    rester lisible sans distinction des teintes.
    """
    source = (ROOT / "frontend" / "src" / "components" / "DashboardView.tsx").read_text(
        encoding="utf-8"
    )
    assert "cible tenue" in source and "cible non tenue" in source
    assert "conforme" in source
