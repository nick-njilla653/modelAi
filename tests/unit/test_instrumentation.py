"""
GOV-AI 2.0 — Tests de l'instrumentation (F02).

Vérifient les propriétés sur lesquelles repose la crédibilité des mesures :
une étape non mesurée est signalée, une durée n'est jamais répartie, et une
étape en échec conserve sa durée.
"""
from __future__ import annotations

import time

import pytest

from app.core.instrumentation import (
    EXPECTED_STAGES,
    RunProbe,
    current_probe,
    install_probe,
    mark,
    set_attributes,
    stage,
    uninstall_probe,
    use_probe,
)


def test_stage_mesure_une_duree_reelle():
    probe = RunProbe(label="test")
    with probe.stage("percevoir"):
        time.sleep(0.02)
    report = probe.finish()

    assert report["durations_by_stage_ms"]["percevoir"] >= 15
    assert report["total_ms"] >= report["durations_by_stage_ms"]["percevoir"]


def test_stages_imbriquees_portent_parent_et_profondeur():
    probe = RunProbe()
    with probe.stage("agir"):
        with probe.stage("retrieval.sparse"):
            pass
        with probe.stage("retrieval.dense.embedding"):
            pass
    report = probe.finish()

    by_name = {record["name"]: record for record in report["stages"]}
    assert by_name["retrieval.sparse"]["parent"] == "agir"
    assert by_name["retrieval.sparse"]["depth"] == 1
    assert by_name["agir"]["depth"] == 0
    # Seules les racines comptent dans le total attribué : additionner les
    # imbriquées compterait deux fois le même temps.
    assert set(report["top_level_ms"]) == {"agir"}


def test_duree_non_attribuee_est_exposee_et_non_repartie():
    """
    Le reste doit apparaître tel quel.

    C'est le défaut que l'audit relève dans la version Sprint 1 du service
    d'évaluation : les latences y étaient fixées à 60 % et 40 % du total sans
    mesure. Un temps passé hors de toute étape doit rester visible.
    """
    probe = RunProbe()
    with probe.stage("percevoir"):
        time.sleep(0.01)
    time.sleep(0.03)  # hors de toute étape
    report = probe.finish()

    assert report["non_attribue_ms"] >= 20
    attributed = sum(report["top_level_ms"].values())
    assert pytest.approx(report["total_ms"], abs=5) == attributed + report["non_attribue_ms"]


def test_etape_en_echec_conserve_sa_duree_et_propage():
    probe = RunProbe()
    with pytest.raises(RuntimeError):
        with probe.stage("retrieval.rerank"):
            time.sleep(0.02)
            raise RuntimeError("cross-encoder indisponible")
    report = probe.finish()

    record = next(r for r in report["stages"] if r["name"] == "retrieval.rerank")
    assert record["failed"] is True
    assert "cross-encoder indisponible" in record["error"]
    # Une requête qui échoue après vingt millisecondes les a bien consommées.
    assert record["duration_ms"] >= 15


def test_etapes_non_mesurees_sont_listees():
    probe = RunProbe()
    with probe.stage("percevoir"):
        pass
    report = probe.finish()

    missing = report["stages_not_measured"]
    assert "percevoir" not in missing
    assert "retrieval.rerank" in missing
    assert set(missing) <= set(EXPECTED_STAGES)


def test_ttft_est_releve_depuis_un_jalon():
    probe = RunProbe()
    time.sleep(0.02)
    probe.mark("first_token", tokens_avant=0)
    report = probe.finish()

    assert report["time_to_first_token_ms"] >= 15


def test_sans_sonde_les_helpers_sont_inoperants():
    """Hors contexte instrumenté, le code applicatif ne doit pas échouer."""
    assert current_probe() is None
    with stage("retrieval.sparse") as payload:
        payload["resultats"] = 3
    mark("first_token")
    set_attributes(reranker_applique=True)


def test_helpers_ecrivent_sur_la_sonde_installee():
    probe = RunProbe()
    with use_probe(probe):
        assert current_probe() is probe
        with stage("retrieval.sparse", top_k=20) as payload:
            payload["resultats"] = 7
        set_attributes(reranker_applique=False, reranker_repli="rrf")
    assert current_probe() is None

    report = probe.finish()
    record = next(r for r in report["stages"] if r["name"] == "retrieval.sparse")
    assert record["detail"] == {"top_k": 20, "resultats": 7}
    assert report["attributes"]["reranker_repli"] == "rrf"


def test_install_et_uninstall_restaurent_le_contexte():
    probe = RunProbe()
    token = install_probe(probe)
    assert current_probe() is probe
    uninstall_probe(token)
    assert current_probe() is None


def test_uninstall_avec_jeton_invalide_ne_leve_pas():
    """La sonde ne doit jamais faire échouer une réponse déjà produite."""
    probe = RunProbe()
    token = install_probe(probe)
    uninstall_probe(token)
    uninstall_probe(token)  # deuxième restauration : jeton déjà consommé
    assert current_probe() is None


def test_finish_est_idempotente():
    """
    Le second appel doit rendre le même rapport.

    Le chemin diffusé referme la sonde à son terme normal, et de nouveau depuis
    le `finally` qui couvre l'abandon du client. Sans idempotence, le total
    mesuré dépendrait du nombre d'appels.
    """
    probe = RunProbe()
    with probe.stage("percevoir"):
        time.sleep(0.01)

    assert probe.finished is False
    premier = probe.finish()
    assert probe.finished is True
    time.sleep(0.05)
    second = probe.finish()

    assert second is premier
    assert second["total_ms"] == premier["total_ms"]


def test_finish_arrete_le_fil_d_echantillonnage():
    """
    Un fil qui survit à la requête s'accumulerait à chaque connexion abandonnée.

    Les réponses demandent plusieurs minutes : fermer l'onglet en cours de route
    est le cas courant, non l'exception.
    """
    pytest.importorskip("psutil")
    import threading

    avant = threading.active_count()
    probe = RunProbe(sample_resources=True, sample_interval_ms=50)
    time.sleep(0.15)
    assert threading.active_count() > avant
    probe.finish()
    assert threading.active_count() == avant


def test_ressources_absentes_quand_desactivees():
    report = RunProbe(sample_resources=False).finish()
    assert report["resources"]["sampled"] is False


def test_ressources_relevees_quand_activees():
    pytest.importorskip("psutil")
    probe = RunProbe(sample_resources=True, sample_interval_ms=50)
    time.sleep(0.3)
    report = probe.finish()

    resources = report["resources"]
    assert resources["sampled"] is True
    assert resources["sample_count"] >= 2
    assert resources["process_rss_peak_bytes"] >= resources["process_rss_start_bytes"]
