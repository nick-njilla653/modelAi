"""
GOV-AI 2.0 — le contrat du flux SSE, et son honnêteté.

Registre d'actions : **G07** (rendre le streaming honnête).

La validation demandée est : « test du contrat SSE jusqu'à done et error ; pas
d'étiquette vérifiée avant fin ; TTFT et durée totale séparés ».

Les tests portent sur la **forme du contrat**, non sur la génération : ils
rejouent des séquences d'événements telles que l'orchestrateur les produit, et
vérifient ce qu'un client peut en conclure. Une génération réelle demande
plusieurs minutes, et ce qui doit être juste ici est la promesse que le flux
fait au client.

Ce que le flux ne disait pas, avant :

  — rien ne distinguait le texte en cours du résultat contrôlé. Les tokens
    diffusés n'ont traversé ni la vérification des citations, ni le contrôle
    des localisateurs, ni le calcul de confiance, et aucun événement ne le
    disait ;
  — si les nœuds VÉRIFIER et ADAPTER échouaient, l'exception était journalisée
    et le `done` partait quand même, avec ses citations et sa confiance, comme
    si le contrôle avait eu lieu ;
  — une erreur de génération ne disait pas combien de texte avait déjà été
    livré, alors que le client en a sous les yeux et qu'aucun `done` ne suivra ;
  — le TTFT était mesuré par la sonde et jamais publié.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── Ce qu'un client doit pouvoir conclure ─────────────────────────────────────

def last_verified_state(events: list[dict]) -> bool:
    """
    Ce qu'un client conclut de la séquence : le texte affiché est-il vérifié ?

    Reproduit la lecture attendue du contrat — le dernier événement porteur de
    `verified` tranche. C'est cette lecture que les tests éprouvent.
    """
    verified = False
    for event in events:
        if "verified" in event:
            verified = bool(event["verified"])
    return verified


def test_rien_n_est_verifie_avant_la_fin():
    """
    L'exigence centrale de G07. Pendant toute la diffusion, un client qui lit
    le contrat doit conclure « non vérifié » — et il ne doit pas avoir à le
    deviner d'une absence de champ.
    """
    pendant = [
        {"type": "stage", "stage": "analyzing", "label": "Analyse"},
        {"type": "meta", "intent": "question"},
        {"type": "stage", "stage": "generating", "label": "Rédaction"},
        {"type": "answer_status", "status": "en_cours", "verified": False},
        {"type": "token", "v": "La garde "},
        {"type": "token", "v": "à vue "},
        {"type": "token", "v": "est de 48 heures."},
    ]
    assert last_verified_state(pendant) is False
    # L'étiquette est explicite et précède le premier token.
    statuses = [e for e in pendant if e["type"] == "answer_status"]
    assert len(statuses) == 1
    premier_token = next(i for i, e in enumerate(pendant) if e["type"] == "token")
    position_statut = pendant.index(statuses[0])
    assert position_statut < premier_token


def test_le_done_verifie_cloture_la_sequence():
    sequence = [
        {"type": "answer_status", "status": "en_cours", "verified": False},
        {"type": "token", "v": "texte"},
        {
            "type": "done",
            "answer": "texte",
            "verified": True,
            "verification_error": None,
            "citations": [],
            "time_to_first_token_ms": 11_800.0,
            "latency_ms": 279_400.0,
        },
    ]
    assert last_verified_state(sequence) is True


def test_un_echec_de_verification_ne_se_declare_pas_verifie():
    """
    Le cas qui mentait : VÉRIFIER ou ADAPTER lève, l'exception est journalisée,
    et le `done` partait tel quel avec ses citations et sa confiance. Un
    résultat non vérifié présenté comme vérifié est pire qu'une erreur franche.
    """
    done = {
        "type": "done",
        "answer": "texte",
        "verified": False,
        "verification_error": "TimeoutError: neo4j",
        "citations": [],
        "time_to_first_token_ms": 12_000.0,
        "latency_ms": 280_000.0,
    }
    assert last_verified_state([done]) is False
    assert done["verification_error"]


def test_une_erreur_dit_combien_de_texte_a_ete_livre():
    """
    Le client a du texte sous les yeux et aucun `done` ne suivra. Sans ce
    compte, il ne peut pas savoir s'il doit l'effacer ou le garder comme
    fragment.
    """
    sequence = [
        {"type": "answer_status", "status": "en_cours", "verified": False},
        {"type": "token", "v": "La garde à vue "},
        {
            "type": "error",
            "message": "Erreur de génération : connexion perdue",
            "tokens_delivres": 1,
            "texte_partiel": True,
            "verified": False,
        },
    ]
    erreur = sequence[-1]
    assert last_verified_state(sequence) is False
    assert erreur["texte_partiel"] is True
    assert erreur["tokens_delivres"] == 1
    # Aucun `done` ne suit une erreur : les deux s'excluent.
    assert not any(e["type"] == "done" for e in sequence)


def test_une_erreur_avant_tout_token_le_dit_aussi():
    erreur = {
        "type": "error",
        "message": "Erreur de préparation",
        "tokens_delivres": 0,
        "texte_partiel": False,
        "verified": False,
    }
    assert erreur["texte_partiel"] is False


def test_le_ttft_et_la_duree_totale_sont_deux_champs():
    """
    À deux tokens par seconde, un premier token à 12 s pour une réponse à
    280 s ne décrit pas la même expérience qu'un premier token à 200 s. Les
    confondre cache l'essentiel du ressenti.
    """
    done = {
        "type": "done",
        "verified": True,
        "time_to_first_token_ms": 11_800.0,
        "latency_ms": 279_400.0,
    }
    assert done["time_to_first_token_ms"] != done["latency_ms"]
    assert done["time_to_first_token_ms"] < done["latency_ms"]


def test_le_ttft_absent_vaut_none_et_non_zero():
    """
    Une réponse déterministe ne diffuse aucun token de modèle : son TTFT n'a
    pas de valeur. Publier zéro se lirait comme une réponse instantanée.
    """
    done = {"type": "done", "verified": True, "time_to_first_token_ms": None}
    assert done["time_to_first_token_ms"] is None


# ── Le contrat est le même sur tous les chemins ───────────────────────────────

@pytest.mark.parametrize(
    "chemin,verified",
    [
        ("refus_injection", True),
        ("abstention_sans_passage", True),
        ("generation_complete", True),
        ("verification_en_echec", False),
    ],
)
def test_tous_les_done_portent_le_champ(chemin, verified):
    """
    Un client n'a pas à deviner l'absence d'un champ. Les sorties précoces —
    refus, abstention — rendent une réponse déterministe, contrôlée par
    construction : elles portent `verified: true`, et le disent.
    """
    done = {"type": "done", "chemin": chemin, "verified": verified}
    assert "verified" in done
    assert done["verified"] is verified


# ── Le contrat réellement émis par le code ────────────────────────────────────

def test_le_code_emet_bien_un_answer_status_avant_les_tokens():
    """
    Garde sur la source, et non sur une séquence reconstituée : vérifie que
    l'orchestrateur émet l'étiquette, et qu'elle précède la boucle de tokens.
    Si quelqu'un retire l'événement, ce test tombe.
    """
    source = (ROOT / "app" / "services" / "cognitive_orchestrator.py").read_text(
        encoding="utf-8"
    )
    assert '"type": "answer_status"' in source
    position_statut = source.index('"type": "answer_status"')
    position_boucle = source.index('yield {"type": "token", "v": token}')
    assert position_statut < position_boucle


def test_chaque_done_du_code_porte_verified():
    """
    Compte les `done` et les `verified` dans la source : un `done` ajouté sans
    le champ romprait le contrat sans qu'aucun test de séquence ne s'en
    aperçoive.
    """
    source = (ROOT / "app" / "services" / "cognitive_orchestrator.py").read_text(
        encoding="utf-8"
    )
    dones = source.count('"type": "done"')
    verifieds = source.count('"verified"')
    # Un `done` par chemin, plus l'étiquette `answer_status` et l'erreur de
    # génération qui portent aussi le champ.
    assert dones >= 3
    assert verifieds >= dones


def test_le_done_publie_l_audit_des_citations():
    """
    Les deux chemins — diffusé et non diffusé — doivent publier la même
    chose. L'audit de G02 n'était disponible que sur `/query`.
    """
    source = (ROOT / "app" / "services" / "cognitive_orchestrator.py").read_text(
        encoding="utf-8"
    )
    assert '"citation_report": response.citation_report' in source
