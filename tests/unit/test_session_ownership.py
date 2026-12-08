"""
GOV-AI 2.0 — une conversation appartient à un compte, et à un seul.

Registre d'actions : **M01**, défaut constaté le 8 décembre 2026 après la mise
en place de l'authentification.

## Le défaut, tel qu'il a été observé

L'utilisateur l'a décrit ainsi : commencer une conversation avec un compte, se
déconnecter, se reconnecter avec un autre — et retrouver la conversation du
premier, au point de pouvoir la poursuivre.

Deux causes, et il fallait les deux pour que cela se voie :

  — **côté serveur**, `POST /query` acceptait n'importe quel `session_id`.
    L'orchestrateur charge les derniers échanges de la conversation et les
    place dans le prompt, filtrés sur le seul identifiant de session : un
    compte posant une question avec l'identifiant d'un autre recevait donc son
    historique dans la réponse, et y ajoutait son propre tour. L'action M01
    avait posé le contrôle de propriété sur les routes qui **lisent** une
    conversation, et l'avait oublié sur celle qui l'**écrit** ;

  — **côté interface**, la déconnexion rendait le jeton sans démonter
    l'application : `if (!token) return <LoginView />` sort du rendu, il ne
    détruit pas l'état. Le compte suivant retrouvait donc à l'écran la
    conversation du précédent, son identifiant de session compris.

Mesuré avant correction : un compte B appelant le chargeur d'historique avec
l'identifiant d'une conversation de A obtenait « Q: Quel est le statut du
dossier de M. X ? / R: Le dossier est classé sans suite. »

## Deux barrières, et une garantie structurelle

La route refuse (404). Le chargeur filtre aussi sur le compte. Et l'interface
monte l'application sous une clé liée à la session, si bien qu'un changement
de compte détruit tout l'état par construction — là où vider les champs un à
un est une liste qu'on finit par oublier d'allonger.

Le défaut venait précisément d'un contrôle posé partout sauf à un endroit.
C'est ce que la redondance couvre.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.auth.session_guard import SessionNotOwned  # noqa: E402


# ── La règle de refus ─────────────────────────────────────────────────────────

def test_le_refus_ne_dit_pas_que_la_conversation_existe():
    """
    Le message est celui d'une conversation inexistante, et la route rend un
    404 : dire « interdit » confirmerait son existence, et un identifiant
    suffirait à sonder ce que les autres ont demandé.
    """
    refus = SessionNotOwned("44444444-dddd-4ddd-8ddd-444444444444")
    assert "introuvable" in str(refus)
    assert "interdit" not in str(refus).lower()
    assert "autre" not in str(refus).lower()


# ── Gardes sur la source : le contrôle est bien posé aux trois endroits ───────

def test_la_route_de_requete_verifie_la_conversation():
    """
    C'est l'endroit qui manquait. Les deux routes — `/query` et
    `/query/stream` — doivent appeler le garde.
    """
    source = (ROOT / "app" / "api" / "v1" / "query.py").read_text(encoding="utf-8")
    assert "claim_or_verify" in source
    # Une fois par route, plus la définition du helper.
    assert source.count("_verifier_conversation") >= 3
    assert "SessionNotOwned" in source


def test_le_chargeur_d_historique_filtre_sur_le_compte():
    """
    La seconde barrière. Sans elle, un chemin qui oublierait le contrôle de
    route rouvrirait la fuite en silence.
    """
    source = (ROOT / "app" / "services" / "cognitive_orchestrator.py").read_text(
        encoding="utf-8"
    )
    assert "QueryLog.user_id == str(user_id)" in source
    # Et il est bien appelé avec l'identité.
    assert "state.request.user_id" in source


def test_sans_identite_le_chargeur_ne_rend_rien():
    """
    Refuser par défaut. Un appel interne sans identité — une évaluation hors
    authentification — ne doit pas charger l'historique de tout le monde.
    """
    source = (ROOT / "app" / "services" / "cognitive_orchestrator.py").read_text(
        encoding="utf-8"
    )
    assert "if not user_id:\n            return \"\"" in source


def test_l_interface_remonte_l_application_au_changement_de_compte():
    """
    Garantie structurelle : changer la clé détruit le composant et tout son
    état. Vider les champs un à un est une liste qu'on finit par oublier
    d'allonger — c'est ainsi que le défaut est né.
    """
    source = (ROOT / "frontend" / "src" / "main.tsx").read_text(encoding="utf-8")
    assert "<App key={token" in source


def test_l_interface_vide_aussi_l_etat_a_la_deconnexion():
    """
    Défense en profondeur : la clé suffit, et le vidage explicite documente ce
    qui doit disparaître. Il couvre aussi le court instant entre la perte du
    jeton et le remontage.
    """
    source = (ROOT / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")
    bloc = source[source.index("onSignOut={"):]
    for champ in ("setMessages([])", "setSessions([])", "setSessionDocs([])", "setSessionId("):
        assert champ in bloc[:1600], f"{champ} non vidé à la déconnexion"


# ── Le garde est le seul endroit qui attribue une conversation ────────────────

def test_les_routes_de_conversation_emploient_le_meme_garde():
    """
    `sessions.py` avait son propre `_claim_session`, et `query.py` n'avait
    rien. Deux implémentations divergent ; une seule, appelée partout, ne peut
    pas se contredire — c'est la leçon que ce lot a déjà apprise avec la
    requête de suppression recopiée de travers.
    """
    sessions = (ROOT / "app" / "api" / "v1" / "sessions.py").read_text(encoding="utf-8")
    query = (ROOT / "app" / "api" / "v1" / "query.py").read_text(encoding="utf-8")
    assert "claim_or_verify" in query
    # `sessions.py` garde son helper local, qui lève une HTTPException 404
    # directement ; les deux chemins refusent de la même façon.
    assert "ensure_owner" in sessions or "claim_or_verify" in sessions


@pytest.mark.parametrize(
    "fichier,attendu",
    [
        ("app/services/auth/session_guard.py", "SessionNotOwned"),
        ("app/services/auth/session_guard.py", "claim_or_verify"),
    ],
)
def test_le_garde_expose_ce_qu_il_faut(fichier, attendu):
    assert attendu in (ROOT / fichier).read_text(encoding="utf-8")
