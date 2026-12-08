"""
GOV-AI 2.0 — une conversation appartient à un compte, et à un seul.

Registre d'actions : **M01** (authentifier et autoriser les accès), défaut
constaté le 8 décembre 2026 après la mise en place de l'authentification.

## Le défaut

L'action M01 avait posé le contrôle de propriété sur les routes de
conversation — lire, supprimer, joindre un document. Elle l'avait **oublié
sur la route de requête**, qui est pourtant celle qui écrit la conversation.

`POST /query` acceptait n'importe quel `session_id`. Or l'orchestrateur charge
les cinq derniers échanges de cette conversation et les place dans le prompt
(`_load_session_history`), filtrés sur le seul identifiant de session. Un
compte qui posait une question avec l'identifiant de conversation d'un autre
recevait donc **l'historique de cet autre dans sa réponse**, et son propre
tour s'ajoutait à la conversation d'autrui.

Mesuré : un compte B appelant le chargeur avec l'identifiant d'une
conversation de A obtenait « Q: Quel est le statut du dossier de M. X ? /
R: Le dossier de M. X est classé sans suite. »

Côté interface, le défaut était trivial à déclencher : la déconnexion vidait
le jeton sans vider l'état de conversation, si bien que le compte suivant
reprenait l'identifiant de session du précédent et continuait sa conversation.

## Deux barrières plutôt qu'une

Ce module porte la première : la route refuse une conversation qui n'est pas
celle de l'appelant. La seconde est dans `_load_session_history`, qui filtre
aussi sur le compte. Une seule aurait suffi en théorie ; le défaut vient
précisément d'un contrôle posé partout sauf à un endroit, et c'est ce que la
redondance couvre.
"""
from __future__ import annotations

from typing import Optional

import sqlalchemy as sa

from app.core.logging import get_logger
from app.models.db_models import Session as DBSession
from app.services.auth.user_service import Account
from app.storage.postgres_client import get_db_session

logger = get_logger(__name__)


class SessionNotOwned(Exception):
    """La conversation existe et appartient à un autre compte."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"Conversation {session_id} introuvable.")
        self.session_id = session_id


async def claim_or_verify(
    session_id: str,
    account: Account,
    language: Optional[str] = None,
) -> bool:
    """
    Vérifie que la conversation appartient au compte, ou la lui attribue.

    Rend `True` si la conversation vient d'être créée, `False` si elle
    existait déjà et appartient bien à l'appelant. Lève `SessionNotOwned`
    sinon.

    Trois cas, et ils ne se traitent pas de la même façon :

      — **elle existe et est à l'appelant** : rien à faire ;
      — **elle existe et est à un autre** : refus. Le message est celui d'une
        conversation inexistante, et l'appelant obtient un 404 : dire
        « interdit » confirmerait qu'elle existe, et un identifiant suffirait
        à sonder ce que les autres ont demandé ;
      — **elle n'existe pas** : elle est créée au nom de l'appelant.
        L'identifiant vient du client, ce qui est acceptable **pour créer** :
        toute conversation existante passe par le contrôle ci-dessus, si bien
        qu'un identifiant deviné ne donne accès à rien.

    Une conversation sans propriétaire — antérieure à l'authentification — est
    traitée comme celle d'autrui. Elle n'appartient à personne de vérifiable,
    et l'ouvrir au premier venu rouvrirait le défaut que M01 corrige.
    """
    async with get_db_session() as db:
        row = (
            await db.execute(sa.select(DBSession).where(DBSession.id == str(session_id)))
        ).scalar_one_or_none()

        if row is not None:
            if row.user_id is not None and str(row.user_id) == str(account.id):
                return False
            logger.info(
                "conversation_d_autrui_refusee",
                user_id=account.id,
                session_id=str(session_id),
                proprietaire=row.user_id,
            )
            raise SessionNotOwned(str(session_id))

        db.add(
            DBSession(
                id=str(session_id),
                user_id=account.id,
                language=language or "fr",
                profile_type=account.redaction_style.value,
            )
        )

    logger.info("conversation_creee", session_id=str(session_id), user_id=account.id)
    return True
