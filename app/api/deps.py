"""
GOV-AI 2.0 — dépendances d'authentification et d'autorisation.

Registre d'actions : **M01** (authentifier et autoriser les accès).

## Comment une route est protégée

    @router.get("/health", dependencies=[Depends(require_administrateur)])

ou, lorsque la route a besoin de savoir *qui* appelle :

    async def list_sessions(account: Account = Depends(current_usager)):

Le rôle exigé est écrit sur la route, non déduit de son chemin. Un préfixe
d'URL n'est pas un droit : `/ingest/jobs` ressemble à une consultation et
expose l'état des ingestions, `/sessions/{id}` ressemble à une consultation et
donne la conversation d'autrui. Chaque route déclare donc ce qu'elle exige.

## Le rôle est relu en base, pas cru sur parole

Le jeton porte le rôle au moment de son émission ; l'autorisation le relit
depuis la table des comptes. Un rôle retiré prend ainsi effet tout de suite,
sans attendre l'expiration — jusqu'à vingt-quatre heures avec le réglage par
défaut. Un compte désactivé est refusé de la même manière, jeton valide ou non.

## Trois refus distincts

  — **401 sans jeton** : l'appelant n'est pas authentifié. L'interface
    présente l'écran de connexion.
  — **401 avec jeton expiré**, et l'en-tête le dit : l'interface reconnecte
    sans alarmer l'usager.
  — **403** : l'appelant est authentifié et n'a pas le rang. Ce n'est pas un
    problème de connexion, et proposer de se reconnecter ferait tourner
    l'usager en rond.

Un 404 est préféré au 403 pour les ressources d'autrui : voir
`ensure_owner`.
"""
from __future__ import annotations

from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.logging import get_logger
from app.core.security import (
    ExpiredTokenError,
    InvalidTokenError,
    decode_access_token,
)
from app.models.domain import Role
from app.services.auth.user_service import Account, get_by_id

logger = get_logger(__name__)

#: `auto_error=False` : c'est ce module qui compose les refus, afin de
#: distinguer l'absence de jeton d'un jeton expiré. Le refus automatique de
#: FastAPI répond 403 sans jeton, ce qui envoie l'interface sur la mauvaise
#: piste — elle croirait à un manque de droits là où il manque une connexion.
_bearer = HTTPBearer(auto_error=False, scheme_name="Jeton d'accès GOV-AI")


def _unauthenticated(detail: str, expired: bool = False) -> HTTPException:
    headers = {"WWW-Authenticate": "Bearer"}
    if expired:
        # Signalé explicitement pour que l'interface puisse rouvrir une session
        # sans présenter l'expiration comme une erreur.
        headers["WWW-Authenticate"] = 'Bearer error="invalid_token"'
        headers["X-Token-Expired"] = "1"
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail=detail, headers=headers
    )


async def get_current_account(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> Account:
    """
    Compte authentifié, ou refus.

    Le compte est déposé sur `request.state` afin que la journalisation d'audit
    puisse le rattacher sans redécoder le jeton.
    """
    if credentials is None or not credentials.credentials:
        raise _unauthenticated("Authentification requise.")

    try:
        claims = decode_access_token(credentials.credentials)
    except ExpiredTokenError:
        raise _unauthenticated("Session expirée.", expired=True) from None
    except InvalidTokenError as exc:
        # Un jeton mal signé n'est pas une expiration : c'est une anomalie, et
        # elle est journalisée comme telle.
        logger.warning("jeton_invalide", motif=str(exc))
        raise _unauthenticated("Jeton d'accès invalide.") from None

    account = await get_by_id(claims.subject)
    if account is None:
        # Jeton bien signé pour un compte qui n'existe plus.
        logger.warning("jeton_de_compte_inconnu", sujet=claims.subject)
        raise _unauthenticated("Compte introuvable.")
    if not account.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Compte désactivé."
        )

    # Le rôle retenu est celui de la base, jamais celui du jeton. L'écart est
    # journalisé parce qu'il est normal mais notable : il signifie qu'un rôle a
    # changé depuis l'émission, et que c'est la base qui tranche.
    if claims.role and claims.role != account.role.value:
        logger.info(
            "role_modifie_depuis_emission_du_jeton",
            user_id=account.id,
            dans_le_jeton=claims.role,
            en_base=account.role.value,
        )

    request.state.account = account
    return account


def require_role(minimum: Role):
    """
    Dépendance exigeant au moins le rang `minimum`.

    Un rang et non une liste : une liste de rôles autorisés doit être complétée
    à chaque rôle ajouté, et celle qu'on oublie ouvre la route. Avec un rang,
    l'oubli ferme — l'erreur par défaut refuse.
    """

    async def _guard(account: Account = Depends(get_current_account)) -> Account:
        if not account.role.covers(minimum):
            logger.info(
                "acces_refuse",
                user_id=account.id,
                role=account.role.value,
                exige=minimum.value,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Accès réservé au rôle « {minimum.value} » ou supérieur. "
                    f"Votre compte est « {account.role.value} »."
                ),
            )
        return account

    return _guard


#: Dépendances nommées, pour que les routes se lisent sans interprétation.
current_usager = require_role(Role.USAGER)
current_gestionnaire = require_role(Role.GESTIONNAIRE)
current_administrateur = require_role(Role.ADMINISTRATEUR)

#: Variantes sans valeur de retour, pour `dependencies=[...]` quand la route
#: n'a pas besoin de connaître l'appelant.
require_usager = Depends(current_usager)
require_gestionnaire = Depends(current_gestionnaire)
require_administrateur = Depends(current_administrateur)


async def optional_account(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> Optional[Account]:
    """
    Compte si un jeton valide accompagne la requête, sinon `None`.

    Réservé aux routes qui doivent rester ouvertes — les sondes de vivacité
    qu'un orchestrateur interroge sans identité. À n'employer nulle part
    ailleurs : une route qui lit des données et accepte `None` est une route
    ouverte, et le jour où elle renverra quelque chose de sensible, personne ne
    se souviendra que son contrôle d'accès était facultatif.
    """
    if credentials is None or not credentials.credentials:
        return None
    try:
        claims = decode_access_token(credentials.credentials)
    except (ExpiredTokenError, InvalidTokenError):
        return None
    account = await get_by_id(claims.subject)
    if account is not None and account.is_active:
        request.state.account = account
        return account
    return None


def ensure_owner(account: Account, owner_id: Optional[str], what: str) -> None:
    """
    Refuse l'accès à la ressource d'un autre compte.

    **404 et non 403**, volontairement : répondre « interdit » confirmerait que
    la conversation existe, et un identifiant de conversation suffirait à
    sonder ce que les autres ont demandé. Le message est le même que pour une
    ressource inexistante, et c'est le but.

    Un administrateur n'est pas excepté. Il peut tout administrer, pas tout
    lire : rien dans l'exploitation du système n'exige d'ouvrir la conversation
    d'un usager, et le prévoir « au cas où » ferait du rôle d'exploitation un
    droit de lecture générale. Une consultation justifiée passe par la base,
    sous le regard de l'audit, non par une route d'interface.

    Une ressource sans propriétaire — antérieure à l'authentification — est
    traitée comme celle d'autrui : elle n'appartient à personne de vérifiable,
    et l'ouvrir à tous serait rouvrir le défaut que M01 corrige.
    """
    if owner_id is not None and str(owner_id) == str(account.id):
        return
    logger.info(
        "acces_a_la_ressource_d_autrui_refuse",
        user_id=account.id,
        ressource=what,
        proprietaire=owner_id,
    )
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"{what} introuvable."
    )
