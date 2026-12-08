"""
GOV-AI 2.0 — routes d'authentification et de comptes.

Registre d'actions : **M01** (authentifier et autoriser les accès).

    POST   /auth/login              obtenir un jeton
    GET    /auth/me                 qui suis-je, et que puis-je atteindre
    PUT    /auth/me/style           changer son style de rédaction
    PUT    /auth/me/password        changer son mot de passe
    GET    /auth/users              lister les comptes      (administrateur)
    POST   /auth/users              créer un compte         (administrateur)
    PUT    /auth/users/{id}/role    changer un rôle         (administrateur)
    PUT    /auth/users/{id}/active  activer / désactiver     (administrateur)

Il n'y a **pas d'inscription libre**. Le système répond sur un corpus
normatif à des agents d'une administration : les comptes sont ouverts par un
administrateur. Le premier compte est créé hors ligne, par
`scripts/admin/create_account.py`, afin qu'aucune route ne permette jamais de
se donner un rôle.

`GET /auth/me` rend aussi la liste des espaces que le compte peut atteindre.
L'interface s'en sert pour n'afficher que les pages autorisées : sans cela,
elle devrait recopier la table des rôles, et deux tables divergent toujours.
Le serveur refuse de son côté — l'affichage est un confort, pas la protection.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.api.deps import current_administrateur, get_current_account
from app.core.logging import get_logger
from app.core.security import WeakPasswordError, create_access_token
from app.models.domain import Role, UserProfile
from app.services.auth import user_service

router = APIRouter(tags=["auth"])
logger = get_logger(__name__)


# ── Espaces de l'interface, et le rang qu'ils exigent ─────────────────────────
# Source unique : le serveur décide, l'interface obéit. Les noms correspondent
# aux vues du frontend (`AppView`), pour que le rapprochement soit direct.
WORKSPACES: dict[str, Role] = {
    "chat": Role.USAGER,
    # Tableau de bord des indicateurs : il décrit l'installation entière.
    "dashboard": Role.ADMINISTRATEUR,
    "corpus": Role.GESTIONNAIRE,
    "health": Role.ADMINISTRATEUR,
    "evaluation": Role.ADMINISTRATEUR,
    "finetuning": Role.ADMINISTRATEUR,
}


def allowed_workspaces(role: Role) -> list[str]:
    """Espaces qu'un rôle peut atteindre, dans l'ordre de l'interface."""
    return [name for name, needed in WORKSPACES.items() if role.covers(needed)]


# ── Schémas ───────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)


class AccountView(BaseModel):
    id: str
    username: str
    display_name: Optional[str] = None
    email: Optional[str] = None
    role: Role
    #: Préférence d'écriture, pas un droit. Nommée « style » dans l'API pour
    #: que la confusion avec le rôle ne puisse plus se produire.
    redaction_style: UserProfile
    is_active: bool
    workspaces: list[str] = Field(default_factory=list)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    account: AccountView


class StyleRequest(BaseModel):
    redaction_style: UserProfile


class PasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=256)
    new_password: str = Field(..., min_length=1, max_length=256)


class CreateAccountRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)
    role: Role = Role.USAGER
    display_name: Optional[str] = Field(default=None, max_length=256)
    email: Optional[str] = Field(default=None, max_length=256)
    redaction_style: UserProfile = UserProfile.CITIZEN


class RoleRequest(BaseModel):
    role: Role


class ActiveRequest(BaseModel):
    is_active: bool


def _view(account: user_service.Account) -> AccountView:
    return AccountView(
        id=account.id,
        username=account.username,
        display_name=account.display_name,
        email=account.email,
        role=account.role,
        redaction_style=account.redaction_style,
        is_active=account.is_active,
        workspaces=allowed_workspaces(account.role),
    )


# ── Connexion ─────────────────────────────────────────────────────────────────

@router.post("/auth/login", response_model=LoginResponse, summary="Obtenir un jeton d'accès")
async def login(payload: LoginRequest) -> LoginResponse:
    """
    Authentifie un compte et rend un jeton.

    Le refus est le même quel que soit son motif — compte inconnu, mot de passe
    faux, compte désactivé — et ne dit pas lequel : distinguer ces cas
    permettrait d'énumérer les comptes existants.
    """
    from app.core.config import get_settings

    account = await user_service.authenticate(payload.username, payload.password)
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nom d'utilisateur ou mot de passe incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    settings = get_settings()
    token = create_access_token(subject=account.id, role=account.role.value)
    return LoginResponse(
        access_token=token,
        expires_in_minutes=settings.jwt_expire_minutes,
        account=_view(account),
    )


@router.get("/auth/me", response_model=AccountView, summary="Compte courant et ses accès")
async def whoami(
    account: user_service.Account = Depends(get_current_account),
) -> AccountView:
    return _view(account)


@router.put(
    "/auth/me/style",
    response_model=AccountView,
    summary="Changer son style de rédaction",
)
async def change_style(
    payload: StyleRequest,
    account: user_service.Account = Depends(get_current_account),
) -> AccountView:
    """
    Enregistre le style d'écriture préféré du compte.

    Ouvert à tout compte authentifié, sans condition de rôle : c'est une
    préférence de présentation des réponses, qui n'accorde aucun accès. Un
    usager peut se faire répondre « comme à un juriste » sans pour autant
    atteindre une page d'administration.
    """
    updated = await user_service.set_redaction_style(account.id, payload.redaction_style)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Compte introuvable.")
    return _view(updated)


@router.put("/auth/me/password", summary="Changer son mot de passe")
async def change_own_password(
    payload: PasswordRequest,
    account: user_service.Account = Depends(get_current_account),
) -> dict:
    """
    Le mot de passe courant est exigé, même si l'appelant est déjà authentifié.

    Un jeton volé ne doit pas permettre de verrouiller le compte de son
    titulaire en changeant son mot de passe.
    """
    confirmed = await user_service.authenticate(account.username, payload.current_password)
    if confirmed is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Mot de passe actuel incorrect."
        )
    try:
        changed = await user_service.change_password(account.id, payload.new_password)
    except WeakPasswordError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not changed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Compte introuvable.")
    return {"status": "mot_de_passe_modifie"}


# ── Administration des comptes ────────────────────────────────────────────────

@router.get(
    "/auth/users",
    response_model=list[AccountView],
    summary="Liste des comptes (administrateur)",
)
async def list_users(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _: user_service.Account = Depends(current_administrateur),
) -> list[AccountView]:
    return [_view(a) for a in await user_service.list_accounts(limit=limit, offset=offset)]


@router.post(
    "/auth/users",
    response_model=AccountView,
    status_code=status.HTTP_201_CREATED,
    summary="Créer un compte (administrateur)",
)
async def create_user(
    payload: CreateAccountRequest,
    admin: user_service.Account = Depends(current_administrateur),
) -> AccountView:
    try:
        account = await user_service.create_account(
            username=payload.username,
            password=payload.password,
            role=payload.role,
            display_name=payload.display_name,
            email=payload.email,
            redaction_style=payload.redaction_style,
        )
    except user_service.UsernameTakenError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except WeakPasswordError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    logger.info("compte_cree_par", par=admin.id, compte=account.id, role=account.role.value)
    return _view(account)


@router.put(
    "/auth/users/{user_id}/role",
    response_model=AccountView,
    summary="Changer le rôle d'un compte (administrateur)",
)
async def change_role(
    user_id: str,
    payload: RoleRequest,
    admin: user_service.Account = Depends(current_administrateur),
) -> AccountView:
    """
    Un administrateur ne peut pas retirer son propre rôle.

    Sinon le dernier administrateur pourrait se rétrograder par mégarde, et
    plus personne ne pourrait rendre le rôle à quiconque : l'installation
    deviendrait inadministrable sans intervention en base.
    """
    if str(user_id) == str(admin.id) and payload.role is not Role.ADMINISTRATEUR:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Un administrateur ne peut pas retirer son propre rôle : "
                "demandez-le à un autre administrateur."
            ),
        )
    updated = await user_service.set_role(user_id, payload.role)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Compte introuvable.")
    return _view(updated)


@router.put(
    "/auth/users/{user_id}/active",
    response_model=AccountView,
    summary="Activer ou désactiver un compte (administrateur)",
)
async def change_active(
    user_id: str,
    payload: ActiveRequest,
    admin: user_service.Account = Depends(current_administrateur),
) -> AccountView:
    """Un administrateur ne peut pas se désactiver lui-même, même raison."""
    if str(user_id) == str(admin.id) and not payload.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Un administrateur ne peut pas désactiver son propre compte.",
        )
    updated = await user_service.set_active(user_id, payload.is_active)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Compte introuvable.")
    return _view(updated)
