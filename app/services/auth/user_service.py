"""
GOV-AI 2.0 — comptes : création, authentification, préférences.

Registre d'actions : **M01** (authentifier et autoriser les accès).

Ce module est le seul endroit où un compte est créé, lu ou modifié. Les routes
n'écrivent pas dans la table `users` : elles passent par ici, afin que la
normalisation du nom et la validation du rôle n'aient qu'une implémentation.
Le lot L2 a déjà montré ce que coûte une seconde implémentation recopiée à
côté de la première — une suppression qui ne supprimait rien pendant trois
mois.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import sqlalchemy as sa

from app.core.logging import get_logger
from app.core.security import hash_password, verify_password
from app.models.db_models import User
from app.models.domain import Role, UserProfile
from app.storage.postgres_client import get_db_session

logger = get_logger(__name__)


class UsernameTakenError(ValueError):
    """Un compte porte déjà ce nom, à la casse près."""


@dataclass(frozen=True)
class Account:
    """
    Compte tel que les routes l'emploient.

    Un objet figé, détaché de la session SQLAlchemy : une entité ORM transmise
    hors de sa session lèverait à la première lecture d'attribut, souvent loin
    de l'endroit où la session s'est fermée.
    """

    id: str
    username: str
    display_name: Optional[str]
    role: Role
    redaction_style: UserProfile
    is_active: bool
    email: Optional[str] = None

    @property
    def label(self) -> str:
        return self.display_name or self.username

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "username": self.username,
            "display_name": self.display_name,
            "email": self.email,
            "role": self.role.value,
            "redaction_style": self.redaction_style.value,
            "is_active": self.is_active,
        }


def normalize_username(username: str) -> str:
    """
    Forme sous laquelle un nom est enregistré et recherché.

    Minuscules et espaces retirés aux extrémités. Sans cette normalisation,
    « Nicol » et « nicol » seraient deux comptes distincts pour la base et un
    seul pour qui se connecte.
    """
    return (username or "").strip().lower()


def parse_role(value: object, default: Role = Role.USAGER) -> Role:
    """
    Rôle depuis sa valeur enregistrée, avec repli sur le moins puissant.

    Une valeur inconnue — colonne modifiée à la main, rôle supprimé d'une
    version à l'autre — doit retomber sur `USAGER` et non sur un privilège.
    L'erreur par défaut refuse ; un repli sur administrateur ouvrirait tout le
    système au premier caractère de travers.

    Un `Role` déjà construit est rendu tel quel. C'est nécessaire et non
    défensif : `str(Role.USAGER)` vaut « Role.USAGER » et non « usager » pour
    une énumération à mixin `str` depuis Python 3.11, si bien que repasser un
    rôle par cette fonction le dégraderait silencieusement en usager.
    """
    if isinstance(value, Role):
        return value
    try:
        return Role(str(value))
    except (ValueError, TypeError):
        logger.warning("role_inconnu_replie_sur_usager", valeur=repr(value))
        return default


def parse_style(value: object, default: UserProfile = UserProfile.CITIZEN) -> UserProfile:
    """
    Style de rédaction depuis sa valeur enregistrée, avec repli neutre.

    Même précaution que `parse_role` pour une valeur déjà typée.
    """
    if isinstance(value, UserProfile):
        return value
    try:
        return UserProfile(str(value))
    except (ValueError, TypeError):
        return default


def _to_account(row: User) -> Account:
    return Account(
        id=row.id,
        username=row.username,
        display_name=row.display_name,
        email=row.email,
        role=parse_role(row.role),
        redaction_style=parse_style(row.redaction_style),
        is_active=bool(row.is_active),
    )


# ── Lectures ──────────────────────────────────────────────────────────────────

async def get_by_id(user_id: str) -> Optional[Account]:
    async with get_db_session() as db:
        row = (
            await db.execute(sa.select(User).where(User.id == str(user_id)))
        ).scalar_one_or_none()
        return _to_account(row) if row else None


async def get_by_username(username: str) -> Optional[Account]:
    async with get_db_session() as db:
        row = (
            await db.execute(
                sa.select(User).where(User.username == normalize_username(username))
            )
        ).scalar_one_or_none()
        return _to_account(row) if row else None


async def count_accounts() -> int:
    async with get_db_session() as db:
        return int(
            (await db.execute(sa.select(sa.func.count()).select_from(User))).scalar() or 0
        )


async def list_accounts(limit: int = 100, offset: int = 0) -> list[Account]:
    async with get_db_session() as db:
        rows = (
            await db.execute(
                sa.select(User).order_by(User.created_at).limit(limit).offset(offset)
            )
        ).scalars().all()
        return [_to_account(row) for row in rows]


# ── Écritures ─────────────────────────────────────────────────────────────────

async def create_account(
    username: str,
    password: str,
    role: Role = Role.USAGER,
    display_name: Optional[str] = None,
    email: Optional[str] = None,
    redaction_style: UserProfile = UserProfile.CITIZEN,
) -> Account:
    """
    Crée un compte. Le mot de passe est validé puis haché, jamais conservé.

    Le nom saisi est gardé tel quel dans `display_name` et normalisé dans
    `username` : l'usager se reconnaît dans l'affichage, la base n'a qu'une
    seule forme à comparer.
    """
    normalized = normalize_username(username)
    if not normalized:
        raise ValueError("Nom d'utilisateur vide.")

    # Le hachage précède l'insertion : si le mot de passe est refusé, aucune
    # ligne n'est écrite, et il n'y a pas de compte sans secret à nettoyer.
    password_hash = hash_password(password)

    async with get_db_session() as db:
        existing = (
            await db.execute(sa.select(User.id).where(User.username == normalized))
        ).scalar_one_or_none()
        if existing is not None:
            raise UsernameTakenError(f"Le nom « {username} » est déjà pris.")

        row = User(
            username=normalized,
            display_name=(display_name or username).strip() or normalized,
            email=(email or None),
            password_hash=password_hash,
            role=role.value,
            redaction_style=redaction_style.value,
            is_active=True,
        )
        db.add(row)
        await db.flush()
        account = _to_account(row)

    logger.info("compte_cree", user_id=account.id, role=account.role.value)
    return account


async def authenticate(username: str, password: str) -> Optional[Account]:
    """
    Vérifie un couple nom / mot de passe.

    Rend `None` dans tous les cas de refus — compte inconnu, mot de passe
    faux, compte désactivé — et sans dire lequel. Distinguer « ce compte
    n'existe pas » de « mauvais mot de passe » permettrait d'énumérer les
    comptes existants.

    La vérification est faite même lorsque le compte est introuvable, contre
    une empreinte factice, afin que le temps de réponse ne révèle pas
    l'existence du compte.
    """
    normalized = normalize_username(username)
    async with get_db_session() as db:
        row = (
            await db.execute(sa.select(User).where(User.username == normalized))
        ).scalar_one_or_none()

        if row is None:
            # `_dummy_hash()` et non `_DUMMY_HASH` : la variable vaut None
            # avant le premier appel, et vérifier contre None rendrait faux
            # immédiatement — ce qui est exactement l'écart de durée que cette
            # vérification factice doit supprimer.
            verify_password(password, _dummy_hash())
            logger.info("authentification_refusee", motif="compte_inconnu")
            return None

        if not verify_password(password, row.password_hash):
            logger.info("authentification_refusee", motif="mot_de_passe", user_id=row.id)
            return None

        if not row.is_active:
            logger.info("authentification_refusee", motif="compte_desactive", user_id=row.id)
            return None

        row.last_login_at = datetime.now(timezone.utc)
        account = _to_account(row)

    logger.info("authentification_reussie", user_id=account.id, role=account.role.value)
    return account


async def set_redaction_style(user_id: str, style: UserProfile) -> Optional[Account]:
    """
    Enregistre la préférence de style d'un compte.

    Une préférence, non un droit : elle ne change rien à ce que le compte peut
    atteindre. Elle est conservée pour que l'interface rouvre sur le style
    choisi la fois précédente, sans que l'usager ait à le reposer.
    """
    async with get_db_session() as db:
        row = (
            await db.execute(sa.select(User).where(User.id == str(user_id)))
        ).scalar_one_or_none()
        if row is None:
            return None
        row.redaction_style = style.value
        account = _to_account(row)
    return account


async def set_role(user_id: str, role: Role) -> Optional[Account]:
    """Change le rôle d'un compte. Réservé à l'administration."""
    async with get_db_session() as db:
        row = (
            await db.execute(sa.select(User).where(User.id == str(user_id)))
        ).scalar_one_or_none()
        if row is None:
            return None
        row.role = role.value
        account = _to_account(row)
    logger.info("role_modifie", user_id=user_id, role=role.value)
    return account


async def set_active(user_id: str, is_active: bool) -> Optional[Account]:
    """
    Active ou désactive un compte.

    La désactivation est préférée à la suppression : les conversations et les
    journaux renvoient à l'identifiant du compte, et le supprimer rendrait
    anonymes des traces que l'audit doit pouvoir rattacher.
    """
    async with get_db_session() as db:
        row = (
            await db.execute(sa.select(User).where(User.id == str(user_id)))
        ).scalar_one_or_none()
        if row is None:
            return None
        row.is_active = bool(is_active)
        account = _to_account(row)
    logger.info("compte_actif_modifie", user_id=user_id, actif=is_active)
    return account


async def change_password(user_id: str, new_password: str) -> bool:
    """Remplace le mot de passe d'un compte."""
    password_hash = hash_password(new_password)
    async with get_db_session() as db:
        row = (
            await db.execute(sa.select(User).where(User.id == str(user_id)))
        ).scalar_one_or_none()
        if row is None:
            return False
        row.password_hash = password_hash
    logger.info("mot_de_passe_modifie", user_id=user_id)
    return True


#: Empreinte d'un mot de passe arbitraire, vérifiée lorsque le compte est
#: introuvable pour que la durée de la réponse ne distingue pas ce cas.
#: Calculée une fois au premier besoin.
_DUMMY_HASH: Optional[str] = None


def _dummy_hash() -> str:
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password("mot-de-passe-inexistant-0000")
    return _DUMMY_HASH
