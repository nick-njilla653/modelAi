"""
GOV-AI 2.0 — mots de passe et jetons d'accès.

Registre d'actions : **M01** (authentifier et autoriser les accès).

## L'état corrigé

L'application n'avait aucune authentification. `jwt_secret_key`,
`jwt_algorithm` et `jwt_expire_minutes` étaient configurés depuis le début,
`python-jose` et `passlib[bcrypt]` figuraient dans les dépendances, et rien
n'en appelait jamais : le dispositif était prévu, jamais branché.

En l'absence d'identité, `user_id` était un paramètre de requête que le client
fournissait librement — et qui ne servait même pas de filtre, puisque
`sessions.user_id` n'était jamais écrit. `GET /sessions/{id}` et
`DELETE /sessions/{id}` n'avaient aucun contrôle de propriétaire : connaître un
identifiant suffisait pour lire ou supprimer la conversation d'autrui.

## Ce que ce module contient, et ce qu'il ne contient pas

Uniquement des fonctions pures : hacher, vérifier, signer, décoder. Aucun accès
à la base, aucune dépendance FastAPI. C'est volontaire — les règles de sécurité
doivent pouvoir être éprouvées sans monter une application ni une base, et un
test qui a besoin de huit services pour vérifier qu'un jeton expiré est refusé
ne sera pas écrit.

## Choix explicites

**Le sujet du jeton est l'identifiant interne du compte**, non son nom
d'utilisateur : un nom peut changer, et un jeton ne doit pas devenir celui d'un
autre compte parce qu'un nom a été réattribué.

**Le rôle est inscrit dans le jeton**, ce qui évite une lecture en base à
chaque requête, mais il est relu depuis la base pour les routes sensibles : un
rôle retiré doit prendre effet sans attendre l'expiration du jeton. Le jeton
dit ce que le compte pouvait faire à l'émission, la base ce qu'il peut faire
maintenant.

**Un jeton invalide et un jeton expiré sont deux refus distincts.** Le premier
est une anomalie — signature fausse, contenu altéré ; le second est la vie
normale d'une session. Les confondre empêche l'interface de reconnecter
l'usager silencieusement, et noie les vraies tentatives dans le bruit.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

#: Longueur minimale d'un mot de passe. Un seuil bas et explicite vaut mieux
#: qu'une politique complexe non appliquée : il est vérifié à la création d'un
#: compte, et le message dit la règle.
PASSWORD_MIN_LENGTH = 12

#: Type de jeton attendu. Inscrit dans la charge utile pour qu'un jeton
#: destiné à un autre usage ne puisse pas servir d'accès.
TOKEN_TYPE_ACCESS = "access"


class InvalidTokenError(Exception):
    """Jeton illisible, mal signé ou de type inattendu."""


class ExpiredTokenError(Exception):
    """Jeton bien formé dont la validité a expiré."""


class WeakPasswordError(ValueError):
    """Mot de passe refusé à la création d'un compte."""


# ── Mots de passe ─────────────────────────────────────────────────────────────

# bcrypt est employé directement, sans passlib. `passlib[bcrypt]` figure dans
# les dépendances du projet et ne fonctionne pas avec la version installée :
# passlib 1.7.4 (dernière publication en 2020) sonde le backend en hachant un
# mot de passe de plus de 72 octets, et bcrypt 5.0 lève désormais au lieu de
# tronquer — « password cannot be longer than 72 bytes ». La création du
# premier compte échouait sur cette seule incompatibilité.
#
# Épingler `bcrypt<4.1` aurait rétabli le comportement en figeant une
# bibliothèque de cryptographie sur une version ancienne, pour conserver une
# couche d'abstraction qui ne sert ici à rien : un seul algorithme est utilisé.
# L'API de bcrypt tient en deux fonctions, et la limite des 72 octets devient
# explicite au lieu d'être subie.

#: Limite propre à bcrypt, en octets une fois encodé en UTF-8. Au-delà, la
#: bibliothèque refuse ; les versions anciennes tronquaient en silence, ce qui
#: rendait équivalents deux mots de passe partageant leurs 72 premiers octets.
_BCRYPT_MAX_BYTES = 72

#: Coût du hachage. 12 est le défaut de bcrypt : environ 250 ms sur le
#: matériel de développement, assez pour décourager une attaque hors ligne
#: sans rendre la connexion pénible.
_BCRYPT_ROUNDS = 12


def validate_password(password: str) -> None:
    """Lève `WeakPasswordError` si le mot de passe ne peut pas être accepté."""
    if password is None or len(password) < PASSWORD_MIN_LENGTH:
        raise WeakPasswordError(
            f"Mot de passe trop court : {PASSWORD_MIN_LENGTH} caractères au minimum."
        )
    if len(password.encode("utf-8")) > _BCRYPT_MAX_BYTES:
        # Refuser plutôt que tronquer : une troncature silencieuse rendrait
        # équivalents deux mots de passe différents, et l'usager croirait
        # disposer d'un secret plus long qu'il ne l'est.
        raise WeakPasswordError(
            "Mot de passe trop long pour l'algorithme de hachage "
            f"({_BCRYPT_MAX_BYTES} octets au maximum)."
        )


def hash_password(password: str) -> str:
    """Empreinte de mot de passe, après validation de sa forme."""
    import bcrypt

    validate_password(password)
    digest = bcrypt.hashpw(
        password.encode("utf-8"), bcrypt.gensalt(rounds=_BCRYPT_ROUNDS)
    )
    return digest.decode("ascii")


def verify_password(password: str, password_hash: Optional[str]) -> bool:
    """
    Vérifie un mot de passe contre son empreinte.

    Une empreinte absente rend faux sans lever : un compte sans mot de passe —
    créé par migration, ou désactivé — ne doit pas pouvoir se connecter, et ne
    doit pas non plus faire échouer la route avec une erreur technique qui
    distinguerait ce compte des autres.

    Un mot de passe trop long rend faux également, et ne lève pas : bcrypt
    refuse au-delà de 72 octets, et laisser remonter cette erreur donnerait un
    500 à la connexion — de quoi distinguer, en sondant, un mot de passe long
    d'un mot de passe faux.
    """
    import bcrypt

    if not password_hash:
        return False
    encoded = (password or "").encode("utf-8")
    if len(encoded) > _BCRYPT_MAX_BYTES:
        return False
    try:
        return bool(bcrypt.checkpw(encoded, password_hash.encode("utf-8")))
    except (ValueError, TypeError):
        # Empreinte illisible — colonne modifiée à la main, format étranger :
        # refus, et non une erreur technique.
        logger.warning("empreinte_de_mot_de_passe_illisible")
        return False


# ── Jetons ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TokenClaims:
    """Contenu exploitable d'un jeton d'accès."""

    subject: str
    role: str
    issued_at: datetime
    expires_at: datetime
    token_type: str = TOKEN_TYPE_ACCESS

    @property
    def seconds_remaining(self) -> int:
        delta = self.expires_at - datetime.now(timezone.utc)
        return max(int(delta.total_seconds()), 0)


def create_access_token(
    subject: str,
    role: str,
    expires_minutes: Optional[int] = None,
) -> str:
    """
    Signe un jeton d'accès pour un compte.

    `subject` est l'identifiant interne du compte, jamais son nom
    d'utilisateur : un nom réattribué ne doit pas transférer un jeton.
    """
    from jose import jwt

    settings = get_settings()
    secret = _require_secret(settings)
    minutes = expires_minutes if expires_minutes is not None else settings.jwt_expire_minutes
    issued = datetime.now(timezone.utc)
    expires = issued + timedelta(minutes=minutes)

    payload: dict[str, Any] = {
        "sub": str(subject),
        "role": str(role),
        "typ": TOKEN_TYPE_ACCESS,
        "iat": int(issued.timestamp()),
        "exp": int(expires.timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> TokenClaims:
    """
    Décode et vérifie un jeton d'accès.

    Lève `ExpiredTokenError` pour un jeton périmé et `InvalidTokenError` pour
    tout le reste. Ces deux cas sont distingués parce qu'ils appellent des
    conduites différentes : l'interface renvoie vers l'écran de connexion dans
    le premier cas, et il y a lieu de s'inquiéter dans le seul second.
    """
    from jose import jwt
    from jose.exceptions import ExpiredSignatureError, JWTError

    settings = get_settings()
    secret = _require_secret(settings)
    try:
        payload = jwt.decode(token, secret, algorithms=[settings.jwt_algorithm])
    except ExpiredSignatureError as exc:
        raise ExpiredTokenError("Jeton expiré.") from exc
    except JWTError as exc:
        raise InvalidTokenError(f"Jeton illisible : {exc}") from exc

    if payload.get("typ") != TOKEN_TYPE_ACCESS:
        # Un jeton signé pour un autre usage ne doit pas ouvrir un accès, même
        # s'il porte la bonne signature.
        raise InvalidTokenError("Type de jeton inattendu.")
    subject = payload.get("sub")
    if not subject:
        raise InvalidTokenError("Jeton sans sujet.")

    return TokenClaims(
        subject=str(subject),
        role=str(payload.get("role") or ""),
        issued_at=datetime.fromtimestamp(int(payload["iat"]), tz=timezone.utc),
        expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc),
    )


def _require_secret(settings: Any) -> str:
    """
    Rend la clé de signature, ou refuse de signer.

    Signer avec une clé vide produirait des jetons que n'importe qui peut
    forger ; mieux vaut une erreur à la première connexion qu'une
    authentification qui paraît fonctionner sans rien garantir.
    """
    secret = getattr(settings, "jwt_secret_key", None)
    if not secret or len(str(secret)) < 16:
        raise RuntimeError(
            "JWT_SECRET_KEY absente ou trop courte (16 caractères au minimum) : "
            "l'authentification ne peut pas être assurée."
        )
    return str(secret)
