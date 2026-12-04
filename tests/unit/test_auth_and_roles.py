"""
GOV-AI 2.0 — authentification, rôles, et la séparation des deux « profils ».

Registre d'actions : **M01** (authentifier et autoriser les accès).

Ce qui est vérifié ici sans base ni application, parce que ce sont les règles
qui doivent être justes avant tout le reste :

  — un rôle est un droit, un style de rédaction n'en est pas un, et aucun des
    deux ne doit pouvoir influencer l'autre ;
  — l'erreur par défaut refuse : une valeur de rôle inconnue retombe sur
    l'usager, jamais sur l'administrateur ;
  — un jeton expiré et un jeton invalide sont deux refus distincts ;
  — la ressource d'autrui répond 404 et non 403.

Les contrôles de bout en bout sur la pile réelle (matrice des 33 routes, et
propriété des conversations entre deux comptes) sont faits à part : ils
demandent les huit services, et un test qui en a besoin pour vérifier qu'un
jeton expiré est refusé ne serait jamais écrit.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.v1.auth import WORKSPACES, allowed_workspaces  # noqa: E402
from app.core.security import (  # noqa: E402
    PASSWORD_MIN_LENGTH,
    ExpiredTokenError,
    InvalidTokenError,
    TOKEN_TYPE_ACCESS,
    WeakPasswordError,
    create_access_token,
    decode_access_token,
    hash_password,
    validate_password,
    verify_password,
)
from app.models.domain import Role, UserProfile, RedactionStyle  # noqa: E402
from app.services.auth.user_service import (  # noqa: E402
    normalize_username,
    parse_role,
    parse_style,
)

#: Mot de passe d'essai, sans rapport avec aucun compte réel. Délibérément
#: éloigné de la forme employée par les comptes de développement : un dépôt
#: public n'a pas à renseigner sur le schéma des mots de passe en service.
BON_MOT_DE_PASSE = "chaine-de-controle-sans-usage"


# ── Rôles : un droit, hiérarchique ────────────────────────────────────────────

def test_les_rangs_sont_ordonnes():
    assert Role.USAGER.rank < Role.GESTIONNAIRE.rank < Role.ADMINISTRATEUR.rank


@pytest.mark.parametrize(
    "role,exige,attendu",
    [
        (Role.USAGER, Role.USAGER, True),
        (Role.USAGER, Role.GESTIONNAIRE, False),
        (Role.USAGER, Role.ADMINISTRATEUR, False),
        (Role.GESTIONNAIRE, Role.USAGER, True),
        (Role.GESTIONNAIRE, Role.GESTIONNAIRE, True),
        (Role.GESTIONNAIRE, Role.ADMINISTRATEUR, False),
        (Role.ADMINISTRATEUR, Role.USAGER, True),
        (Role.ADMINISTRATEUR, Role.GESTIONNAIRE, True),
        (Role.ADMINISTRATEUR, Role.ADMINISTRATEUR, True),
    ],
)
def test_couverture_hierarchique(role, exige, attendu):
    assert role.covers(exige) is attendu


def test_un_role_inconnu_retombe_sur_usager():
    """
    L'erreur par défaut refuse. Une colonne modifiée à la main ou un rôle
    supprimé d'une version à l'autre ne doit pas ouvrir le système ; un repli
    sur administrateur le ferait au premier caractère de travers.
    """
    assert parse_role("super-admin") is Role.USAGER
    assert parse_role(None) is Role.USAGER
    assert parse_role("") is Role.USAGER


def test_un_role_deja_type_traverse_intact():
    """
    `str(Role.USAGER)` vaut « Role.USAGER » et non « usager » pour une
    énumération à mixin `str` depuis Python 3.11 : sans garde, repasser un rôle
    par `parse_role` le dégraderait silencieusement en usager. Le défaut a été
    constaté en écrivant le contrôle du WebSocket de fine-tuning.
    """
    assert str(Role.ADMINISTRATEUR) != Role.ADMINISTRATEUR.value
    assert parse_role(Role.ADMINISTRATEUR) is Role.ADMINISTRATEUR
    assert parse_style(UserProfile.JURIST) is UserProfile.JURIST


def test_un_role_lu_en_base_se_reconstruit():
    assert parse_role("gestionnaire") is Role.GESTIONNAIRE
    assert parse_role("administrateur") is Role.ADMINISTRATEUR


# ── Styles de rédaction : pas un droit ────────────────────────────────────────

def test_le_style_est_un_alias_du_profil_historique():
    """
    `RedactionStyle` nomme ce que l'énumération désigne réellement ; le nom
    `UserProfile` est conservé parce que ses valeurs sont enregistrées en base
    et que le champ `profile` de l'API les emploie déjà.
    """
    assert RedactionStyle is UserProfile


def test_un_style_inconnu_retombe_sur_citoyen():
    assert parse_style("notaire") is UserProfile.CITIZEN
    assert parse_style(None) is UserProfile.CITIZEN


def test_aucun_style_ne_figure_parmi_les_roles():
    """
    Le mot « agent » existe des deux côtés et ne désigne pas la même chose :
    un registre de langue d'un côté, rien du tout de l'autre. Les deux
    vocabulaires doivent rester disjoints, sinon la confusion finira par se
    traduire en code — « profile == 'agent' » tenu pour un droit.
    """
    roles = {r.value for r in Role}
    styles = {s.value for s in UserProfile}
    assert roles & styles == set()
    assert "agent" in styles and "agent" not in roles


# ── Espaces de l'interface ────────────────────────────────────────────────────

def test_un_usager_ne_voit_que_la_conversation():
    """
    Le point demandé explicitement : un usager n'atteint ni la supervision, ni
    la maintenance, ni la mise à jour du modèle.
    """
    assert allowed_workspaces(Role.USAGER) == ["chat"]


def test_un_gestionnaire_ajoute_le_corpus_et_rien_de_plus():
    espaces = allowed_workspaces(Role.GESTIONNAIRE)
    assert set(espaces) == {"chat", "corpus"}
    assert "health" not in espaces
    assert "finetuning" not in espaces


def test_un_administrateur_atteint_tous_les_espaces():
    assert set(allowed_workspaces(Role.ADMINISTRATEUR)) == set(WORKSPACES)


def test_les_espaces_sensibles_exigent_l_administration():
    for espace in ("health", "evaluation", "finetuning"):
        assert WORKSPACES[espace] is Role.ADMINISTRATEUR


# ── Mots de passe ─────────────────────────────────────────────────────────────

def test_un_mot_de_passe_se_verifie():
    empreinte = hash_password(BON_MOT_DE_PASSE)
    assert empreinte != BON_MOT_DE_PASSE
    assert verify_password(BON_MOT_DE_PASSE, empreinte) is True
    assert verify_password("autre chose entierement", empreinte) is False


def test_deux_empreintes_du_meme_mot_different():
    """Le sel doit varier : deux empreintes identiques révéleraient son absence."""
    assert hash_password(BON_MOT_DE_PASSE) != hash_password(BON_MOT_DE_PASSE)


def test_un_mot_de_passe_trop_court_est_refuse():
    with pytest.raises(WeakPasswordError):
        validate_password("a" * (PASSWORD_MIN_LENGTH - 1))


def test_un_mot_de_passe_trop_long_est_refuse_et_non_tronque():
    """
    bcrypt ne tient pas plus de 72 octets. Tronquer rendrait équivalents deux
    mots de passe partageant leur début, et laisserait croire à un secret plus
    long qu'il ne l'est.
    """
    with pytest.raises(WeakPasswordError):
        validate_password("a" * 73)


def test_une_empreinte_absente_refuse_sans_lever():
    """
    Un compte sans mot de passe utilisable ne doit pas pouvoir se connecter, et
    ne doit pas non plus produire une erreur technique — qui le distinguerait
    des autres comptes auprès de qui sonde.
    """
    assert verify_password(BON_MOT_DE_PASSE, None) is False
    assert verify_password(BON_MOT_DE_PASSE, "") is False


def test_une_empreinte_illisible_refuse_sans_lever():
    assert verify_password(BON_MOT_DE_PASSE, "ceci-n-est-pas-une-empreinte") is False


def test_un_mot_de_passe_trop_long_a_la_verification_refuse_sans_lever():
    """
    Laisser remonter l'erreur de bcrypt donnerait un 500 à la connexion, de
    quoi distinguer en sondant un mot de passe long d'un mot de passe faux.
    """
    empreinte = hash_password(BON_MOT_DE_PASSE)
    assert verify_password("a" * 500, empreinte) is False


# ── Jetons ────────────────────────────────────────────────────────────────────

def _secret_pose(monkeypatch) -> None:
    """Clé de signature suffisante, pour que la signature soit possible."""
    from app.core.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        settings, "jwt_secret_key", "cle-de-signature-de-controle-suffisamment-longue", raising=False
    )
    monkeypatch.setattr(settings, "jwt_algorithm", "HS256", raising=False)
    monkeypatch.setattr(settings, "jwt_expire_minutes", 60, raising=False)


def test_un_jeton_se_signe_et_se_relit(monkeypatch):
    _secret_pose(monkeypatch)
    jeton = create_access_token(subject="compte-1", role=Role.ADMINISTRATEUR.value)
    claims = decode_access_token(jeton)
    assert claims.subject == "compte-1"
    assert claims.role == "administrateur"
    assert claims.token_type == TOKEN_TYPE_ACCESS
    assert claims.seconds_remaining > 0


def test_le_sujet_est_l_identifiant_interne(monkeypatch):
    """
    Et non le nom d'utilisateur : un nom peut être réattribué, et un jeton ne
    doit pas devenir celui d'un autre compte parce qu'un nom a changé de main.
    """
    _secret_pose(monkeypatch)
    claims = decode_access_token(
        create_access_token(subject="8f1c-identifiant-interne", role="usager")
    )
    assert claims.subject == "8f1c-identifiant-interne"


def test_un_jeton_expire_est_refuse_comme_tel(monkeypatch):
    """
    Distinct d'un jeton invalide : l'expiration est la vie normale d'une
    session, et l'interface doit pouvoir reconnecter sans présenter une erreur.
    """
    _secret_pose(monkeypatch)
    jeton = create_access_token(subject="c1", role="usager", expires_minutes=-1)
    with pytest.raises(ExpiredTokenError):
        decode_access_token(jeton)


def test_un_jeton_mal_signe_est_invalide_non_expire(monkeypatch):
    _secret_pose(monkeypatch)
    jeton = create_access_token(subject="c1", role="usager")
    altere = jeton[:-4] + ("aaaa" if not jeton.endswith("aaaa") else "bbbb")
    with pytest.raises(InvalidTokenError):
        decode_access_token(altere)


def test_un_jeton_signe_avec_une_autre_cle_est_refuse(monkeypatch):
    _secret_pose(monkeypatch)
    jeton = create_access_token(subject="c1", role="administrateur")

    from app.core.config import get_settings

    monkeypatch.setattr(
        get_settings(), "jwt_secret_key", "une-tout-autre-cle-de-signature-longue", raising=False
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(jeton)


def test_un_jeton_d_un_autre_type_n_ouvre_pas_l_acces(monkeypatch):
    """Un jeton signé pour un autre usage ne doit pas servir d'accès."""
    _secret_pose(monkeypatch)
    from jose import jwt

    from app.core.config import get_settings

    settings = get_settings()
    issued = datetime.now(timezone.utc)
    charge = {
        "sub": "c1",
        "role": "administrateur",
        "typ": "reinitialisation_mot_de_passe",
        "iat": int(issued.timestamp()),
        "exp": int((issued + timedelta(minutes=10)).timestamp()),
    }
    jeton = jwt.encode(charge, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    with pytest.raises(InvalidTokenError):
        decode_access_token(jeton)


def test_un_jeton_sans_sujet_est_refuse(monkeypatch):
    _secret_pose(monkeypatch)
    from jose import jwt

    from app.core.config import get_settings

    settings = get_settings()
    issued = datetime.now(timezone.utc)
    jeton = jwt.encode(
        {
            "role": "usager",
            "typ": TOKEN_TYPE_ACCESS,
            "iat": int(issued.timestamp()),
            "exp": int((issued + timedelta(minutes=10)).timestamp()),
        },
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(jeton)


def test_sans_cle_suffisante_on_refuse_de_signer(monkeypatch):
    """
    Signer avec une clé vide produirait des jetons que n'importe qui peut
    forger. Mieux vaut une erreur à la première connexion qu'une
    authentification qui paraît fonctionner sans rien garantir.
    """
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "jwt_secret_key", "", raising=False)
    with pytest.raises(RuntimeError):
        create_access_token(subject="c1", role="usager")

    monkeypatch.setattr(get_settings(), "jwt_secret_key", "trop-courte", raising=False)
    with pytest.raises(RuntimeError):
        create_access_token(subject="c1", role="usager")


# ── Noms d'utilisateur ────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "saisi,attendu",
    [("Nicol", "nicol"), ("  NICOL  ", "nicol"), ("agent1", "agent1"), ("", "")],
)
def test_le_nom_est_normalise(saisi, attendu):
    """
    « Nicol » et « nicol » seraient deux comptes pour la base et un seul pour
    qui s'y connecte : l'un pourrait se voir refuser son mot de passe sans
    comprendre, ou atteindre les conversations de l'autre.
    """
    assert normalize_username(saisi) == attendu


# ── Ressource d'autrui ────────────────────────────────────────────────────────

def _compte(identifiant: str, role: Role = Role.USAGER):
    from app.services.auth.user_service import Account

    return Account(
        id=identifiant,
        username=identifiant,
        display_name=None,
        role=role,
        redaction_style=UserProfile.CITIZEN,
        is_active=True,
    )


def test_le_proprietaire_passe():
    from app.api.deps import ensure_owner

    ensure_owner(_compte("c1"), "c1", "Conversation x")  # ne lève pas


def test_la_ressource_d_autrui_repond_404_et_non_403():
    """
    Répondre « interdit » confirmerait que la conversation existe, et un
    identifiant suffirait à sonder ce que les autres ont demandé.
    """
    from fastapi import HTTPException

    from app.api.deps import ensure_owner

    with pytest.raises(HTTPException) as refus:
        ensure_owner(_compte("c1"), "c2", "Conversation x")
    assert refus.value.status_code == 404
    assert "introuvable" in refus.value.detail


def test_un_administrateur_n_est_pas_excepte():
    """
    Il peut tout administrer, pas tout lire. Rien dans l'exploitation du
    système n'exige d'ouvrir la conversation d'un usager, et le prévoir « au
    cas où » ferait du rôle d'exploitation un droit de lecture générale.
    """
    from fastapi import HTTPException

    from app.api.deps import ensure_owner

    with pytest.raises(HTTPException) as refus:
        ensure_owner(_compte("admin", Role.ADMINISTRATEUR), "c2", "Conversation x")
    assert refus.value.status_code == 404


def test_une_ressource_sans_proprietaire_reste_fermee():
    """
    Les conversations antérieures à l'authentification ont `user_id` à NULL.
    Elles n'appartiennent à personne de vérifiable : les ouvrir à tous serait
    rouvrir le défaut que M01 corrige.
    """
    from fastapi import HTTPException

    from app.api.deps import ensure_owner

    with pytest.raises(HTTPException):
        ensure_owner(_compte("c1"), None, "Conversation x")
