"""
GOV-AI 2.0 — ouvrir un compte depuis la ligne de commande.

Registre d'actions : **M01** (authentifier et autoriser les accès).

## Pourquoi hors ligne, et pas par une route

Aucune route ne permet de s'inscrire ni de se donner un rôle. Le premier
administrateur doit donc naître ailleurs, et c'est ici — sur la machine qui
héberge l'installation, par quelqu'un qui y a déjà accès.

Une route d'amorçage « ouverte tant qu'aucun compte n'existe » serait plus
commode et franchement dangereuse : elle reste ouverte entre le déploiement et
la première création, et personne ne surveille cette fenêtre. Le premier
arrivé devient administrateur.

## Usage

    python scripts/admin/create_account.py --username nicol --role administrateur
    python scripts/admin/create_account.py --username agent1 --role usager \\
        --style agent --display-name "Agent de guichet"

Le mot de passe est demandé sans écho. `--password-stdin` le lit sur l'entrée
standard, pour un déploiement automatisé :

    printf '%s' "$MOT_DE_PASSE" | python scripts/admin/create_account.py \\
        --username nicol --role administrateur --password-stdin

Il n'est jamais passé en argument : les arguments d'un processus sont lisibles
par `ps`, et l'historique du shell les conserve.
"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        password = sys.stdin.readline().rstrip("\n")
        if not password:
            raise SystemExit("ERREUR : aucun mot de passe sur l'entrée standard.")
        return password

    first = getpass.getpass("Mot de passe : ")
    second = getpass.getpass("Confirmation : ")
    if first != second:
        raise SystemExit("ERREUR : les deux saisies diffèrent.")
    return first


async def _run(args: argparse.Namespace) -> int:
    from app.core.security import WeakPasswordError
    from app.models.domain import Role, UserProfile
    from app.services.auth import user_service

    try:
        role = Role(args.role)
    except ValueError:
        print(
            f"ERREUR : rôle inconnu « {args.role} ». "
            f"Valeurs possibles : {', '.join(r.value for r in Role)}",
            file=sys.stderr,
        )
        return 2
    try:
        style = UserProfile(args.style)
    except ValueError:
        print(
            f"ERREUR : style inconnu « {args.style} ». "
            f"Valeurs possibles : {', '.join(s.value for s in UserProfile)}",
            file=sys.stderr,
        )
        return 2

    existing = await user_service.count_accounts()
    password = _read_password(args.password_stdin)

    try:
        account = await user_service.create_account(
            username=args.username,
            password=password,
            role=role,
            display_name=args.display_name,
            email=args.email,
            redaction_style=style,
        )
    except user_service.UsernameTakenError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1
    except WeakPasswordError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1

    print("── Compte créé ──")
    print(f"   identifiant interne : {account.id}")
    print(f"   nom                 : {account.username}")
    print(f"   affiché             : {account.label}")
    print(f"   rôle                : {account.role.value}")
    print(f"   style de rédaction  : {account.redaction_style.value}")
    if existing == 0:
        print()
        print("   Premier compte de cette installation.")
        if role is not Role.ADMINISTRATEUR:
            # Dit, et non corrigé : attribuer un rôle que l'exploitant n'a pas
            # demandé serait pire que le laisser constater son oubli.
            print(
                "   ATTENTION : il n'est pas administrateur. Personne ne peut "
                "donc encore créer de compte par l'API."
            )
    return 0


async def _close() -> None:
    try:
        from app.storage.postgres_client import close_postgres

        await close_postgres()
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    _force_utf8_stdout()
    parser = argparse.ArgumentParser(description="Ouvre un compte GOV-AI 2.0")
    parser.add_argument("--username", required=True)
    parser.add_argument(
        "--role", default="usager",
        help="usager | gestionnaire | administrateur (défaut : usager)",
    )
    parser.add_argument(
        "--style", default="citizen",
        help="Style de rédaction initial : citizen | agent | enterprise | jurist",
    )
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--email", default=None)
    parser.add_argument(
        "--password-stdin", action="store_true",
        help="Lire le mot de passe sur l'entrée standard au lieu de le demander",
    )
    args = parser.parse_args()

    async def run() -> int:
        try:
            return await _run(args)
        finally:
            await _close()

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
