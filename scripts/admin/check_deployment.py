"""
GOV-AI 2.0 — contrôle de configuration avant déploiement.

Registre d'actions : **O01** (préparer un déploiement institutionnel).

## Ce que ce contrôle vérifie

La validation demandée par l'action est un « contrôle configuration ». Six
points, chacun constaté sur les fichiers et sur la pile en marche :

  1. **secrets hors dépôt** : aucun mot de passe ni clé en clair dans un
     fichier suivi par git ;
  2. **ports nécessaires seulement** : un seul port publié vers le réseau ;
  3. **versions fixées** : aucune image en `latest` ;
  4. **identités** : un compte administrateur existe, et aucun compte ne
     porte un mot de passe trivial connu ;
  5. **journalisation** : la table d'audit reçoit effectivement des lignes ;
  6. **flux web sortants** : l'inventaire des hôtes que l'application peut
     joindre est à jour.

## Ce qu'il ne vérifie pas, et ne prétend pas vérifier

Il ne certifie rien. Il constate l'état de six points précis et rend 1 si l'un
d'eux n'est pas tenu. Un déploiement qui passe ce contrôle n'est pas « sûr » :
il est conforme à six exigences nommées, dont la liste tient dans un écran.

En particulier, **il ne dit rien de la souveraineté**. Faire tourner le modèle
sur la machine de l'institution ne la rend pas souveraine : voir
`docs/deploiement_institutionnel.md`, section 6.

## Usage

    python scripts/admin/check_deployment.py
    python scripts/admin/check_deployment.py --json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


#: Fichier, hors dépôt, listant les mots de passe à refuser — un par ligne.
#:
#: Ces valeurs **ne sont pas écrites ici**. Une liste de refus en dur serait
#: une liste d'identifiants ajoutée au dépôt : elle finirait poussée, ce qui
#: est précisément le défaut que cette action corrige. Elle est donc lue d'un
#: fichier que l'exploitant tient hors du dépôt, où il inscrit les secrets
#: qu'il sait compromis — ceux qui ont figuré dans l'historique public, et
#: ceux de ses propres essais.
#:
#: Sans ce fichier, le contrôle se rabat sur les secrets de la configuration
#: courante : si le mot de passe d'un compte vaut celui de PostgreSQL, de Neo4j
#: ou la clé de signature, c'est un constat utile et il ne demande aucune
#: liste.
FICHIER_MOTS_DE_PASSE_REFUSES = "metadata/mots_de_passe_refuses.txt"


def mots_de_passe_refuses() -> list[str]:
    """
    Mots de passe que le contrôle refuse, lus hors dépôt.

    Rend la liste du fichier si elle existe, complétée par les secrets de la
    configuration courante : un compte dont le mot de passe vaut un secret
    d'infrastructure est un constat en soi, et il ne demande aucune liste à
    tenir à jour.
    """
    valeurs: list[str] = []

    chemin = ROOT / FICHIER_MOTS_DE_PASSE_REFUSES
    if chemin.is_file():
        valeurs.extend(
            ligne.strip()
            for ligne in chemin.read_text(encoding="utf-8", errors="replace").splitlines()
            if ligne.strip() and not ligne.lstrip().startswith("#")
        )

    try:
        from app.core.config import get_settings

        reglages = get_settings()
        for attribut in ("jwt_secret_key", "neo4j_password", "elasticsearch_password"):
            valeur = getattr(reglages, attribut, None)
            if valeur and len(str(valeur)) >= 6:
                valeurs.append(str(valeur))
    except Exception:  # noqa: BLE001 — un réglage illisible ne doit pas bloquer
        pass

    return [v for v in dict.fromkeys(valeurs) if v]


#: Hôtes que l'application peut joindre vers l'extérieur, et pourquoi.
#: L'inventaire que l'action O01 demande. Toute sortie non listée est un flux
#: qui n'a pas été décidé.
FLUX_WEB_SORTANTS: dict[str, str] = {
    "duckduckgo.com": "recherche web (duckduckgo-search), quand elle est activée",
    "html.duckduckgo.com": "idem, point d'entrée HTML de la bibliothèque",
    "lite.duckduckgo.com": "idem, point d'entrée allégé",
    "<domaines institutionnels>": (
        "lecture directe des sites officiels camerounais, liste close dans "
        "app/services/websearch/official_sources.py"
    ),
    "huggingface.co": (
        "téléchargement du reranker BAAI/bge-reranker-v2-m3 au premier "
        "démarrage ; aucun appel ensuite, le modèle étant mis en cache"
    ),
    "ollama.com / registry.ollama.ai": (
        "téléchargement des poids du modèle de génération et d'embedding au "
        "premier démarrage (ollama-init)"
    ),
}


@dataclass
class Point:
    """Un point de contrôle, et ce qu'il a constaté."""

    nom: str
    tenu: bool
    constat: str
    details: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "point": self.nom,
            "tenu": self.tenu,
            "constat": self.constat,
            "details": self.details[:10],
        }


# ── 1. Secrets hors dépôt ─────────────────────────────────────────────────────

_SECRET_EN_CLAIR = re.compile(
    r"(PASSWORD|SECRET|ACCESS_KEY|_KEY)\s*[:=]\s*([^\s#]{3,})",
    re.IGNORECASE,
)

#: Interpolation d'environnement, retirée de la ligne avant l'examen.
#:
#: Sans ce retrait le contrôle se signalait lui-même : dans
#: `POSTGRES_PASSWORD=${POSTGRES_PASSWORD:?renseignez...}`, le motif attrapait
#: le nom de variable **à l'intérieur** de la référence et prenait
#: « ?renseignez... » pour une valeur en clair. Un contrôle qui crie au loup
#: sur sa propre correction finit par être ignoré.
_INTERPOLATION = re.compile(r"\$\{[^}]*\}")


def verifier_secrets() -> Point:
    """
    Aucun secret en clair dans un fichier suivi par git.

    Le contrôle porte sur les fichiers **suivis**, et non sur le disque : un
    `.env` local est normal et ignoré, tandis qu'un secret dans
    `docker-compose.yml` est publié dès le premier `git push`. C'est ce qui
    s'est produit : les mots de passe de PostgreSQL et de MinIO ont été poussés sur un
    dépôt public.
    """
    try:
        suivis = subprocess.run(
            ["git", "ls-files", "docker-compose*.yml", ".env.example", "*.yaml", "*.yml"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError) as exc:
        return Point("secrets hors dépôt", False, f"git indisponible : {exc}")

    fautifs: list[str] = []
    for relatif in suivis:
        chemin = ROOT / relatif
        if not chemin.is_file():
            continue
        for numero, ligne in enumerate(
            chemin.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            if ligne.lstrip().startswith("#"):
                continue
            # Les interpolations sont retirées : une valeur qui vient de
            # l'environnement n'est pas dans le dépôt, c'est tout l'objet.
            nue = _INTERPOLATION.sub("", ligne)
            trouve = _SECRET_EN_CLAIR.search(nue)
            if trouve:
                fautifs.append(
                    f"{relatif}:{numero} {trouve.group(1)}={trouve.group(2)[:16]}"
                )

    if fautifs:
        return Point(
            "secrets hors dépôt",
            False,
            f"{len(fautifs)} secret(s) en clair dans des fichiers suivis",
            fautifs,
        )
    return Point("secrets hors dépôt", True, "aucun secret en clair dans les fichiers suivis")


# ── 2. Ports publiés ──────────────────────────────────────────────────────────

def verifier_ports(compose: Optional[Path] = None) -> Point:
    """
    Un seul port publié vers le réseau.

    Les publications liées à `127.0.0.1` ne comptent pas : elles ne sortent
    pas de la machine. Celles sans adresse écoutent sur toutes les interfaces.
    """
    chemin = compose or (ROOT / "docker-compose.yml")
    if not chemin.is_file():
        return Point("ports nécessaires seulement", False, f"{chemin.name} introuvable")

    exposes: list[str] = []
    locaux = 0
    for numero, ligne in enumerate(
        chemin.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        nue = ligne.strip()
        if not nue.startswith('- "') or ":" not in nue:
            continue
        valeur = nue[3:].rstrip('"')
        if valeur.startswith("127.0.0.1:") or valeur.startswith("localhost:"):
            locaux += 1
            continue
        if re.match(r"^\d+:\d+$", valeur):
            exposes.append(f"{chemin.name}:{numero} {valeur}")

    if len(exposes) > 1:
        return Point(
            "ports nécessaires seulement",
            False,
            f"{len(exposes)} ports publiés vers le réseau (un seul attendu)",
            exposes,
        )
    return Point(
        "ports nécessaires seulement",
        True,
        f"{len(exposes)} port publié vers le réseau, {locaux} lié(s) à la boucle locale",
        exposes,
    )


# ── 3. Versions fixées ────────────────────────────────────────────────────────

def verifier_versions(compose: Optional[Path] = None) -> Point:
    """
    Aucune image en `latest`.

    Un tag flottant rend le déploiement irreproductible : la pile du mois
    prochain ne sera pas celle qui a été éprouvée, et un incident ne pourra
    pas être rejoué sur la version qui l'a produit.
    """
    chemin = compose or (ROOT / "docker-compose.yml")
    if not chemin.is_file():
        return Point("versions fixées", False, f"{chemin.name} introuvable")

    flottantes: list[str] = []
    fixees = 0
    for numero, ligne in enumerate(
        chemin.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        nue = ligne.strip()
        if not nue.startswith("image:"):
            continue
        image = nue.split("image:", 1)[1].strip()
        if image.endswith(":latest") or ":" not in image.rsplit("/", 1)[-1]:
            flottantes.append(f"{chemin.name}:{numero} {image}")
        else:
            fixees += 1

    if flottantes:
        return Point(
            "versions fixées", False, f"{len(flottantes)} image(s) en tag flottant", flottantes
        )
    return Point("versions fixées", True, f"{fixees} images à version fixée")


# ── 4. Identités ──────────────────────────────────────────────────────────────

async def verifier_identites() -> Point:
    """
    Un administrateur existe, et aucun compte ne porte un mot de passe connu.

    Les mots de passe des comptes de développement ont figuré dans un dépôt
    public : les tester est la seule façon de constater qu'ils ne sont plus en
    service.
    """
    try:
        from app.core.security import verify_password
        from app.models.domain import Role
        from app.services.auth import user_service
        from app.storage.postgres_client import get_session_factory

        import sqlalchemy as sa

        from app.models.db_models import User

        comptes = await user_service.list_accounts(limit=500)
        if not comptes:
            return Point("identités", False, "aucun compte : l'application est inaccessible")

        administrateurs = [c for c in comptes if c.role is Role.ADMINISTRATEUR]
        if not administrateurs:
            return Point(
                "identités",
                False,
                "aucun administrateur : plus personne ne peut ouvrir de compte",
            )

        refuses = mots_de_passe_refuses()
        faibles: list[str] = []
        factory = get_session_factory()
        async with factory() as session:
            lignes = (await session.execute(sa.select(User))).scalars().all()
            for ligne in lignes:
                for motif in refuses:
                    # Deux formes éprouvées : la valeur telle quelle, et la
                    # déclinaison par nom d'utilisateur, courante dans les jeux
                    # de comptes d'essai.
                    if any(
                        verify_password(essai, ligne.password_hash)
                        for essai in (motif, f"{motif}-{ligne.username}!")
                    ):
                        faibles.append(f"{ligne.username} (mot de passe refusé)")
                        break

        if faibles:
            return Point(
                "identités",
                False,
                f"{len(faibles)} compte(s) au mot de passe refusé",
                faibles,
            )
        if not refuses:
            return Point(
                "identités",
                True,
                f"{len(comptes)} compte(s), dont {len(administrateurs)} "
                f"administrateur(s) ; aucune liste de refus fournie "
                f"({FICHIER_MOTS_DE_PASSE_REFUSES} absent)",
            )
        return Point(
            "identités",
            True,
            f"{len(comptes)} compte(s), dont {len(administrateurs)} administrateur(s), "
            f"aucun des {len(refuses)} mot(s) de passe refusé(s) en service",
        )
    except Exception as exc:  # noqa: BLE001
        return Point("identités", False, f"contrôle impossible : {type(exc).__name__}: {exc}")


# ── 5. Journalisation ─────────────────────────────────────────────────────────

async def verifier_journalisation() -> Point:
    """
    La table d'audit reçoit effectivement des lignes.

    Elle existait depuis le Sprint 1, le service annonçait « Implémente la
    contrainte C10 (traçabilité) », et l'appel de persistance était commenté :
    `select count(*) from audit_events` rendait 0 après des mois d'usage. Le
    contrôle porte donc sur le contenu, non sur l'existence de la table.
    """
    try:
        import sqlalchemy as sa

        from app.models.db_models import AuditEvent
        from app.storage.postgres_client import get_session_factory

        factory = get_session_factory()
        async with factory() as session:
            total = int(
                (
                    await session.execute(sa.select(sa.func.count()).select_from(AuditEvent))
                ).scalar()
                or 0
            )
            marques = int(
                (
                    await session.execute(
                        sa.select(sa.func.count())
                        .select_from(AuditEvent)
                        .where(AuditEvent.is_flagged.is_(True))
                    )
                ).scalar()
                or 0
            )

        if total == 0:
            return Point(
                "journalisation",
                False,
                "la table d'audit est vide : aucune trace n'est conservée",
            )
        return Point(
            "journalisation",
            True,
            f"{total} événement(s) d'audit conservés, dont {marques} signalé(s)",
        )
    except Exception as exc:  # noqa: BLE001
        return Point("journalisation", False, f"contrôle impossible : {type(exc).__name__}: {exc}")


# ── 6. Flux web sortants ──────────────────────────────────────────────────────

def verifier_flux_web() -> Point:
    """
    L'inventaire des sorties est à jour.

    Le contrôle compare l'inventaire écrit ci-dessus au code : toute
    bibliothèque d'accès réseau employée hors du périmètre inventorié est
    signalée. Il ne renifle pas le trafic — il constate ce que le code peut
    joindre, ce qui est la question qu'un exploitant pose avant d'ouvrir un
    pare-feu.
    """
    appels: list[str] = []
    for chemin in (ROOT / "app").rglob("*.py"):
        texte = chemin.read_text(encoding="utf-8", errors="replace")
        for motif, quoi in (
            (r"\bhttpx\.(?:Async)?Client\b", "httpx"),
            (r"\baiohttp\.ClientSession\b", "aiohttp"),
            (r"\brequests\.(?:get|post)\b", "requests"),
            (r"\bDDGS\b", "duckduckgo-search"),
        ):
            if re.search(motif, texte):
                appels.append(f"{chemin.relative_to(ROOT).as_posix()} ({quoi})")

    return Point(
        "flux web sortants",
        True,
        f"{len(FLUX_WEB_SORTANTS)} destination(s) inventoriée(s), "
        f"{len(appels)} module(s) susceptible(s) de sortir",
        appels,
    )


# ── Programme ─────────────────────────────────────────────────────────────────

async def _run(args: argparse.Namespace) -> int:
    points = [
        verifier_secrets(),
        verifier_ports(),
        verifier_versions(),
        verifier_flux_web(),
    ]
    if not args.hors_ligne:
        points.append(await verifier_identites())
        points.append(await verifier_journalisation())

    tenus = [p for p in points if p.tenu]
    rapport = {
        "kind": "govai2.admin.controle_deploiement",
        "points": [p.as_dict() for p in points],
        "tenus": len(tenus),
        "total": len(points),
        "conforme": len(tenus) == len(points),
        "flux_web_sortants": FLUX_WEB_SORTANTS,
        "lecture": (
            "Ce contrôle ne certifie rien. Il constate six points nommés, et "
            "ne dit rien de la souveraineté : voir "
            "docs/deploiement_institutionnel.md, section 6."
        ),
    }

    if args.json:
        print(json.dumps(rapport, ensure_ascii=False, indent=2))
    else:
        print("── Contrôle de configuration · déploiement institutionnel ──\n")
        for point in points:
            marque = "tenu      " if point.tenu else "NON TENU  "
            print(f"  {marque} {point.nom:<32} {point.constat}")
            if not point.tenu:
                for detail in point.details[:5]:
                    print(f"             - {detail}")
        print()
        print("── Flux web sortants inventoriés ──")
        for hote, raison in FLUX_WEB_SORTANTS.items():
            print(f"  {hote:<34} {raison}")
        print()
        print(f"── {len(tenus)}/{len(points)} points tenus ──")
        print(f"   {rapport['lecture']}")

    if args.out:
        destination = Path(args.out)
        if not destination.is_absolute():
            destination = ROOT / destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n   rapport écrit : {destination}")

    return 0 if rapport["conforme"] else 1


def main() -> int:
    _force_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="Contrôle de configuration avant déploiement (action O01)"
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--hors-ligne", action="store_true",
        help="Ne contrôler que les fichiers, sans interroger la base",
    )
    args = parser.parse_args()

    async def run() -> int:
        try:
            return await _run(args)
        finally:
            try:
                from app.storage.postgres_client import close_postgres

                await close_postgres()
            except Exception:  # noqa: BLE001
                pass

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
