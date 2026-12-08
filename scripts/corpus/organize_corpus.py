"""
GOV-AI 2.0 — Classement du corpus d'après le manifeste d'inventaire.

Déplace (ou copie) chaque PDF vers la destination que `inventory_corpus.py` a
calculée, en consignant chaque opération dans un journal qui permet de revenir
exactement en arrière.

    python scripts/corpus/organize_corpus.py                      # simulation
    python scripts/corpus/organize_corpus.py --apply              # déplacement
    python scripts/corpus/organize_corpus.py --apply --copy       # copie
    python scripts/corpus/organize_corpus.py --rollback <journal>  # annulation

Registre d'actions : D04 (provenance), I03 (périmètres), F01 (identité des
données), et la clause de retour arrière du lot L2.

Pourquoi un déplacement plutôt qu'une copie par défaut : le corpus pèse 2,7 Gio
et le budget d'essai du banc est de 15 Gio pour environ 65 Gio libres. Dupliquer
l'arborescence consommerait un cinquième de ce budget sans rien apporter — la
provenance est conservée par le journal et le manifeste, pas par le fichier
d'origine. `--copy` reste disponible quand le dossier source doit rester intact.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.corpus.corpus_identity import sha256_file  # noqa: E402

DEFAULT_MANIFEST = "metadata/corpus/manifest_corpus.json"
DEFAULT_TARGET = "docs/corpus"
JOURNAL_DIR = "metadata/corpus/journaux"


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Manifeste introuvable : {path}\n"
            "Lancer d'abord : python scripts/corpus/inventory_corpus.py"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_source_root(
    manifest: dict[str, Any],
    override: Optional[str] = None,
) -> Path:
    """
    Retrouve la racine source, quel que soit l'endroit où l'inventaire a tourné.

    Le manifeste porte un chemin absolu, qui vaut pour la machine qui l'a écrit.
    Un inventaire lancé dans le conteneur enregistre « /app/docs », introuvable
    depuis l'hôte Windows — et le classement se fait souvent de l'autre côté.
    Trois recours, dans cet ordre : l'option explicite, le chemin absolu s'il
    existe, puis le chemin relatif à la racine du projet.
    """
    if override:
        path = Path(override)
        return path if path.is_absolute() else ROOT / path

    absolute = Path(manifest.get("source_root", ""))
    if absolute.is_dir():
        return absolute

    relative = manifest.get("source_root_relative")
    if relative:
        candidate = ROOT / relative
        if candidate.is_dir():
            return candidate

    # Dernier recours : réinterpréter le dernier segment sous la racine du
    # projet. Couvre les manifestes écrits avant l'ajout du chemin relatif.
    if absolute.name:
        candidate = ROOT / absolute.name
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        f"Racine source introuvable. Le manifeste indique « {absolute} », qui "
        "n'existe pas ici. Préciser --source (ex. : --source docs)."
    )


def plan_operations(
    manifest: dict[str, Any],
    target_root: Path,
    only_indexable: bool,
    source_root: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Construit la liste des opérations à exécuter, sans rien toucher."""
    source_root = source_root or resolve_source_root(manifest)
    operations: list[dict[str, Any]] = []

    for record in manifest["documents"]:
        if only_indexable and not record["indexable"]:
            continue
        source = source_root / record["origin_path"]
        destination = target_root / record["destination"]
        operations.append({
            "origin_path": record["origin_path"],
            "source": str(source),
            "destination": str(destination),
            "sha256": record["sha256"],
            "decision": record["decision"],
            "size_bytes": record["size_bytes"],
        })
    return operations


def execute(
    operations: list[dict[str, Any]],
    apply: bool,
    copy: bool,
    verbose: bool,
) -> dict[str, Any]:
    """
    Exécute ou simule les opérations.

    Trois cas sont distingués et comptés séparément, parce que les confondre
    masquerait un classement incomplet :
      déplacé/copié — l'opération a eu lieu ;
      déjà_en_place — la destination porte déjà le même contenu (empreinte
                      identique) : rien à faire, le script est rejouable ;
      conflit       — la destination existe avec un contenu différent : rien
                      n'est écrasé, l'opération est refusée et signalée ;
      source_absente— le fichier source a disparu depuis l'inventaire.
    """
    journal: list[dict[str, Any]] = []
    counters = {"déplacé": 0, "copié": 0, "déjà_en_place": 0, "conflit": 0, "source_absente": 0}
    conflicts: list[str] = []

    for operation in operations:
        source = Path(operation["source"])
        destination = Path(operation["destination"])

        if not source.exists():
            counters["source_absente"] += 1
            conflicts.append(f"source absente : {operation['origin_path']}")
            continue

        if destination.exists():
            if sha256_file(destination) == operation["sha256"]:
                counters["déjà_en_place"] += 1
                continue
            counters["conflit"] += 1
            conflicts.append(
                f"destination occupée par un autre contenu : {operation['destination']}"
            )
            continue

        action = "copié" if copy else "déplacé"
        if verbose:
            print(f"  {action[:-1]}… {operation['origin_path']}\n        → {operation['destination']}")

        if apply:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if copy:
                shutil.copy2(source, destination)
            else:
                shutil.move(str(source), str(destination))
            journal.append({
                "action": action,
                "source": portable_path(operation["source"]),
                "destination": portable_path(operation["destination"]),
                "sha256": operation["sha256"],
            })
        counters[action] += 1

    return {"counters": counters, "conflicts": conflicts, "journal": journal}


def find_empty_directories(source_root: Path, target_root: Path) -> list[Path]:
    """
    Dossiers vides laissés par les déplacements, sous la racine source.

    Après le classement, les dossiers de livraison (`PM/`, `PRC/`,
    `Conférence Annuelle 2025/`) et les anciens sous-dossiers du corpus ne
    contiennent plus rien. Les laisser donne une arborescence trompeuse, où
    l'on cherche encore des fichiers là où il n'y en a plus.

    Seules les deux racines sont épargnées. Les sous-dossiers de la cible sont
    bien élagués : ils ne sont créés qu'au moment où un fichier y atterrit, si
    bien qu'un dossier de type vide signifie que ses fichiers en sont partis —
    c'est le cas des scans reclassés après OCR, dont le type change. Il sera
    recréé au prochain fichier de ce type.
    """
    if not source_root.exists():
        return []

    empty: list[Path] = []
    # Du plus profond au moins profond : vider un dossier feuille peut rendre
    # son parent vide à son tour.
    for path in sorted(source_root.rglob("*"), key=lambda p: -len(p.parts)):
        if not path.is_dir():
            continue
        if path in {source_root, target_root}:
            continue
        try:
            if not any(path.iterdir()):
                empty.append(path)
        except OSError:
            continue
    return empty


def prune_empty_directories(
    source_root: Path,
    target_root: Path,
    apply: bool,
    verbose: bool = True,
) -> list[str]:
    """Supprime les dossiers vides, ou les liste en simulation."""
    removed: list[str] = []
    # Recalculé à chaque passe : la suppression d'un dossier feuille peut
    # rendre son parent vide.
    for _ in range(6):
        candidates = find_empty_directories(source_root, target_root)
        if not candidates:
            break
        for path in candidates:
            label = str(path.relative_to(source_root)).replace("\\", "/")
            if verbose:
                print(f"  dossier vide : {label}")
            if apply:
                try:
                    path.rmdir()
                except OSError:
                    continue
            removed.append(label)
        if not apply:
            break
    return removed


def portable_path(path: "Path | str") -> str:
    """
    Chemin tel qu'il doit être consigné dans un journal : relatif à la racine du
    dépôt quand il s'y trouve, absolu sinon.

    Un journal est une pièce d'archive : il est versionné, relu sur une autre
    machine, et publié avec le mémoire. Y écrire le chemin absolu de la
    machine qui a classé, de la forme « C:/Users/<session>/... », y inscrit le nom de
    session de son propriétaire, et rend l'annulation impossible depuis un
    autre poste ou depuis un conteneur, où ce chemin ne désigne rien. Le
    manifeste porte déjà un `source_root_relative` pour cette raison ; le
    journal n'avait pas l'équivalent.

    Un corpus placé hors du dépôt ne peut pas être relativisé : le chemin
    absolu est alors la seule indication exacte, et il est conservé tel quel
    plutôt que remplacé par une forme portable mais fausse.
    """
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(candidate)


def resolve_journal_path(stored: str) -> Path:
    """
    Inverse de `portable_path` : rend utilisable ici un chemin consigné.

    Accepte les deux formes, car les journaux antérieurs à `portable_path`
    portent des chemins absolus et doivent rester annulables.
    """
    candidate = Path(stored)
    return candidate if candidate.is_absolute() else ROOT / candidate


def relocate_journal(journal_path: Path, apply: bool = True) -> dict:
    """
    Réécrit un journal déjà produit sous la forme portable.

    Les journaux des classements passés sont la seule trace des déplacements
    effectués, et la source dont `identity_ledger.build_from_journals`
    reconstitue les noms d'origine. Ils doivent donc être conservés, et pour
    cela être débarrassés des chemins de la machine qui les a écrits. Seuls
    les champs de chemin changent : l'action, l'empreinte et l'horodatage sont
    la pièce elle-même et ne sont pas touchés.
    """
    data = json.loads(journal_path.read_text(encoding="utf-8"))
    changed = 0
    if "manifest" in data:
        rewritten = portable_path(data["manifest"])
        if rewritten != data["manifest"]:
            data["manifest"] = rewritten
            changed += 1
    for entry in data.get("operations", []):
        for field in ("source", "destination"):
            if field not in entry:
                continue
            rewritten = portable_path(entry[field])
            if rewritten != entry[field]:
                entry[field] = rewritten
                changed += 1
    if apply and changed:
        journal_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return {"journal": journal_path.name, "chemins_reecrits": changed}


def write_journal(entries: list[dict[str, Any]], manifest_path: Path) -> Optional[Path]:
    if not entries:
        return None
    journal_dir = ROOT / JOURNAL_DIR
    journal_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = journal_dir / f"classement_{stamp}.json"
    path.write_text(
        json.dumps({
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "manifest": portable_path(manifest_path),
            "operation_count": len(entries),
            "operations": entries,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def rollback(journal_path: Path, verbose: bool = True) -> int:
    """
    Remet chaque fichier à sa place d'origine.

    Une copie est supprimée, un déplacement est inversé. L'empreinte est
    vérifiée avant toute suppression : on ne détruit pas un fichier dont on
    n'est pas certain qu'il est bien celui que l'on a écrit.
    """
    data = json.loads(journal_path.read_text(encoding="utf-8"))
    undone = failed = 0

    for entry in reversed(data["operations"]):
        destination = resolve_journal_path(entry["destination"])
        source = resolve_journal_path(entry["source"])

        if not destination.exists():
            print(f"  absent, ignoré : {destination}")
            failed += 1
            continue
        if sha256_file(destination) != entry["sha256"]:
            print(f"  contenu modifié depuis le classement, ignoré : {destination}")
            failed += 1
            continue

        if entry["action"] == "copié":
            destination.unlink()
        else:
            if source.exists():
                print(f"  origine déjà occupée, ignoré : {source}")
                failed += 1
                continue
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(destination), str(source))
        undone += 1
        if verbose:
            print(f"  annulé : {destination.name}")

    print(f"\n{undone} opérations annulées, {failed} ignorées.")
    return 0 if failed == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classement du corpus GOV-AI 2.0")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--source", default=None,
        help=(
            "Racine source, si celle du manifeste est introuvable ici "
            "(inventaire lancé dans un conteneur, classement depuis l'hôte)."
        ),
    )
    parser.add_argument("--target", default=DEFAULT_TARGET, help="Racine du corpus classé")
    parser.add_argument("--apply", action="store_true", help="Exécuter (sinon : simulation)")
    parser.add_argument("--copy", action="store_true", help="Copier au lieu de déplacer")
    parser.add_argument(
        "--only-indexable", action="store_true",
        help="Ne traiter que les fichiers retenus (ignorer scans, doublons, illisibles)",
    )
    parser.add_argument("--rollback", metavar="JOURNAL", help="Annuler un classement")
    parser.add_argument(
        "--relocaliser-journaux", action="store_true",
        help=(
            "Réécrire les journaux existants avec des chemins relatifs au dépôt, "
            "pour qu'ils puissent être versionnés et rejoués depuis un autre poste."
        ),
    )
    parser.add_argument(
        "--prune-empty", action="store_true",
        help=(
            "Supprimer les dossiers devenus vides sous la racine source "
            "(dossiers de livraison, anciens sous-dossiers du corpus). "
            "Sans --apply, ils sont seulement listés."
        ),
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> int:
    _force_utf8_stdout()
    args = parse_args()

    if args.relocaliser_journaux:
        journal_dir = ROOT / JOURNAL_DIR
        if not journal_dir.is_dir():
            print(f"ERREUR : dossier de journaux introuvable : {journal_dir}", file=sys.stderr)
            return 2
        print("── Relocalisation des journaux ──")
        total = 0
        for journal in sorted(journal_dir.glob("classement_*.json")):
            outcome = relocate_journal(journal, apply=args.apply)
            total += outcome["chemins_reecrits"]
            print(f"   {outcome['journal']:<34} {outcome['chemins_reecrits']:>5} chemins")
        verb = "réécrits" if args.apply else "à réécrire (--apply pour appliquer)"
        print(f"   total : {total} chemins {verb}")
        return 0

    if args.rollback:
        journal_path = Path(args.rollback)
        if not journal_path.is_absolute():
            journal_path = ROOT / journal_path
        return rollback(journal_path, verbose=not args.quiet)

    manifest_path = ROOT / args.manifest if not Path(args.manifest).is_absolute() else Path(args.manifest)
    target_root = ROOT / args.target if not Path(args.target).is_absolute() else Path(args.target)

    manifest = load_manifest(manifest_path)
    try:
        source_root = resolve_source_root(manifest, args.source)
    except FileNotFoundError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    operations = plan_operations(manifest, target_root, args.only_indexable, source_root)

    mode = "EXÉCUTION" if args.apply else "SIMULATION"
    verb = "copie" if args.copy else "déplacement"
    print(f"── Classement du corpus · {mode} · {verb} ──")
    print(f"   manifeste : {manifest_path}")
    print(f"   source    : {source_root}")
    print(f"   cible     : {target_root}")
    print(f"   opérations prévues : {len(operations)}\n")

    result = execute(operations, apply=args.apply, copy=args.copy, verbose=not args.quiet)

    print("\n── Résultat ──")
    for key, value in result["counters"].items():
        if value:
            print(f"   {key:<15} {value:>4}")

    if result["conflicts"]:
        print(f"\n   {len(result['conflicts'])} anomalies :")
        for message in result["conflicts"][:20]:
            print(f"     - {message}")
        if len(result["conflicts"]) > 20:
            print(f"     … et {len(result['conflicts']) - 20} autres")

    if args.prune_empty:
        # `source_root` est celui que `resolve_source_root` a établi. Le relire
        # dans le manifeste ramènerait le chemin de la machine qui a inventorié
        # — « /app/docs » pour un inventaire en conteneur — et l'élagage ne
        # trouverait rien, sans erreur ni avertissement.
        print("\n── Dossiers vides ──")
        pruned = prune_empty_directories(
            source_root, target_root, apply=args.apply, verbose=not args.quiet
        )
        if not pruned:
            print("   aucun")
        elif args.apply:
            print(f"   {len(pruned)} dossier(s) supprimé(s)")
        else:
            print(f"   {len(pruned)} dossier(s) seraient supprimés (--apply pour exécuter)")

    journal_path_written = write_journal(result["journal"], manifest_path)
    if journal_path_written:
        print(f"\n   journal : {journal_path_written}")
        print(f"   annulation : python scripts/corpus/organize_corpus.py --rollback "
              f"{journal_path_written.relative_to(ROOT)}")
    elif not args.apply:
        print("\n   Rien n'a été écrit. Ajouter --apply pour exécuter.")

    return 1 if result["counters"]["conflit"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
