"""
GOV-AI 2.0 — Outil de jeu de questions : diagnostic, migration, découpage.

    python scripts/eval/dataset_tool.py diagnose
    python scripts/eval/dataset_tool.py migrate --out eval/datasets/qa_v3.json
    python scripts/eval/dataset_tool.py split --in eval/datasets/qa_v3.json --apply
    python scripts/eval/dataset_tool.py leakage --in eval/datasets/qa_v3.json

Registre d'actions : **D01**, **D02**, **D03**, **D05**.

Aucune sous-commande n'invente de réponse de référence. `diagnose` dit ce que
le jeu permet et ne permet pas de conclure ; `migrate` porte le schéma sans
changer le contenu ; `split` partitionne sans fuite ; `leakage` vérifie.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.evaluation.dataset import (  # noqa: E402
    assign_splits,
    check_leakage,
    diagnose,
    load_dataset,
    migrate_to_v3,
    save_dataset,
)

DEFAULT_DATASET = "eval/datasets/qa_bilingual_annotated.json"


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def render_diagnosis(report: dict) -> str:
    lines: list[str] = ["── Diagnostic du jeu de questions ─────────────────────────"]

    validation = report["validation"]
    lines += [
        f"  questions                : {validation['questions']}",
        f"  références utilisables   : {validation['references_utilisables']}",
        f"  structure valide         : {'oui' if validation['valide'] else 'NON'}",
    ]
    if validation["erreurs"]:
        lines += ["", "  Erreurs (empêchent une mesure correcte)"]
        for message in validation["erreurs"][:15]:
            lines.append(f"    · {message}")
        if len(validation["erreurs"]) > 15:
            lines.append(f"    … et {len(validation['erreurs']) - 15} autres")
    if validation["avertissements"]:
        lines += ["", "  Avertissements (portée limitée)"]
        for message in validation["avertissements"][:10]:
            lines.append(f"    · {message}")

    coverage = report["couverture"]
    lines += [
        "",
        "  Couverture (action D03)",
        f"    scénarios présents     : {', '.join(coverage['par_scenario']) or 'aucun'}",
        f"    scénarios absents      : {len(coverage['scenarios_absents'])} sur 11",
        f"    familles de textes     : {', '.join(coverage['par_famille_de_textes']) or 'aucune'}",
        f"    profils                : {', '.join(coverage['par_profil'])}",
        f"    abstentions attendues  : {coverage['cas_d_abstention_attendue']}",
    ]
    if coverage["constats"]:
        lines += ["", "  Ce que le jeu ne permet pas de conclure"]
        for finding in coverage["constats"]:
            lines.append(f"    · {finding}")

    bilingual = report["bilinguisme"]
    lines += [
        "",
        "  Bilinguisme (action D02)",
        f"    questions par langue   : {bilingual['questions_par_langue']}",
        f"    paires complètes       : {len(bilingual['paires_completes'])}",
        f"    non appariées          : {len(bilingual['questions_non_appariees'])}",
    ]
    if bilingual["paires_incoherentes"]:
        lines.append(f"    paires incohérentes    : {len(bilingual['paires_incoherentes'])}")
    lines.append(f"    → {bilingual['note']}")

    leakage = report["fuites"]
    lines += [
        "",
        "  Fuites entre partitions (action D05)",
        f"    partitions propres     : {'oui' if leakage['propre'] else 'NON'}",
    ]
    if leakage["familles_partagees"]:
        lines.append(f"    familles partagées     : {', '.join(leakage['familles_partagees'])}")
    if leakage["passages_partages_total"]:
        lines.append(f"    passages partagés      : {leakage['passages_partages_total']}")

    agreement = report["accord_inter_annotateurs"]
    lines += [
        "",
        "  Accord inter-annotateurs (action D01)",
        f"    questions doublement annotées : {agreement['questions_doublement_annotees']}",
        f"    κ                             : "
        f"{agreement.get('value') if agreement.get('value') is not None else 'NA — ' + str(agreement.get('na_reason'))}",
    ]
    return "\n".join(lines)


def command_diagnose(args: argparse.Namespace) -> int:
    path = _resolve(args.input)
    metadata, queries = load_dataset(path)
    report = diagnose(metadata, queries)
    report["dataset"] = str(path)
    print(render_diagnosis(report))

    if args.out:
        out_path = _resolve(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        print(f"\n  rapport : {out_path}")
    return 0


def command_migrate(args: argparse.Namespace) -> int:
    path = _resolve(args.input)
    metadata, queries = load_dataset(path)
    migrated = migrate_to_v3(queries)

    metadata = dict(metadata)
    metadata["version"] = "3.0"
    metadata["migrated_from"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    metadata["migration_note"] = (
        "Schéma v3 : scénarios, paires bilingues, partitions, annotations. "
        "Toutes les questions migrées portent le statut « provisoire » : "
        "rédigées par un annotateur unique, elles ne satisfont pas la double "
        "annotation exigée par l'action D01, et sont conservées comme jeu de "
        "régression."
    )

    out_path = _resolve(args.out)
    if out_path.exists() and not args.force:
        print(f"ERREUR : {out_path} existe déjà. Ajouter --force pour écraser.", file=sys.stderr)
        return 1
    save_dataset(out_path, metadata, migrated)
    print(f"  {len(migrated)} questions portées au schéma v3 → {out_path}")
    print("  statut de toutes : provisoire · partition : regression")
    return 0


def command_split(args: argparse.Namespace) -> int:
    path = _resolve(args.input)
    metadata, queries = load_dataset(path)
    result = assign_splits(
        queries, development_ratio=args.development_ratio, seed=args.seed
    )

    print("── Découpage par famille de textes (action D05) ────────────")
    print(f"  partitions : {result['splits']}")
    print(f"  familles en développement : {', '.join(result['familles_developpement']) or 'aucune'}")
    print(f"  familles en test          : {', '.join(result['familles_test']) or 'aucune'}")
    print(f"  questions de régression conservées : {result['questions_regression_conservees']}")
    if result.get("avertissement"):
        print(f"\n  AVERTISSEMENT : {result['avertissement']}")

    verification = check_leakage(queries)
    print(f"\n  contrôle de fuite : {'propre' if verification['propre'] else 'FUITE DÉTECTÉE'}")

    if args.apply:
        save_dataset(path, metadata, queries)
        print(f"\n  partitions écrites dans {path}")
    else:
        print("\n  Rien n'a été écrit. Ajouter --apply pour enregistrer.")
    return 0


def command_leakage(args: argparse.Namespace) -> int:
    path = _resolve(args.input)
    _, queries = load_dataset(path)
    result = check_leakage(queries)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["propre"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Outil de jeu de questions GOV-AI 2.0")
    sub = parser.add_subparsers(dest="command", required=True)

    diag = sub.add_parser("diagnose", help="Ce que le jeu permet et ne permet pas de conclure")
    diag.add_argument("--in", dest="input", default=DEFAULT_DATASET)
    diag.add_argument("--out", default=None, help="Écrire le rapport JSON")
    diag.set_defaults(func=command_diagnose)

    migrate = sub.add_parser("migrate", help="Porter un jeu v2 au schéma v3")
    migrate.add_argument("--in", dest="input", default=DEFAULT_DATASET)
    migrate.add_argument("--out", default="eval/datasets/qa_v3.json")
    migrate.add_argument("--force", action="store_true")
    migrate.set_defaults(func=command_migrate)

    split = sub.add_parser("split", help="Partitionner sans fuite, par famille de textes")
    split.add_argument("--in", dest="input", default="eval/datasets/qa_v3.json")
    split.add_argument("--development-ratio", type=float, default=0.5)
    split.add_argument("--seed", type=int, default=20261122)
    split.add_argument("--apply", action="store_true")
    split.set_defaults(func=command_split)

    leakage = sub.add_parser("leakage", help="Vérifier l'absence de fuite")
    leakage.add_argument("--in", dest="input", default="eval/datasets/qa_v3.json")
    leakage.set_defaults(func=command_leakage)

    return parser.parse_args()


def main() -> int:
    _force_utf8_stdout()
    args = parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
