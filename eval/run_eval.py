"""
GOV-AI 2.0 — Runner d'évaluation (étude ablative B0→B4).

Usage :
    python eval/run_eval.py --baseline B4
    python eval/run_eval.py --baseline B0 B1 B2 B3      # recherche seule, rapide
    python eval/run_eval.py --baseline all              # B0 à B4, puis tableau comparatif

B0 à B3 ne génèrent aucune réponse : quelques secondes par question. B4 passe par
le système complet, soit plusieurs minutes par question sur le matériel actuel.
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

ALL = ["B0", "B1", "B2", "B3", "B4"]


def _fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "n/d"


def _prop(block: dict | None) -> str:
    """
    Affiche une proportion avec son dénominateur, et « NA » quand elle n'en a pas.

    Un « 0.0000 » et un « NA » se lisent de la même façon dans un tableau s'ils
    sont rendus pareil ; la distinction est précisément ce que le lot L1
    introduit (action P03).
    """
    if not block:
        return "non calculé"
    if block.get("na") or block.get("value") is None:
        return f"NA ({block.get('na_reason', 'dénominateur vide')})"
    return f"{block['value']:.4f}  [{block['numerator']}/{block['denominator']} {block.get('unit', '')}]".rstrip()


def _print_generation(gen: dict) -> None:
    """Rend les métriques de génération en séparant proxies et grandeurs annotées."""
    proxies = gen.get("proxies_lexicaux") or {}
    annotated = gen.get("grandeurs_annotees") or {}
    symmetry = gen.get("symetrie_bilingue") or {}
    issues = gen.get("issues") or {}

    print("  Génération — indicateurs lexicaux (non probants)")
    for key, label in (
        ("keyword_recall", "Rappel des mots-clés attendus"),
        ("context_bigram_overlap", "Recouvrement de bigrammes"),
        ("citation_source_match", "Correspondance nom de source"),
    ):
        block = proxies.get(key) or {}
        print(f"    {label:<32} {_prop(block.get('macro'))}")
        # La micro accompagne la macro : son dénominateur est l'unité réelle
        # (phrases, citations, mots-clés), là où celui de la macro compte des
        # réponses. « 4/5 phrases » se lit mieux que « 0.8/1 réponse ».
        micro = block.get("micro") or {}
        if micro.get("value") is not None:
            print(f"    {'  dont micro':<32} {_prop(micro)}")

    print("  Génération — grandeurs annotées")
    for key, label in (
        ("groundedness", "Groundedness (G)"),
        ("exactitude", "Exactitude"),
        ("completude", "Complétude"),
        ("couverture_citations", "Couverture des citations"),
    ):
        block = annotated.get(key) or {}
        print(f"    {label:<32} {_prop(block.get('macro'))}")

    print("  Symétrie bilingue")
    print(f"    {'ISB sur groundedness':<32} {_prop(symmetry.get('isb_sur_groundedness'))}")
    print(f"    {'ISB sur recouvrement':<32} {_prop(symmetry.get('isb_sur_recouvrement'))}")

    if issues.get("counts"):
        print("  Issues des requêtes (catégories disjointes)")
        labels = issues.get("labels") or {}
        for name, count in issues["counts"].items():
            if count:
                print(f"    {count:>3}  {labels.get(name, name)}")


def _print_report(data: dict, k_values: list[int]) -> None:
    print(f"\n=== {data['baseline_id']} — {data['baseline_description']} ===")
    print(f"  {data['num_queries']} questions · mode {data['mode']}")

    ret = data["retrieval"]
    print("  Récupération")
    print("    " + "  ".join(f"HR@{k}={_fmt(ret['hit_rate_at_k'].get(k))}" for k in k_values))
    print("    " + "  ".join(f"nDCG@{k}={_fmt(ret['ndcg_at_k'].get(k))}" for k in k_values))
    print(f"    MRR={_fmt(ret['mrr'])}")

    gen = data.get("generation")
    if gen:
        _print_generation(gen)

    system = data["system"]
    latency = system.get("end_to_end") or system.get("retrieval")
    label = "bout en bout" if "end_to_end" in system else "recherche"
    print(f"  Latence ({label}) : p50={latency['p50_ms']:.0f} ms  p95={latency['p95_ms']:.0f} ms"
          f"  · taux d'erreur={_fmt(system['error_rate'])}")

    for constraint, met in data["constraints_met"].items():
        # `None` : la contrainte n'est pas évaluable en l'état. Afficher « ✗ »
        # laisserait croire à un échec mesuré, « ✓ » à un succès.
        mark = "?" if met is None else ("✓" if met else "✗")
        suffix = "  (non évaluable : annotation requise)" if met is None else ""
        print(f"    {mark} {constraint}{suffix}")


async def run(baselines: list[str], dataset_path: str, k_values: list[int]) -> None:
    from app.services.evaluation.evaluation_service import EvaluationService

    svc = EvaluationService()
    reports = []
    for baseline_id in baselines:
        try:
            report = await svc.run_evaluation(
                dataset_path=dataset_path, baseline_id=baseline_id, k_values=k_values,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERREUR : {exc}")
            sys.exit(1)
        reports.append(report)
        _print_report(report.to_dict(), k_values)

    if len(reports) > 1:
        path = svc.save_ablation_summary(reports)
        print(f"\nTableau comparatif : {path}")
    print("Rapports individuels : eval/reports/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GOV-AI 2.0 — Évaluation")
    parser.add_argument(
        "--baseline", nargs="+", default=["B4"], choices=ALL + ["all"],
        help="Baseline(s) à évaluer, ou « all »",
    )
    parser.add_argument(
        "--dataset", default="eval/datasets/qa_bilingual_annotated.json",
        help="Chemin vers le jeu annoté",
    )
    parser.add_argument(
        "--k", nargs="+", type=int, default=[1, 3, 5, 10],
        help="Valeurs de k pour les métriques",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    selected = ALL if "all" in args.baseline else args.baseline
    asyncio.run(run(selected, args.dataset, args.k))
