"""
GOV-AI 2.0 — F04 · Recalcul des métriques à partir des traces seules.

Rejoue toutes les métriques publiables sans toucher au système : ni Milvus, ni
Elasticsearch, ni Ollama, ni le réseau. Seuls un fichier de traces et le jeu
annoté sont lus.

    python scripts/bench/recompute_from_traces.py storage/traces/traces_20261122_pid1.jsonl
    python scripts/bench/recompute_from_traces.py storage/traces/*.jsonl --out eval/reports

Registre d'actions : F04, dont la validation est exactement ce que fait ce
script — « recalculer toutes les métriques à partir des traces seules ».

## Ce que le recalcul prouve, et ce qu'il ne prouve pas

Il prouve que la trace est complète : si une métriqué publiée ne peut pas être
reconstituée ici, c'est qu'elle dépend d'une information absente de la trace, et
la trace doit être corrigée — pas la métrique recalculée autrement.

Il ne valide pas les métriques elles-mêmes. Le `faithfulness` recalculé reste la
mesure par bigrammes que l'audit critique (action G01) ; le reproduire à
l'identique montre seulement que la trace suffit à le reproduire. Les colonnes
de ce rapport portent donc le nom de ce qu'elles mesurent vraiment —
`recouvrement_bigrammes` et non `fidélité`.

## Pourquoi les latences ne sont pas remoyennées naïvement

Les essais froids (modèle chargé pendant la requête) et chauds sont séparés
d'après le compteur `load_duration` d'Ollama, conservé dans la trace. Les
mélanger produit une médiane qui ne décrit aucune des deux situations. Les
requêtes en échec sont comptées à part : leur durée est réelle mais n'est pas
une latence de réponse.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.evaluation.generation_metrics import (  # noqa: E402
    citation_source_match,
    context_bigram_overlap,
    keyword_recall,
)
from app.services.evaluation.outcome import classify  # noqa: E402
from app.services.evaluation.retrieval_metrics import (  # noqa: E402
    aggregate_retrieval_metrics,
)
from app.services.evaluation.system_metrics import compute_latency_stats  # noqa: E402


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def load_traces(patterns: list[str]) -> list[dict[str, Any]]:
    """
    Charge les traces, en signalant les lignes illisibles sans s'arrêter.

    Une campagne interrompue laisse une dernière ligne tronquée : la perdre est
    normal, perdre les 99 précédentes ne l'est pas.
    """
    traces: list[dict[str, Any]] = []
    skipped = 0
    for pattern in patterns:
        matches = [Path(p) for p in glob.glob(pattern)] or [Path(pattern)]
        for path in matches:
            if not path.exists():
                print(f"AVERTISSEMENT : fichier introuvable : {path}", file=sys.stderr)
                continue
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        trace = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        print(f"AVERTISSEMENT : ligne illisible {path}:{line_number}",
                              file=sys.stderr)
                        continue
                    trace["_source_file"] = str(path)
                    traces.append(trace)
    if skipped:
        print(f"AVERTISSEMENT : {skipped} ligne(s) ignorée(s).", file=sys.stderr)
    return traces


def load_gold(dataset_path: Path) -> dict[str, dict[str, Any]]:
    """Jeu annoté indexé par le texte exact de la question."""
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    queries = data["queries"] if isinstance(data, dict) else data
    return {item["query"]: item for item in queries if item.get("query")}


def _match_gold(trace: dict[str, Any], gold: dict[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    """
    Associe une trace à sa question annotée.

    L'appariement se fait sur le texte de la question, pas sur un identifiant :
    la trace enregistre ce que l'usager a réellement envoyé, et c'est le seul
    lien dont on soit sûr. Une question reformulée n'est pas appariée, ce qui
    est préférable à un appariement approximatif qui attribuerait le gold d'une
    question à une autre.
    """
    return gold.get((trace.get("request") or {}).get("query", ""))


def recompute(traces: list[dict[str, Any]], gold: dict[str, dict[str, Any]],
              k_values: list[int]) -> dict[str, Any]:
    retrieval_inputs: list[dict[str, Any]] = []
    per_query: list[dict[str, Any]] = []

    cold_latencies: list[float] = []
    warm_latencies: list[float] = []
    failed_durations: list[float] = []
    ttfts: list[float] = []
    stage_totals: dict[str, list[float]] = {}
    unmatched: list[str] = []

    module_counts: Counter[str] = Counter()
    truncated = 0
    rrf_fallbacks = 0
    abstentions = 0

    for trace in traces:
        timing = trace.get("timing") or {}
        attributes = timing.get("attributes") or {}
        modules = trace.get("modules") or {}
        generation = trace.get("generation") or {}
        retrieval = trace.get("retrieval") or {}
        ranking = retrieval.get("ranking") or []

        failed = bool(attributes.get("pipeline_error") or attributes.get("generation_error"))
        total_ms = timing.get("total_ms")

        if total_ms is not None:
            if failed:
                failed_durations.append(total_ms)
            elif attributes.get("ollama_essai_froid"):
                cold_latencies.append(total_ms)
            else:
                warm_latencies.append(total_ms)

        ttft = timing.get("time_to_first_token_ms")
        if ttft is not None:
            ttfts.append(ttft)

        for name, value in (timing.get("durations_by_stage_ms") or {}).items():
            stage_totals.setdefault(name, []).append(value)

        reranker = modules.get("reranker") or {}
        if reranker.get("statut") == "repli_rrf":
            rrf_fallbacks += 1
        for name, block in modules.items():
            if isinstance(block, dict) and block.get("statut"):
                module_counts[f"{name}:{block['statut']}"] += 1
        if attributes.get("ollama_reponse_tronquee"):
            truncated += 1
        if attributes.get("abstention"):
            abstentions += 1

        item = _match_gold(trace, gold)
        if item is None:
            unmatched.append((trace.get("request") or {}).get("query", "")[:70])
            continue

        relevant = set(item.get("relevant_chunk_ids") or [])
        retrieved_ids = [entry.get("chunk_id") for entry in ranking if entry.get("chunk_id")]
        retrieval_inputs.append({"retrieved_ids": retrieved_ids, "relevant_ids": relevant})

        answer = generation.get("answer") or ""
        contexts = [entry.get("content") or "" for entry in ranking]
        sources = [entry.get("source") or "" for entry in ranking]
        context_available = any(contexts)

        record: dict[str, Any] = {
            "id": item.get("id"),
            "language": item.get("language"),
            "query": item.get("query"),
            "trace_id": trace.get("trace_id"),
            "premier_rang_pertinent": _first_relevant_rank(retrieved_ids, relevant),
            "articles_renvoyes": [entry.get("article_ref") for entry in ranking[:5]],
            "articles_attendus": item.get("relevant_articles", []),
            "citations": generation.get("citation_count"),
            "articles_cites": [c.get("article") for c in (generation.get("citations") or [])],
            "total_ms": total_ms,
            "ttft_ms": ttft,
            "essai_froid": attributes.get("ollama_essai_froid"),
            "tokens_par_seconde": attributes.get("ollama_tokens_par_seconde"),
            "reranker": reranker.get("statut"),
            "echec": failed,
            "reponse_tronquee": bool(attributes.get("ollama_reponse_tronquee")),
            # Classement de la réponse, en quatre cas distincts plutôt que le
            # binaire « refus / non refus » du runner actuel (action G03) :
            # un échec technique n'est pas une abstention, et une réponse sans
            # citation n'est pas un refus.
            "classement_reponse": _classify_answer(trace),
        }

        if answer:
            # Chaque grandeur porte son dénominateur, et « NA » reste distinct
            # de zéro (action P03). Les noms disent ce qui est mesuré : un
            # recouvrement de bigrammes, non une fidélité au droit (action G01).
            record["rappel_mots_cles"] = keyword_recall(
                answer, item.get("gold_answer_keywords") or []
            ).to_dict()
            record["recouvrement_bigrammes"] = context_bigram_overlap(
                answer, contexts if context_available else []
            ).to_dict()
            record["correspondance_nom_source"] = citation_source_match(
                answer, sources
            ).to_dict()
        per_query.append(record)

    retrieval_metrics = aggregate_retrieval_metrics(retrieval_inputs, k_values)

    return {
        "kind": "govai2.recompute.report",
        "schema_version": 1,
        "recomputed_at": datetime.now(timezone.utc).isoformat(),
        "source": "traces seules — aucun service interrogé",
        "trace_count": len(traces),
        "matched_count": len(per_query),
        "unmatched_queries": unmatched,
        "manifest_fingerprints": sorted({
            trace.get("manifest_fingerprint") for trace in traces
            if trace.get("manifest_fingerprint")
        }),
        "retrieval": retrieval_metrics.to_dict(),
        "latences": {
            "essais_chauds": compute_latency_stats(warm_latencies).to_dict() if warm_latencies else None,
            "essais_froids": compute_latency_stats(cold_latencies).to_dict() if cold_latencies else None,
            "echecs": {
                "count": len(failed_durations),
                "duree_mediane_ms": round(statistics.median(failed_durations), 1) if failed_durations else None,
            },
            "ttft": compute_latency_stats(ttfts).to_dict() if ttfts else None,
            "note": (
                "Essais froids et chauds séparés d'après le compteur load_duration "
                "d'Ollama. Les échecs ne sont pas comptés comme latences de réponse."
            ),
        },
        "etapes_ms": {
            name: {
                "count": len(values),
                "mediane": round(statistics.median(values), 2),
                "moyenne": round(statistics.fmean(values), 2),
                "max": round(max(values), 2),
            }
            for name, values in sorted(stage_totals.items())
        },
        "modules": dict(module_counts),
        "anomalies": {
            "replis_rrf_comptes_comme_B3": rrf_fallbacks,
            "reponses_tronquees_a_num_predict": truncated,
            "abstentions": abstentions,
            "traces_sans_gold": len(unmatched),
        },
        "per_query": per_query,
    }


def _first_relevant_rank(ranked: list[str], relevant: set[str]) -> Optional[int]:
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return rank
    return None


def _classify_answer(trace: dict[str, Any]) -> str:
    """
    Classe le résultat d'une requête (action G03).

    Délègue à `app.services.evaluation.outcome.classify`, décision prise à un
    seul endroit : le runner d'évaluation et ce recalcul doivent produire la
    même catégorie pour la même requête, sans quoi comparer un rapport en ligne
    à un recalcul hors ligne n'aurait aucun sens.
    """
    timing = trace.get("timing") or {}
    attributes = timing.get("attributes") or {}
    generation = trace.get("generation") or {}
    retrieval = trace.get("retrieval") or {}

    return classify(
        error=attributes.get("pipeline_error") or attributes.get("generation_error"),
        safety_flags=generation.get("response_safety_flags") or [],
        retrieved_count=retrieval.get("returned_count") or 0,
        citation_count=generation.get("citation_count") or 0,
        answer=generation.get("answer") or "",
        abstained=bool(attributes.get("abstention")),
    ).value


def render_summary(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "── Recalcul depuis les traces ──────────────────────────────",
        f"  traces lues        : {report['trace_count']}",
        f"  appariées au gold  : {report['matched_count']}",
    ]
    if report["unmatched_queries"]:
        lines.append(f"  NON appariées      : {len(report['unmatched_queries'])} "
                     "(question absente du jeu annoté)")
    fingerprints = report["manifest_fingerprints"]
    if len(fingerprints) > 1:
        lines.append(f"  ATTENTION : {len(fingerprints)} empreintes de manifeste différentes — "
                     "ces traces ne proviennent pas des mêmes conditions")
    elif fingerprints:
        lines.append(f"  manifeste          : {fingerprints[0][:16]}")

    retrieval = report["retrieval"]
    if report["matched_count"]:
        lines += [
            "",
            "  Recherche",
            f"    MRR      = {retrieval['mrr']}",
            "    " + "  ".join(f"HR@{k}={v}" for k, v in sorted(retrieval["hit_rate_at_k"].items())),
            "    " + "  ".join(f"nDCG@{k}={v}" for k, v in sorted(retrieval["ndcg_at_k"].items())),
        ]

    latencies = report["latences"]
    lines += ["", "  Latences"]
    for key, label in (("essais_chauds", "chauds"), ("essais_froids", "froids")):
        block = latencies.get(key)
        if block:
            lines.append(f"    {label:<8} n={block['count']:<3} p50={block['p50_ms']:.0f} ms  "
                         f"p95={block['p95_ms']:.0f} ms")
        else:
            lines.append(f"    {label:<8} aucun")
    if latencies["echecs"]["count"]:
        lines.append(f"    échecs   n={latencies['echecs']['count']} "
                     f"(médiane {latencies['echecs']['duree_mediane_ms']:.0f} ms, hors latence de réponse)")
    if latencies.get("ttft"):
        lines.append(f"    TTFT     n={latencies['ttft']['count']:<3} "
                     f"p50={latencies['ttft']['p50_ms']:.0f} ms")

    if report["etapes_ms"]:
        lines += ["", "  Étapes (médiane sur les traces)"]
        ordered = sorted(report["etapes_ms"].items(), key=lambda kv: -kv[1]["mediane"])
        for name, stats in ordered[:14]:
            lines.append(f"    {name:<30} {stats['mediane']:>10.1f} ms  (n={stats['count']})")

    classification = Counter(
        record["classement_reponse"] for record in report["per_query"]
        if record.get("classement_reponse")
    )
    if classification:
        lines += ["", "  Classement des réponses (action G03)"]
        for label, count in classification.most_common():
            lines.append(f"    {label:<34} {count}")

    anomalies = report["anomalies"]
    flagged = {key: value for key, value in anomalies.items() if value}
    if flagged:
        lines += ["", "  Anomalies"]
        for key, value in flagged.items():
            lines.append(f"    {key:<36} {value}")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F04 — Recalcul des métriques depuis les traces seules"
    )
    parser.add_argument("traces", nargs="+", help="Fichiers .jsonl de traces (motifs acceptés)")
    parser.add_argument(
        "--dataset", default="eval/datasets/qa_bilingual_annotated.json",
        help="Jeu annoté fournissant le gold",
    )
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--out", default="eval/reports", help="Dossier du rapport JSON")
    parser.add_argument("--no-write", action="store_true", help="Afficher sans écrire de rapport")
    return parser.parse_args()


def main() -> int:
    _force_utf8_stdout()
    args = parse_args()

    traces = load_traces(args.traces)
    if not traces:
        print("ERREUR : aucune trace lue.", file=sys.stderr)
        return 1

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    if not dataset_path.exists():
        print(f"ERREUR : jeu annoté introuvable : {dataset_path}", file=sys.stderr)
        return 2

    report = recompute(traces, load_gold(dataset_path), args.k)
    report["dataset"] = str(dataset_path)
    print(render_summary(report))

    if not args.no_write:
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"recalcul_traces_{stamp}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
        print(f"\n  rapport : {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
