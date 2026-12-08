"""
GOV-AI 2.0 — Inventaire du corpus documentaire.

Lit un arbre de PDF, établit l'identité de chaque fichier, détecte les
doublons, et écrit un manifeste traçable accompagné d'un plan de classement.
Ce script ne déplace rien : il décrit et propose. `organize_corpus.py` exécute.

    python scripts/corpus/inventory_corpus.py --source docs/ToChunks
    python scripts/corpus/inventory_corpus.py --source docs/ToChunks --limit 20

Sorties (dans --out, par défaut `metadata/corpus/`) :
    manifest_corpus.json   un enregistrement par fichier source
    manifest_corpus.csv    même contenu, lisible dans un tableur
    rapport_inventaire.md  synthèse : volumétrie, types, domaines, anomalies

Registre d'actions : D04, I03, I04, F01.

Pourquoi un manifeste plutôt qu'un simple classement : une mesure n'est
reproductible que si l'on peut dire, après coup, quels fichiers exacts ont été
indexés. L'empreinte SHA-256 fige cette réponse ; le chemin d'origine conserve
la provenance quand le fichier aura été déplacé.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.corpus.corpus_identity import (  # noqa: E402
    DocumentIdentity,
    identify,
    probe_pdf,
    sha256_file,
    slugify,
)
from scripts.corpus.identity_ledger import IdentityLedger, LEDGER_FILENAME  # noqa: E402
from scripts.corpus.ocr_head import (  # noqa: E402
    IDENTITY_PAGES,
    OcrCache,
    ocr_document,
    probe_from_ocr,
)

#: Dossier de destination par type d'acte. La hiérarchie normative
#: camerounaise est l'axe principal : c'est elle qui décide quel texte
#: l'emporte en cas de contradiction, et le reranker s'en sert déjà
#: (`_compute_metadata_weight`).
TYPE_DIRS = {
    "constitution": "01_constitution",
    "loi_organique": "02_loi_organique",
    "loi": "03_loi",
    "ordonnance": "04_ordonnance",
    "acte_ohada": "05_acte_ohada",
    "convention_internationale": "06_convention",
    "decret": "07_decret",
    "arrete": "08_arrete",
    "circulaire": "09_circulaire",
    "note_de_service": "10_note_de_service",
    "jurisprudence": "11_jurisprudence",
    "guide_procedure": "12_guide_procedure",
    "formulaire": "13_formulaire",
    "autre": "99_autre",
}

QUARANTINE_DUPLICATE = "_quarantaine/doublons"
QUARANTINE_UNREADABLE = "_quarantaine/illisibles"
OCR_PENDING = "_a_ocriser"


def _relevance_rank(identity: DocumentIdentity) -> tuple:
    """
    Ordre de préférence entre deux fichiers de même empreinte ou même acte.

    On garde celui qui apporte le plus : texte extractible d'abord (un scan
    n'est indexable qu'après OCR), puis le plus grand nombre de pages, puis le
    nom le moins bruité — « ... (1).pdf » perd contre l'original.
    """
    noisy = 1 if ("(1)" in identity.filename or identity.filename.rstrip(".pdf").endswith("-1")) else 0
    return (
        0 if identity.needs_ocr else 1,
        1 if identity.readable else 0,
        identity.page_count,
        -noisy,
        -len(identity.filename),
    )


def _act_key(identity: DocumentIdentity) -> Optional[tuple]:
    """
    Clé d'identité d'un acte, indépendante du fichier.

    Deux fichiers portant le même type, le même numéro et la même date sont le
    même acte : le corpus n'en indexe qu'un, les autres sont des copies de
    diffusion. Sans numéro NI date, on s'abstient — regrouper sur le seul
    intitulé confondrait des actes distincts.
    """
    key = identity.act_number_key
    if not key:
        return None
    if identity.act_date:
        return (identity.doc_type, key, identity.act_date)
    return (identity.doc_type, key, identity.page_count)


def _destination(identity: DocumentIdentity, decision: str) -> str:
    if decision == "doublon":
        return f"{QUARANTINE_DUPLICATE}/{identity.sha256[:12]}_{identity.filename}"
    if decision == "illisible":
        return f"{QUARANTINE_UNREADABLE}/{identity.filename}"
    folder = TYPE_DIRS.get(identity.doc_type, TYPE_DIRS["autre"])
    if decision == "a_ocriser":
        return f"{OCR_PENDING}/{folder}/{identity.domain}/{identity.slug}.pdf"
    return f"{folder}/{identity.domain}/{identity.slug}.pdf"


def build_inventory(
    source: Path,
    limit: Optional[int] = None,
    verbose: bool = True,
    ocr: bool = False,
    ocr_cache_dir: Optional[Path] = None,
    ocr_pages: int = IDENTITY_PAGES,
    exclude: Optional[list[str]] = None,
    ledger: Optional[IdentityLedger] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Lit tous les PDF sous `source` et renvoie les enregistrements du manifeste.

    Avec `ocr=True`, les documents sans texte extractible passent par la
    reconnaissance de caractères avant d'être identifiés. C'est l'écart décisif
    pour ce corpus : sans OCR, les scans n'ont que leur nom de fichier pour les
    classer, et 72 des 124 scans isolés tombaient dans « domaine : autre ».
    """
    excluded = exclude or []
    files = sorted(
        p for p in source.rglob("*.pdf")
        if p.is_file() and not _excluded(p.relative_to(source), excluded)
    )
    if limit:
        files = files[:limit]

    cache = OcrCache(ocr_cache_dir) if ocr else None
    identities: list[DocumentIdentity] = []
    ocr_measures: list[dict[str, Any]] = []

    for position, path in enumerate(files, start=1):
        probe = probe_pdf(path)
        used_ocr = False
        # L'empreinte est calculée une fois : elle sert au registre, à
        # l'OCR et à la déduplication.
        digest = sha256_file(path)
        original_name = (
            ledger.remember(digest, path.name) if ledger is not None else None
        )

        if ocr and cache is not None and probe.is_readable and probe.needs_ocr:
            result = ocr_document(path, digest, cache, pages=ocr_pages)
            measure = result.to_dict()
            measure["origin_path"] = str(path.relative_to(source)).replace("\\", "/")
            ocr_measures.append(measure)
            if result.usable:
                probe = probe_from_ocr(
                    result,
                    page_count=probe.page_count,
                    chars_per_page_median=probe.chars_per_page_median,
                )
                used_ocr = True

        if verbose:
            tag = " [OCR]" if used_ocr else (" [OCR inexploitable]" if ocr and probe.needs_ocr else "")
            print(f"[{position}/{len(files)}] {path.relative_to(source)}{tag}", flush=True)

        identities.append(identify(path, source, probe, original_filename=original_name))

    return _decide(identities), _summarize_ocr(ocr_measures)


#: Fichiers que l'inventaire ne lit pas mais doit nommer. Les taire ferait
#: croire le corpus entièrement couvert : trois présentations MINFI de la
#: Conférence annuelle 2025 contiennent des chiffres budgétaires qu'aucun
#: manifeste ne mentionnerait.
_IGNORABLE_NAMES = {"desktop.ini", "thumbs.db", ".ds_store"}


def list_unhandled(source: Path, exclude: Optional[list[str]] = None) -> list[dict[str, Any]]:
    """Recense les fichiers non PDF rencontrés, pour qu'aucun ne disparaisse."""
    unhandled: list[dict[str, Any]] = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() == ".pdf":
            continue
        if path.name.lower() in _IGNORABLE_NAMES:
            continue
        if _excluded(path.relative_to(source), exclude or []):
            continue
        unhandled.append({
            "origin_path": str(path.relative_to(source)).replace("\\", "/"),
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "raison": _unhandled_reason(path.suffix.lower()),
        })
    return unhandled


def _unhandled_reason(extension: str) -> str:
    if extension in {".pptx", ".ppt"}:
        return (
            "présentation : python-pptx n'est pas installé, le contenu n'a pas été lu. "
            "À convertir en PDF ou à ingérer par une chaîne dédiée."
        )
    if extension == ".zip":
        return "archive : à extraire avant inventaire, ou redondante avec les fichiers déjà classés"
    if extension in {".docx", ".doc"}:
        return "document bureautique : lisible par python-docx, non pris en charge par cet inventaire"
    return "format non pris en charge par cet inventaire"


def _summarize_ocr(measures: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Agrège les mesures d'OCR (action I04).

    Les temps n'incluent pas les pages servies par le cache : les mélanger
    ferait baisser le coût par page d'un facteur arbitraire selon le nombre de
    relances du script.
    """
    if not measures:
        return {"documents": 0}

    fresh = [m for m in measures if m["pages_done"] > m["pages_from_cache"]]
    per_page = [m["ms_per_page"] for m in fresh if m["ms_per_page"]]
    confidences = [m["mean_confidence"] for m in measures if m["mean_confidence"] is not None]
    unusable = [m for m in measures if not m["usable"]]

    return {
        "documents": len(measures),
        "documents_exploitables": len(measures) - len(unusable),
        "documents_inexploitables": len(unusable),
        "pages_ocrisees": sum(m["pages_done"] for m in measures),
        "pages_servies_par_cache": sum(m["pages_from_cache"] for m in measures),
        "ms_par_page_median": round(statistics.median(per_page), 1) if per_page else None,
        "ms_par_page_max": round(max(per_page), 1) if per_page else None,
        "confiance_mediane": round(statistics.median(confidences), 1) if confidences else None,
        "confiance_min": min(confidences) if confidences else None,
        "note": (
            "Confiance moyenne rapportée par Tesseract, indicateur "
            "d'exploitabilité. Ce n'est pas un taux d'erreur : CER et WER "
            "exigent une transcription de référence, à établir sur un lot "
            "stratifié (action I04)."
        ),
        "inexploitables": [
            {
                "origin_path": m["origin_path"],
                "chars": m["chars"],
                "mean_confidence": m["mean_confidence"],
                "render_error": m["render_error"],
            }
            for m in unusable[:40]
        ],
        "details": measures,
    }


def _decide(identities: list[DocumentIdentity]) -> list[dict[str, Any]]:
    """
    Attribue à chaque fichier une décision et une destination.

    Décisions possibles :
      retenu      — entre dans le corpus indexable
      a_ocriser   — texte non extractible : à passer à l'OCR avant indexation
      doublon     — même contenu ou même acte qu'un fichier déjà retenu
      illisible   — PDF chiffré, vide ou corrompu
    """
    by_hash: dict[str, list[DocumentIdentity]] = defaultdict(list)
    for identity in identities:
        by_hash[identity.sha256].append(identity)

    # Un seul représentant par empreinte.
    hash_winner: dict[str, DocumentIdentity] = {
        digest: max(group, key=_relevance_rank) for digest, group in by_hash.items()
    }

    # Puis un seul représentant par acte, parmi les représentants d'empreinte.
    by_act: dict[tuple, list[DocumentIdentity]] = defaultdict(list)
    for identity in hash_winner.values():
        key = _act_key(identity)
        if key:
            by_act[key].append(identity)
    act_winner_paths = {
        max(group, key=_relevance_rank).origin_path for group in by_act.values()
    }
    act_grouped_paths = {i.origin_path for group in by_act.values() for i in group}

    used_destinations: set[str] = set()
    records: list[dict[str, Any]] = []

    for identity in identities:
        is_hash_winner = hash_winner[identity.sha256].origin_path == identity.origin_path
        duplicate_reason: Optional[str] = None

        if not is_hash_winner:
            duplicate_reason = (
                f"contenu identique à {hash_winner[identity.sha256].origin_path} (sha256)"
            )
        elif identity.origin_path in act_grouped_paths and identity.origin_path not in act_winner_paths:
            key = _act_key(identity)
            keeper = max(by_act[key], key=_relevance_rank) if key else None
            duplicate_reason = (
                f"même acte que {keeper.origin_path} (type/numéro/date)" if keeper else "même acte"
            )

        if not identity.readable:
            decision = "illisible"
        elif duplicate_reason:
            decision = "doublon"
        elif identity.needs_ocr:
            decision = "a_ocriser"
        else:
            decision = "retenu"

        destination = _destination(identity, decision)
        destination = _deduplicate_destination(destination, identity, used_destinations)
        used_destinations.add(destination)

        record = identity.to_dict()
        record.update({
            "decision": decision,
            "decision_reason": duplicate_reason or (identity.read_error if decision == "illisible" else ""),
            "destination": destination,
            "duplicate_of": hash_winner[identity.sha256].origin_path if not is_hash_winner else None,
            "indexable": decision == "retenu",
        })
        records.append(record)

    return records


def _deduplicate_destination(destination: str, identity: DocumentIdentity, used: set[str]) -> str:
    """Deux actes distincts peuvent produire le même slug : on suffixe l'empreinte."""
    if destination not in used:
        return destination
    path = Path(destination)
    return str(path.with_name(f"{path.stem}--{identity.sha256[:8]}{path.suffix}")).replace("\\", "/")


def _relative_to_root(source: Path) -> Optional[str]:
    try:
        return str(source.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return None


def write_outputs(
    records: list[dict[str, Any]],
    source: Path,
    out_dir: Path,
    ocr_summary: Optional[dict[str, Any]] = None,
    unhandled: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    manifest = {
        "generated_at": generated_at,
        "source_root": str(source).replace("\\", "/"),
        # Chemin relatif à la racine du projet, quand la source y est contenue.
        # Le chemin absolu ci-dessus dépend de l'endroit où l'inventaire a
        # tourné : un inventaire lancé dans le conteneur écrit « /app/docs »,
        # que l'hôte Windows ne peut pas ouvrir. Le classement se fait souvent
        # depuis l'autre côté, et sans cette clé il ne retrouvait aucun fichier.
        "source_root_relative": _relative_to_root(source),
        "tool": "scripts/corpus/inventory_corpus.py",
        "file_count": len(records),
        "summary": summarize(records),
        "ocr": ocr_summary or {"documents": 0},
        "unhandled_files": unhandled or [],
        "documents": records,
    }
    json_path = out_dir / "manifest_corpus.json"
    json_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_path = out_dir / "manifest_corpus.csv"
    columns = [
        "decision", "indexable", "doc_type", "doc_type_source", "domain", "language",
        "identity_from_ocr", "bilingual", "act_number", "act_number_key", "act_date",
        "institution", "ministry_acronym",
        "page_count", "chars_per_page_median", "needs_ocr", "size_bytes", "sha256",
        "origin_path", "destination", "decision_reason", "title",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", delimiter=";")
        writer.writeheader()
        for record in sorted(records, key=lambda r: (r["decision"], r["destination"])):
            writer.writerow(record)

    report_path = out_dir / "rapport_inventaire.md"
    report_path.write_text(
        render_report(records, source, generated_at, ocr_summary, unhandled),
        encoding="utf-8",
    )

    return {"manifest": json_path, "csv": csv_path, "report": report_path}


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    decisions = Counter(r["decision"] for r in records)
    retained = [r for r in records if r["indexable"]]
    return {
        "decisions": dict(decisions),
        "by_type": dict(Counter(r["doc_type"] for r in retained)),
        "by_domain": dict(Counter(r["domain"] for r in retained)),
        "by_language": dict(Counter(r["language"] for r in retained)),
        "pages_retained": sum(r["page_count"] for r in retained),
        "bytes_retained": sum(r["size_bytes"] for r in retained),
        "bytes_total": sum(r["size_bytes"] for r in records),
        "by_type_source": dict(Counter(r["doc_type_source"] for r in retained)),
        "type_from_filename_only": sum(
            1 for r in retained if r["doc_type_source"] in {"nom_fichier", "defaut"}
        ),
        "identity_from_ocr": sum(1 for r in records if r.get("identity_from_ocr")),
        "conflicts": sum(1 for r in records if r["conflicts"]),
    }


def render_report(
    records: list[dict[str, Any]],
    source: Path,
    generated_at: str,
    ocr_summary: Optional[dict[str, Any]] = None,
    unhandled: Optional[list[dict[str, Any]]] = None,
) -> str:
    stats = summarize(records)
    lines: list[str] = [
        "# Inventaire du corpus documentaire",
        "",
        f"- Source : `{str(source).replace(chr(92), '/')}`",
        f"- Établi le : {generated_at}",
        f"- Fichiers lus : {len(records)}",
        f"- Volume total : {stats['bytes_total'] / 2**30:.2f} Gio",
        "",
        "Ce rapport décrit les fichiers ; il ne les déplace pas. Le classement est",
        "exécuté par `scripts/corpus/organize_corpus.py`, qui lit le même manifeste.",
        "",
        "## Décisions",
        "",
        "| Décision | Fichiers | Signification |",
        "| --- | --- | --- |",
    ]
    meanings = {
        "retenu": "texte extractible : indexable en l'état",
        "a_ocriser": "scan présumé : OCR requis avant indexation",
        "doublon": "même contenu ou même acte qu'un fichier retenu",
        "illisible": "PDF chiffré, vide ou corrompu",
    }
    for decision, count in sorted(stats["decisions"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {decision} | {count} | {meanings.get(decision, '')} |")

    lines += [
        "",
        f"Volume retenu pour indexation : {stats['bytes_retained'] / 2**30:.2f} Gio "
        f"sur {stats['pages_retained']} pages.",
        "",
        "## Répartition des fichiers retenus",
        "",
        "### Par type d'acte",
        "",
        "| Type | Fichiers |",
        "| --- | --- |",
    ]
    for key, count in sorted(stats["by_type"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {key} | {count} |")

    lines += ["", "### Par domaine", "", "| Domaine | Fichiers |", "| --- | --- |"]
    for key, count in sorted(stats["by_domain"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {key} | {count} |")

    lines += ["", "### Par langue", "", "| Langue | Fichiers |", "| --- | --- |"]
    for key, count in sorted(stats["by_language"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {key} | {count} |")

    if ocr_summary and ocr_summary.get("documents"):
        lines += [
            "",
            "## Reconnaissance de caractères (action I04)",
            "",
            f"- Documents passés à l'OCR : {ocr_summary['documents']}",
            f"- Dont texte exploitable pour le classement : "
            f"{ocr_summary['documents_exploitables']}",
            f"- Dont inexploitables : {ocr_summary['documents_inexploitables']}",
            f"- Pages reconnues : {ocr_summary['pages_ocrisees']} "
            f"(dont {ocr_summary['pages_servies_par_cache']} servies par le cache)",
        ]
        if ocr_summary.get("ms_par_page_median"):
            lines.append(
                f"- Temps par page : médiane {ocr_summary['ms_par_page_median']:.0f} ms, "
                f"maximum {ocr_summary['ms_par_page_max']:.0f} ms"
            )
        if ocr_summary.get("confiance_mediane") is not None:
            lines.append(
                f"- Confiance Tesseract : médiane {ocr_summary['confiance_mediane']}, "
                f"minimum {ocr_summary['confiance_min']}"
            )
        lines += ["", f"> {ocr_summary['note']}", ""]

        if ocr_summary.get("inexploitables"):
            lines += ["### Scans dont l'OCR n'a rien donné d'exploitable", ""]
            for item in ocr_summary["inexploitables"]:
                detail = item.get("render_error") or (
                    f"{item['chars']} caractères, confiance {item['mean_confidence']}"
                )
                lines.append(f"- `{item['origin_path']}` — {detail}")
            lines.append("")

    if unhandled:
        lines += [
            "",
            "## Fichiers non inventoriés",
            "",
            "Rencontrés dans l'arborescence source, non lus par cet outil. Listés pour",
            "qu'aucun ne disparaisse du périmètre sans décision explicite.",
            "",
            "| Fichier | Taille | Raison |",
            "| --- | --- | --- |",
        ]
        for item in unhandled:
            lines.append(
                f"| `{item['origin_path']}` | {item['size_bytes'] / 2**20:.1f} Mio | "
                f"{item['raison']} |"
            )

    lines += [
        "",
        "## Limites de cet inventaire",
        "",
        f"- {stats['type_from_filename_only']} fichiers retenus sont classés d'après leur nom",
        "  de fichier, faute de texte extractible en tête. Leur type reste à confirmer.",
        f"- {stats['identity_from_ocr']} fichiers sont identifiés depuis un texte reconnu par OCR :",
        "  leur type, numéro et date portent le taux d'erreur de l'OCR et ne valent pas",
        "  une lecture dans un PDF texte.",
        f"- {stats['conflicts']} fichiers présentent un désaccord entre le nom et le contenu ;",
        "  la colonne `conflicts` du manifeste les liste, aucun n'a été arbitré en silence.",
        "- La détection de type, de domaine et de date est lexicale. Elle propose un",
        "  classement exploitable, elle ne vaut pas qualification juridique.",
        "- Les scans n'ont pas été OCRisés ici : leur contenu reste inconnu du manifeste,",
        "  et leur classement ne repose que sur leur nom.",
        "",
        "## Anomalies à traiter",
        "",
    ]

    unreadable = [r for r in records if r["decision"] == "illisible"]
    if unreadable:
        lines += ["### Fichiers illisibles", ""]
        for record in unreadable:
            lines.append(f"- `{record['origin_path']}` — {record['decision_reason']}")
        lines.append("")

    conflicted = [r for r in records if r["conflicts"]]
    if conflicted:
        lines += ["### Désaccords nom / contenu", ""]
        for record in conflicted[:40]:
            lines.append(f"- `{record['origin_path']}` — {'; '.join(record['conflicts'])}")
        if len(conflicted) > 40:
            lines.append(f"- … et {len(conflicted) - 40} autres (voir le manifeste)")
        lines.append("")

    no_date = [r for r in records if r["indexable"] and not r["act_date"]]
    if no_date:
        lines += [
            "### Actes retenus sans date lisible",
            "",
            f"{len(no_date)} fichiers. Aucune date n'a été inventée ; la provenance",
            "temporelle devra être saisie à la main ou retrouvée à la source.",
            "",
        ]
        for record in no_date[:30]:
            lines.append(f"- `{record['origin_path']}`")
        if len(no_date) > 30:
            lines.append(f"- … et {len(no_date) - 30} autres")
        lines.append("")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventaire du corpus documentaire GOV-AI 2.0")
    parser.add_argument("--source", default="docs/ToChunks", help="Arbre de PDF à inventorier")
    parser.add_argument("--out", default="metadata/corpus", help="Dossier des sorties")
    parser.add_argument("--limit", type=int, default=None, help="N'inventorier que N fichiers (mise au point)")
    parser.add_argument("--quiet", action="store_true", help="Ne pas lister les fichiers lus")
    parser.add_argument(
        "--ocr", action="store_true",
        help="Reconnaître le texte des scans pour les classer sur leur contenu (action I04)",
    )
    parser.add_argument(
        "--ocr-pages", type=int, default=IDENTITY_PAGES,
        help=(
            f"Pages reconnues par scan (défaut {IDENTITY_PAGES} : de quoi lire le "
            "préambule). 0 ou moins reconnaît tout le document — nécessaire avant "
            "indexation, inutile pour classer."
        ),
    )
    parser.add_argument(
        "--ocr-cache", default="storage/ocr_cache/corpus_heads",
        help="Cache du texte reconnu, partagé entre exécutions",
    )
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="PREFIXE",
        help=(
            "Sous-arborescence à ignorer, relative à la source (répétable). "
            "Ex. : --exclude presentation --exclude ToChunks"
        ),
    )
    return parser.parse_args()


def _excluded(relative: Path, prefixes: list[str]) -> bool:
    parts = relative.as_posix()
    return any(parts == prefix or parts.startswith(prefix.rstrip("/") + "/") for prefix in prefixes)


def _force_utf8_stdout() -> None:
    """La console Windows est en cp1252 : sans cela, tout accent fait planter l'affichage."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def main() -> int:
    _force_utf8_stdout()
    args = parse_args()
    source = (ROOT / args.source).resolve() if not Path(args.source).is_absolute() else Path(args.source)
    if not source.is_dir():
        print(f"ERREUR : source introuvable : {source}", file=sys.stderr)
        return 1

    out_dir = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    ocr_cache_dir = Path(args.ocr_cache)
    if not ocr_cache_dir.is_absolute():
        ocr_cache_dir = ROOT / ocr_cache_dir

    ledger = IdentityLedger(out_dir / LEDGER_FILENAME)
    records, ocr_summary = build_inventory(
        source,
        limit=args.limit,
        verbose=not args.quiet,
        ocr=args.ocr,
        ocr_cache_dir=ocr_cache_dir,
        ocr_pages=args.ocr_pages,
        exclude=args.exclude,
        ledger=ledger,
    )
    ledger.save()
    if not records:
        print("Aucun PDF trouvé.", file=sys.stderr)
        return 1

    unhandled = list_unhandled(source, args.exclude)
    paths = write_outputs(records, source, out_dir, ocr_summary, unhandled)
    stats = summarize(records)

    print("\n── Inventaire ──────────────────────────────────────────────")
    for decision, count in sorted(stats["decisions"].items(), key=lambda kv: -kv[1]):
        print(f"  {decision:<12} {count:>4}")
    print(f"  {'volume retenu':<12} {stats['bytes_retained'] / 2**30:>4.2f} Gio "
          f"({stats['pages_retained']} pages)")
    if ocr_summary.get("documents"):
        print(f"\n  OCR : {ocr_summary['documents_exploitables']}/{ocr_summary['documents']} "
              f"scans exploitables · {ocr_summary['pages_ocrisees']} pages")
        if ocr_summary.get("ms_par_page_median"):
            print(f"        {ocr_summary['ms_par_page_median']:.0f} ms/page (médiane) · "
                  f"confiance {ocr_summary.get('confiance_mediane')}")
    print(f"  registre d'identité : {len(ledger)} noms d'origine mémorisés")
    if stats.get("by_type_source"):
        print(f"  source du type : {stats['by_type_source']}")
    print(f"\n  manifeste : {paths['manifest']}")
    print(f"  tableur   : {paths['csv']}")
    print(f"  rapport   : {paths['report']}")
    print("\nClassement non appliqué. Pour l'exécuter :")
    print("  python scripts/corpus/organize_corpus.py --dry-run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
