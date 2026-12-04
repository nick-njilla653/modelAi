"""
GOV-AI 2.0 — réparation des index depuis la source de vérité.

Registre d'actions : **I02** (reprise et réconciliation, volet « reconstruction
des index à partir de la source de vérité »). Fait suite à
`reconcile_stores.py`, qui constate sans rien changer.

## Deux réparations, qui ne vont pas dans le même sens

**purge** — un orphelin est détenu par un index et ignoré de PostgreSQL. Il est
retrouvable alors que son texte n'a plus de source : BM25 ou la recherche dense
le remontent, il est fusionné, cité, et personne ne peut le relire. Une
suppression par document ne l'atteint pas, puisque son document n'existe plus —
c'est exactement ce qui a laissé quatre entrées interrogeables du 31 août au
4 décembre 2026. La purge les supprime nommément.

**réindexation** — un chunk manquant est connu de PostgreSQL et absent d'un
index. Son texte existe, et la recherche le rate sans le dire. Le vecteur est
recalculé depuis le texte conservé, et l'entrée réécrite.

## La détection n'est pas réimplémentée

L'état est lu par `reconcile_stores.reconcile()`, et non par des requêtes
propres à cet outil. Une seconde implémentation de la détection dériverait de
la première, et les deux outils finiraient par ne plus parler du même écart :
c'est le défaut qui a laissé la route de suppression recopier, de travers, une
requête que le client Elasticsearch contenait déjà juste.

## Rien n'est modifié sans `--apply`

Sans ce drapeau, l'outil annonce ce qu'il ferait. Même convention que le
classement du corpus : la simulation est le défaut, parce que la réparation
supprime et réécrit.

## Usage

    python scripts/ingest/repair_stores.py                      # simulation
    python scripts/ingest/repair_stores.py --purge-orphans --apply
    python scripts/ingest/repair_stores.py --reindex-missing --apply
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ingest.reconcile_stores import _close as close_connections  # noqa: E402
from scripts.ingest.reconcile_stores import reconcile  # noqa: E402


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


# ── Purge des orphelins ───────────────────────────────────────────────────────

async def purge_orphans(
    orphans_by_store: dict[str, list[str]], apply: bool
) -> list[dict[str, Any]]:
    """
    Supprime nommément les entrées qu'aucune ligne de PostgreSQL ne soutient.

    Les identifiants non conformes sont écartés et rapportés plutôt que
    transmis : un orphelin peut porter une clé qui n'est pas un UUID — c'est
    même un signe qu'il n'est pas venu du chemin d'ingestion — et l'outil ne
    doit pas échouer en bloc à cause de lui.
    """
    results: list[dict[str, Any]] = []

    for store, identifiers in orphans_by_store.items():
        if not identifiers:
            continue
        valid = [i for i in identifiers if not i.startswith("_id:")]
        rejected = [i for i in identifiers if i.startswith("_id:")]
        entry: dict[str, Any] = {
            "stockage": store,
            "orphelins": len(identifiers),
            "traitables": len(valid),
            "ecartes": rejected[:10],
            "supprimes": 0 if apply else None,
            "simule": not apply,
        }
        if apply and valid:
            try:
                if store == "milvus":
                    from app.storage.milvus_client import delete_by_chunk_ids

                    entry["supprimes"] = delete_by_chunk_ids(valid)
                elif store == "elasticsearch":
                    from app.storage.elasticsearch_client import delete_by_chunk_ids

                    entry["supprimes"] = await delete_by_chunk_ids(valid)
                else:
                    # Le graphe ne se purge pas par identifiant de chunk : ses
                    # nœuds ont leur propre espace de clés. Le dire plutôt que
                    # de laisser croire à une purge silencieuse.
                    entry["supprimes"] = None
                    entry["motif"] = "purge par identifiant non applicable au graphe"
            except Exception as exc:  # noqa: BLE001
                entry["erreur"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)

    return results


# ── Réindexation des manquants ────────────────────────────────────────────────

async def reindex_missing(
    missing_by_store: dict[str, list[str]], apply: bool, batch: int = 64
) -> list[dict[str, Any]]:
    """
    Réécrit dans les index les chunks que PostgreSQL connaît et qu'ils ignorent.

    Le texte vient de PostgreSQL, et le vecteur en est recalculé : c'est le
    sens de « reconstruction depuis la source de vérité ». Reprendre le vecteur
    d'un autre index supposerait que cet index est juste, ce que l'on est
    précisément en train de vérifier.
    """
    targets = {
        store: ids
        for store, ids in missing_by_store.items()
        if ids and store in {"milvus", "elasticsearch"}
    }
    if not targets:
        return []

    to_fetch = sorted({i for ids in targets.values() for i in ids})
    results: list[dict[str, Any]] = [
        {
            "stockage": store,
            "manquants": len(ids),
            "reecrits": 0 if apply else None,
            "simule": not apply,
        }
        for store, ids in targets.items()
    ]
    if not apply:
        return results

    from sqlalchemy import text as sql_text

    from app.services.embedding.embedding_service import get_embedding_service
    from app.storage.elasticsearch_client import bulk_index_chunks
    from app.storage.milvus_client import insert_chunks
    from app.storage.postgres_client import get_session_factory

    embedding_service = get_embedding_service()
    factory = get_session_factory()
    by_store = {entry["stockage"]: entry for entry in results}

    for start in range(0, len(to_fetch), batch):
        slice_ids = to_fetch[start : start + batch]
        async with factory() as session:
            rows = (
                await session.execute(
                    sql_text(
                        "select c.id, c.doc_id, c.content, c.chunk_index, c.page, "
                        "c.language, coalesce(c.article_ref, '') as article_ref, "
                        "coalesce(d.source, '') as source, "
                        "coalesce(d.doc_type, '') as doc_type, "
                        "coalesce(d.institution, '') as institution, "
                        "coalesce(d.jurisdiction, '') as jurisdiction "
                        "from chunks c join documents d on d.id = c.doc_id "
                        "where c.id = any(:ids)"
                    ).bindparams(ids=slice_ids)
                )
            ).mappings().all()
        if not rows:
            continue

        contents = [row["content"] for row in rows]
        embeddings = await embedding_service.embed_texts(contents)

        for store, entry in by_store.items():
            wanted = set(targets[store])
            selected = [
                (index, row) for index, row in enumerate(rows) if row["id"] in wanted
            ]
            if not selected:
                continue
            try:
                if store == "milvus":
                    inserted = insert_chunks(
                        chunk_ids=[row["id"] for _, row in selected],
                        doc_ids=[row["doc_id"] for _, row in selected],
                        contents=[row["content"] for _, row in selected],
                        sources=[row["source"] for _, row in selected],
                        languages=[row["language"] for _, row in selected],
                        pages=[row["page"] or 0 for _, row in selected],
                        chunk_indexes=[row["chunk_index"] for _, row in selected],
                        doc_types=[row["doc_type"] for _, row in selected],
                        institutions=[row["institution"] for _, row in selected],
                        jurisdictions=[row["jurisdiction"] for _, row in selected],
                        article_refs=[row["article_ref"][:64] for _, row in selected],
                        embeddings=[embeddings[index] for index, _ in selected],
                    )
                    entry["reecrits"] += len(inserted or [])
                else:
                    entry["reecrits"] += await bulk_index_chunks([
                        {
                            "chunk_id": row["id"],
                            "doc_id": row["doc_id"],
                            "content": row["content"],
                            "source": row["source"],
                            "language": row["language"],
                            "page": row["page"] or 0,
                            "chunk_index": row["chunk_index"],
                            "doc_type": row["doc_type"],
                            "institution": row["institution"],
                            "jurisdiction": row["jurisdiction"],
                            "article_ref": row["article_ref"][:64],
                        }
                        for _, row in selected
                    ])
            except Exception as exc:  # noqa: BLE001
                entry["erreur"] = f"{type(exc).__name__}: {exc}"

    return results


# ── Attendre que les écritures soient visibles ────────────────────────────────

async def settle_indexes() -> None:
    """
    Rend visibles les écritures avant de revérifier l'état.

    Elasticsearch n'expose une écriture qu'après rafraîchissement — une seconde
    par défaut. Le contrôle qui suivait immédiatement la réparation lisait donc
    l'état d'avant, et annonçait « non conforme » alors que la purge et la
    réindexation venaient de réussir : une réconciliation lancée à part, un
    instant plus tard, rendait un verdict conforme.

    Un outil dont la vérification se contredit d'un instant à l'autre ne sert à
    rien : il ferait relancer une réparation déjà faite, ou conclure à une
    panne inexistante. L'attente est donc explicite, et non laissée au hasard
    du temps d'exécution.

    Milvus n'a pas d'équivalent nécessaire ici : `insert` est visible à la
    lecture par identifiant, et une suppression ne l'est qu'après compaction —
    ce que la réconciliation prend déjà en compte en comparant les ensembles,
    non les totaux.
    """
    try:
        from app.core.config import get_settings
        from app.storage.elasticsearch_client import get_es_client

        await get_es_client().indices.refresh(
            index=get_settings().elasticsearch_index_chunks
        )
    except Exception:  # noqa: BLE001 — l'absence de rafraîchissement n'est pas fatale
        pass


# ── Programme ─────────────────────────────────────────────────────────────────

async def _main() -> int:
    parser = argparse.ArgumentParser(
        description="Réparation des index depuis PostgreSQL (source de vérité)"
    )
    parser.add_argument("--purge-orphans", action="store_true")
    parser.add_argument("--reindex-missing", action="store_true")
    parser.add_argument(
        "--apply", action="store_true",
        help="Exécuter les réparations (sans ce drapeau : simulation)",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if not args.purge_orphans and not args.reindex_missing:
        args.purge_orphans = args.reindex_missing = True

    before = await reconcile()
    comparisons = before["_comparisons"]
    orphans_by_store = {c.store: c.orphans for c in comparisons}
    missing_by_store = {c.store: c.missing for c in comparisons}

    report: dict[str, Any] = {
        "kind": "govai2.ingest.repair",
        "repare_le": datetime.now(timezone.utc).isoformat(),
        "applique": bool(args.apply),
        "etat_avant": {
            "verdict": before["verdict"],
            "stockages": before["stockages"],
        },
        "purges": [],
        "reindexations": [],
    }

    if args.purge_orphans:
        report["purges"] = await purge_orphans(orphans_by_store, args.apply)
    if args.reindex_missing:
        report["reindexations"] = await reindex_missing(missing_by_store, args.apply)

    # Un contrôle après réparation : annoncer une réparation sans revérifier
    # l'état reviendrait à répéter le défaut que tout ce lot corrige.
    after: Optional[dict[str, Any]] = None
    if args.apply:
        await settle_indexes()
        after = await reconcile()
        report["etat_apres"] = {
            "verdict": after["verdict"],
            "stockages": after["stockages"],
        }

    publishable = {k: v for k, v in report.items() if not k.startswith("_")}
    if args.json:
        print(json.dumps(publishable, ensure_ascii=False, indent=2))
    else:
        mode = "RÉPARATION" if args.apply else "SIMULATION"
        print(f"── Réparation des index · {mode} ──")
        print(f"   avant : {before['verdict']}")
        for entry in report["purges"]:
            suffix = (
                f"{entry['supprimes']} supprimés"
                if entry.get("supprimes") is not None
                else entry.get("motif", "à supprimer")
            )
            print(f"   purge {entry['stockage']:<15} {entry['orphelins']:>6} orphelins → {suffix}")
            if entry.get("erreur"):
                print(f"       erreur : {entry['erreur']}")
        for entry in report["reindexations"]:
            suffix = (
                f"{entry['reecrits']} réécrits"
                if entry.get("reecrits") is not None
                else "à réécrire"
            )
            print(f"   réindex {entry['stockage']:<13} {entry['manquants']:>6} manquants → {suffix}")
            if entry.get("erreur"):
                print(f"       erreur : {entry['erreur']}")
        if not report["purges"] and not report["reindexations"]:
            print("   rien à réparer")
        if after is not None:
            print(f"   après : {after['verdict']}")

    if args.out:
        destination = Path(args.out)
        if not destination.is_absolute():
            destination = ROOT / destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(publishable, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n   rapport écrit : {destination}")

    state = after if after is not None else before
    return 0 if state["verdict"]["conforme"] else 1


def main() -> int:
    _force_utf8_stdout()

    async def run() -> int:
        try:
            return await _main()
        finally:
            # Sans cette fermeture, aiohttp signale une session non close en
            # fin de programme : un bruit qui finit par masquer les messages
            # que l'outil est fait pour rendre lisibles.
            await close_connections()

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
