"""
GOV-AI 2.0 — réconciliation des stockages, et contrôle des deux périmètres.

Registre d'actions : **I03** (vérifier les deux périmètres), et socle de mesure
pour **I01** (succès partiels explicites) et **I02** (reprise et réconciliation).

## Pourquoi un outil plutôt qu'un comptage

Un chunk ingéré doit exister dans trois stockages : PostgreSQL (le texte et son
rattachement au document), Milvus (le vecteur dense) et Elasticsearch (l'index
lexical). Les compter séparément donne trois nombres, et trois nombres égaux ne
prouvent rien : deux stockages peuvent détenir des ensembles différents de même
cardinalité. La comparaison se fait donc sur les **identifiants**.

Le relevé qui a motivé cet outil :

    PostgreSQL  1 226 chunks
    Elasticsearch 1 230 documents
    Neo4j         987 articles

L'écart de quatre n'est pas une erreur de comptage : ce sont des entrées que
l'index lexical détient et que la source de vérité ignore. Un chunk orphelin
est retrouvé par BM25, fusionné, cité — et son texte ne peut plus être relu
dans la base. Sans cet outil, le défaut est invisible : les deux nombres ne
sont jamais affichés côte à côte.

## Les deux directions, qui ne demandent pas la même réparation

**manquant** — présent dans PostgreSQL, absent du stockage dérivé. Le chunk
existe mais n'est pas retrouvable : la recherche le rate silencieusement. La
réparation est une réindexation.

**orphelin** — présent dans le stockage dérivé, absent de PostgreSQL. Le chunk
est retrouvable mais son texte n'a plus de source : la réparation est une
purge. Les confondre dans un unique « écart » laisse choisir la mauvaise.

## Les deux périmètres

Le corpus est global : tout utilisateur peut l'interroger, et ses chunks vont
dans les trois stockages. Une pièce jointe à une conversation est privée : ses
chunks restent dans `session_document_chunks`, embedding compris, et sa
recherche se fait en mémoire. Rien ne doit en atteindre l'index global.

Cette séparation est aujourd'hui tenue par la conception — le service des
pièces jointes n'appelle ni Milvus ni Elasticsearch. Elle n'était pas
**vérifiée** : un appel ajouté par distraction la romprait sans qu'aucun test
ne tombe, et la fuite serait d'un genre qu'on ne découvre qu'en lisant la
réponse d'un autre utilisateur. L'outil la contrôle donc par les
identifiants, et une fuite est rapportée à part : ce n'est pas un écart
d'index, c'est un défaut de confidentialité.

## Usage

    python scripts/ingest/reconcile_stores.py            # rapport lisible
    python scripts/ingest/reconcile_stores.py --json      # pour un contrôle
    python scripts/ingest/reconcile_stores.py --details 20

Code de sortie : 0 si les trois stockages concordent et qu'aucune fuite n'est
constatée, 1 sinon. L'outil ne répare rien : il constate.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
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


# ── Résultat ──────────────────────────────────────────────────────────────────

@dataclass
class StoreComparison:
    """Comparaison d'un stockage dérivé avec la source de vérité."""

    store: str
    truth_count: int
    store_count: int
    missing: list[str] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)
    unavailable: Optional[str] = None

    @property
    def coherent(self) -> bool:
        # Un stockage injoignable n'est pas cohérent : il est inconnu. Le
        # déclarer cohérent ferait passer une panne pour un succès.
        return self.unavailable is None and not self.missing and not self.orphans

    def as_dict(self) -> dict[str, Any]:
        return {
            "stockage": self.store,
            "verite": self.truth_count,
            "stockage_effectif": self.store_count,
            "manquants": len(self.missing),
            "orphelins": len(self.orphans),
            "coherent": self.coherent,
            "indisponible": self.unavailable,
            "exemples_manquants": self.missing[:10],
            "exemples_orphelins": self.orphans[:10],
        }


@dataclass
class PerimeterCheck:
    """Contrôle d'étanchéité du périmètre conversationnel."""

    session_chunk_count: int
    leaked_to_milvus: list[str] = field(default_factory=list)
    leaked_to_elasticsearch: list[str] = field(default_factory=list)
    unavailable: Optional[str] = None

    @property
    def sealed(self) -> bool:
        return (
            self.unavailable is None
            and not self.leaked_to_milvus
            and not self.leaked_to_elasticsearch
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunks_de_conversation": self.session_chunk_count,
            "fuite_milvus": len(self.leaked_to_milvus),
            "fuite_elasticsearch": len(self.leaked_to_elasticsearch),
            "etanche": self.sealed,
            "indisponible": self.unavailable,
            "exemples_fuite": (self.leaked_to_milvus + self.leaked_to_elasticsearch)[:10],
        }


def compare_identifiers(
    store: str, truth: set[str], found: set[str], unavailable: Optional[str] = None
) -> StoreComparison:
    """
    Compare deux ensembles d'identifiants.

    Séparée des accès réseau pour être testable sans aucun stockage : c'est la
    règle de décision, et c'est elle qui doit être juste.
    """
    if unavailable is not None:
        return StoreComparison(
            store=store,
            truth_count=len(truth),
            store_count=0,
            unavailable=unavailable,
        )
    return StoreComparison(
        store=store,
        truth_count=len(truth),
        store_count=len(found),
        missing=sorted(truth - found),
        orphans=sorted(found - truth),
    )


def graph_identifiers(
    refs: set[tuple[str, str]]
) -> tuple[set[str], dict[str, set[str]], list[tuple[str, str]]]:
    """
    Traduit les références de PostgreSQL en identifiants de nœuds du graphe.

    `article_number` est appelée telle quelle, et non réimplémentée : sa
    docstring prévient que deux implémentations divergentes produiraient des
    identifiants qui ne se rejoignent pas, et que la traversée retournerait
    vide sans erreur. Une première version de cet outil a commis exactement
    cette faute, en comparant « Section 10 » à « 10 » : elle annonçait 1 185
    articles manquants et 987 orphelins là où les deux stockages parlaient du
    même ensemble sous deux écritures.

    Rend trois choses, parce qu'elles appellent des conclusions différentes :
      — les identifiants attendus dans le graphe ;
      — les collisions : plusieurs références distinctes menant au même nœud
        (« Chapter 1 » et « Section 1 » donnent tous deux « 1 ») ; un passage
        retrouvé sous l'une traverserait alors vers la disposition de l'autre,
        sans erreur visible ;
      — les références sans numéro, qui n'ont pas de nœud par construction :
        continuations « (cont.) » et intitulés non numérotés.
    """
    from app.services.knowledge_graph.graph_builder import article_number

    expected: set[str] = set()
    by_identifier: dict[str, set[str]] = {}
    unnumbered: list[tuple[str, str]] = []

    for doc_id, ref in refs:
        number = article_number(ref)
        if not number:
            unnumbered.append((doc_id, ref))
            continue
        identifier = f"{doc_id}:{number}"
        expected.add(identifier)
        by_identifier.setdefault(identifier, set()).add(ref)

    collisions = {
        identifier: labels
        for identifier, labels in by_identifier.items()
        if len(labels) > 1 and not _meme_disposition_deux_langues(labels)
    }
    return expected, collisions, unnumbered


#: Mots qui désignent une disposition, par langue. Un acte camerounais
#: bilingue porte « Article 10 » en français et « Section 10 » en anglais : ce
#: sont deux écritures de la **même** disposition, et les réunir en un nœud est
#: juste.
_MOTS_DE_DISPOSITION = frozenset({"article", "articles", "section", "sections", "art", "sec"})


def _meme_disposition_deux_langues(labels: set[str]) -> bool:
    """
    Vrai si les libellés ne diffèrent que par le mot qui nomme la disposition.

    Sans ce discernement, l'outil signalait 49 collisions sur un corpus de 25
    documents — toutes des actes bilingues où le même article porte son nom
    français et son nom anglais. Vérifié sur un cas : « Article 10 » et
    « Section 10 » du même texte donnent bien la même disposition, l'une
    étant la traduction de l'autre.

    Noyer les vraies ambiguïtés sous des faux positifs revient à n'en signaler
    aucune : un tableau qui annonce 49 anomalies attendues sera ignoré le jour
    où il en annoncera une vraie.

    Reste signalé : tout le reste, dont un « Chapitre 1 » qui partagerait le
    numéro d'une « Section 1 » — et celui-là est bien une ambiguïté, puisqu'une
    division n'est pas une disposition.
    """
    restes = set()
    for label in labels:
        mots = [m for m in re.split(r"[^0-9a-zA-Z]+", label.lower()) if m]
        restes.add(tuple(m for m in mots if m not in _MOTS_DE_DISPOSITION))
    return len(restes) == 1


def overall_verdict(
    comparisons: list[StoreComparison], perimeter: PerimeterCheck
) -> dict[str, Any]:
    """
    Verdict d'ensemble, avec la raison. Une fuite de périmètre n'est pas un
    écart d'index : elle est signalée pour elle-même, et suffit à faire échouer
    le contrôle même si les trois stockages concordent parfaitement.
    """
    incoherent = [c.store for c in comparisons if not c.coherent]
    reasons: list[str] = []
    if not perimeter.sealed:
        if perimeter.unavailable:
            reasons.append(f"étanchéité non vérifiable ({perimeter.unavailable})")
        else:
            reasons.append("fuite du périmètre conversationnel vers l'index global")
    if incoherent:
        reasons.append("stockages en écart : " + ", ".join(incoherent))
    return {
        "conforme": not reasons,
        "motifs": reasons,
    }


# ── Lectures ──────────────────────────────────────────────────────────────────

async def read_truth() -> dict[str, Any]:
    """Identifiants détenus par la source de vérité (PostgreSQL)."""
    from sqlalchemy import text

    from app.storage.postgres_client import get_session_factory

    factory = get_session_factory()
    async with factory() as session:
        chunk_ids = {
            row[0] for row in (await session.execute(text("select id from chunks"))).all()
        }
        article_refs = {
            (row[0], row[1])
            for row in (
                await session.execute(
                    text(
                        "select doc_id, article_ref from chunks "
                        "where article_ref is not null and article_ref <> ''"
                    )
                )
            ).all()
        }
        session_chunk_ids = {
            row[0]
            for row in (
                await session.execute(text("select id from session_document_chunks"))
            ).all()
        }
        documents = (await session.execute(text("select count(*) from documents"))).scalar()
    return {
        "chunk_ids": chunk_ids,
        "article_refs": article_refs,
        "session_chunk_ids": session_chunk_ids,
        "documents": documents or 0,
    }


def read_milvus_chunk_ids() -> tuple[set[str], Optional[str]]:
    """
    Identifiants détenus par Milvus.

    La collection est parcourue par tranches : `query` impose une limite par
    appel, et demander « tout » rendrait un sous-ensemble silencieusement
    tronqué — qui se lirait comme des milliers de chunks manquants.
    """
    try:
        from app.storage.milvus_client import connect_milvus, ensure_collection

        connect_milvus()
        collection = ensure_collection()
        found: set[str] = set()
        offset = 0
        page = 10_000
        while True:
            rows = collection.query(
                expr="id > 0",
                output_fields=["chunk_id"],
                offset=offset,
                limit=page,
            )
            if not rows:
                break
            found.update(str(row["chunk_id"]) for row in rows)
            if len(rows) < page:
                break
            offset += page
        return found, None
    except Exception as exc:  # noqa: BLE001 — un stockage injoignable est un fait à rapporter
        return set(), f"{type(exc).__name__}: {exc}"


async def read_elasticsearch_ids() -> tuple[set[str], Optional[str]]:
    """Identifiants détenus par Elasticsearch, parcourus par `search_after`."""
    try:
        from app.core.config import get_settings
        from app.storage.elasticsearch_client import get_es_client

        client = get_es_client()
        index = get_settings().elasticsearch_index_chunks
        found: set[str] = set()
        search_after: Optional[list[Any]] = None
        while True:
            # Le tri porte sur le champ `chunk_id`, non sur `_id` : d'abord
            # parce qu'Elasticsearch refuse de trier sur `_id`
            # (« Fielddata access on the _id field is disallowed »), ensuite
            # parce que `chunk_id` est l'identité que l'application écrit —
            # c'est elle qu'il faut comparer, et non la clé interne de l'index.
            body: dict[str, Any] = {
                "size": 5_000,
                "query": {"match_all": {}},
                "sort": [{"chunk_id": "asc"}],
                "_source": ["chunk_id"],
            }
            if search_after is not None:
                body["search_after"] = search_after
            response = await client.search(index=index, body=body)
            hits = response["hits"]["hits"]
            if not hits:
                break
            for hit in hits:
                identifier = (hit.get("_source") or {}).get("chunk_id")
                # Une entrée sans `chunk_id` est signalée sous sa clé interne :
                # elle est orpheline par nature, et la taire la rendrait
                # invisible alors que BM25 la retourne.
                found.add(str(identifier) if identifier else f"_id:{hit['_id']}")
            search_after = hits[-1]["sort"]
        return found, None
    except Exception as exc:  # noqa: BLE001
        return set(), f"{type(exc).__name__}: {exc}"


async def read_graph_article_refs() -> tuple[set[tuple[str, str]], Optional[str]]:
    """Couples (document, numéro d'article) détenus par le graphe."""
    try:
        from app.storage.neo4j_client import run_query

        rows = await run_query(
            "match (a:Article) where a.id contains ':' "
            "return a.id as id, a.number as number"
        )
        refs: set[tuple[str, str]] = set()
        for row in rows:
            identifier = str(row["id"])
            doc_id, _, number = identifier.rpartition(":")
            refs.add((doc_id, str(row.get("number") or number)))
        return refs, None
    except Exception as exc:  # noqa: BLE001
        return set(), f"{type(exc).__name__}: {exc}"


# ── Rapport ───────────────────────────────────────────────────────────────────

async def reconcile() -> dict[str, Any]:
    truth = await read_truth()
    milvus_ids, milvus_error = read_milvus_chunk_ids()
    es_ids, es_error = await read_elasticsearch_ids()
    graph_refs, graph_error = await read_graph_article_refs()

    expected_nodes, collisions, unnumbered = graph_identifiers(truth["article_refs"])
    graph_nodes = {f"{doc}:{number}" for doc, number in graph_refs}

    comparisons = [
        compare_identifiers("milvus", truth["chunk_ids"], milvus_ids, milvus_error),
        compare_identifiers("elasticsearch", truth["chunk_ids"], es_ids, es_error),
        compare_identifiers("neo4j", expected_nodes, graph_nodes, graph_error),
    ]

    session_ids = truth["session_chunk_ids"]
    perimeter = PerimeterCheck(
        session_chunk_count=len(session_ids),
        leaked_to_milvus=sorted(session_ids & milvus_ids),
        leaked_to_elasticsearch=sorted(session_ids & es_ids),
        unavailable=milvus_error or es_error,
    )

    return {
        "kind": "govai2.ingest.reconciliation",
        "mesure_le": datetime.now(timezone.utc).isoformat(),
        "verite": {
            "documents": truth["documents"],
            "chunks": len(truth["chunk_ids"]),
            "articles_references": len(truth["article_refs"]),
            "noeuds_attendus": len(expected_nodes),
        },
        "stockages": [c.as_dict() for c in comparisons],
        "perimetre_conversationnel": perimeter.as_dict(),
        "references_d_articles": {
            "sans_numero": len(unnumbered),
            "exemples_sans_numero": [ref for _, ref in unnumbered[:10]],
            "collisions": len(collisions),
            "exemples_collisions": [
                {"noeud": identifier, "references": sorted(labels)}
                for identifier, labels in sorted(collisions.items())[:10]
            ],
        },
        "verdict": overall_verdict(comparisons, perimeter),
        "_comparisons": comparisons,
        "_perimeter": perimeter,
    }


def print_report(report: dict[str, Any], details: int) -> None:
    truth = report["verite"]
    print("── Réconciliation des stockages ──")
    print(f"   source de vérité : {truth['chunks']} chunks, {truth['documents']} documents")
    print(f"   références d'articles : {truth['articles_references']} libellés distincts, "
          f"{truth['noeuds_attendus']} nœuds attendus dans le graphe")
    print()
    print(f"   {'stockage':<16}{'vérité':>8}{'détenu':>9}{'manquants':>11}{'orphelins':>11}")
    for entry in report["stockages"]:
        if entry["indisponible"]:
            print(f"   {entry['stockage']:<16}{entry['verite']:>8}{'—':>9}"
                  f"{'injoignable':>11}")
            print(f"       {entry['indisponible']}")
            continue
        print(f"   {entry['stockage']:<16}{entry['verite']:>8}{entry['stockage_effectif']:>9}"
              f"{entry['manquants']:>11}{entry['orphelins']:>11}")

    perimeter = report["perimetre_conversationnel"]
    print()
    print("── Périmètre conversationnel ──")
    print(f"   {perimeter['chunks_de_conversation']} chunks de pièces jointes")
    if perimeter["indisponible"]:
        print(f"   étanchéité non vérifiable : {perimeter['indisponible']}")
    elif perimeter["etanche"]:
        print("   aucun n'apparaît dans l'index global")
    else:
        print(f"   FUITE : {perimeter['fuite_milvus']} dans Milvus, "
              f"{perimeter['fuite_elasticsearch']} dans Elasticsearch")

    refs = report["references_d_articles"]
    print()
    print("── Références d'articles ──")
    print(f"   {refs['sans_numero']} sans numéro (aucun nœud par construction) : "
          + ", ".join(refs["exemples_sans_numero"][:4]))
    if refs["collisions"]:
        print(f"   {refs['collisions']} collisions : plusieurs libellés menant au même nœud")
        for exemple in refs["exemples_collisions"][:4]:
            print(f"     {exemple['noeud']} ← " + " / ".join(exemple["references"]))
    else:
        print("   aucune collision de libellés")

    if details:
        for comparison in report["_comparisons"]:
            for label, items in (("manquant", comparison.missing), ("orphelin", comparison.orphans)):
                if not items:
                    continue
                print()
                print(f"── {comparison.store} · {label} ({len(items)}) ──")
                for item in items[:details]:
                    print(f"   {item}")
                if len(items) > details:
                    print(f"   … et {len(items) - details} autres")

    verdict = report["verdict"]
    print()
    if verdict["conforme"]:
        print("── Conforme : stockages concordants, périmètre étanche ──")
    else:
        print("── Non conforme ──")
        for motif in verdict["motifs"]:
            print(f"   - {motif}")


async def _close() -> None:
    from app.storage.elasticsearch_client import close_es_client
    from app.storage.neo4j_client import close_neo4j
    from app.storage.postgres_client import close_postgres

    for closer in (close_es_client, close_neo4j, close_postgres):
        try:
            await closer()
        except Exception:  # noqa: BLE001
            pass
    try:
        from app.storage.milvus_client import disconnect_milvus

        disconnect_milvus()
    except Exception:  # noqa: BLE001
        pass


async def _main() -> int:
    parser = argparse.ArgumentParser(
        description="Réconciliation des stockages et contrôle des deux périmètres"
    )
    parser.add_argument("--json", action="store_true", help="Sortie JSON brute")
    parser.add_argument(
        "--details", type=int, default=0,
        help="Afficher jusqu'à N identifiants par écart constaté",
    )
    parser.add_argument("--out", default=None, help="Écrire le rapport JSON dans ce fichier")
    args = parser.parse_args()

    report = await reconcile()
    try:
        publishable = {k: v for k, v in report.items() if not k.startswith("_")}
        if args.json:
            print(json.dumps(publishable, ensure_ascii=False, indent=2))
        else:
            print_report(report, args.details)
        if args.out:
            destination = Path(args.out)
            if not destination.is_absolute():
                destination = ROOT / destination
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(publishable, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"\n   rapport écrit : {destination}")
        return 0 if report["verdict"]["conforme"] else 1
    finally:
        await _close()


def main() -> int:
    _force_utf8_stdout()
    return asyncio.run(_main())


if __name__ == "__main__":
    raise SystemExit(main())
