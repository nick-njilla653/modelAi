"""
GOV-AI 2.0 — indicateurs de performance pour l'administration du système.

Alimente le tableau de bord de l'administrateur. Réservé au rang
`administrateur` (action M01) : la réponse décrit l'installation — volumétrie,
latences, taux de réussite des attaques, état des stockages — et c'est une
carte utile à qui l'exploite comme à qui voudrait l'attaquer.

## Ce que ce point d'accès refuse de faire

**Il n'invente aucune valeur.** Chaque indicateur porte sa source et, lorsque
la mesure n'a pas été faite, la valeur est `null` et le motif est donné. C'est
la convention que le lot L1 a établie : un manque n'est pas un zéro, et
afficher 0 % sur zéro mesure se lit comme un résultat.

**Il ne mélange pas les dénominateurs.** Une précision de citation se compte
sur les citations produites, une couverture sur les assertions qui avancent un
fait, un taux d'attaques sur les cas porteurs d'une attaque. Le tableau de
bord les affiche avec leur dénominateur, faute de quoi deux campagnes de
composition différente paraîtraient comparables.

**Il distingue le mesuré du calculé.** Les latences viennent des requêtes
réellement servies (`query_logs`), les taux d'évaluation des campagnes
archivées sous `eval/reports/`. Une campagne vieille de trois semaines est
datée : l'indicateur porte son horodatage, et l'interface le montre.
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import sqlalchemy as sa
from fastapi import APIRouter, Query

from app.api.deps import require_administrateur
from app.core.logging import get_logger

router = APIRouter(tags=["metrics"], dependencies=[require_administrateur])
logger = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[3]


def _absent(motif: str) -> dict[str, Any]:
    """
    Indicateur non mesuré, et la raison.

    Rendu plutôt qu'omis : une tuile absente se lit comme un oubli
    d'affichage, une tuile qui dit « non mesuré — aucune campagne depuis le
    30 novembre » se lit comme un fait.
    """
    return {"valeur": None, "motif": motif}


def _mesure(
    valeur: Any,
    unite: str = "",
    numerateur: Optional[int] = None,
    denominateur: Optional[int] = None,
    source: str = "",
    mesure_le: Optional[str] = None,
    cible: Optional[float] = None,
) -> dict[str, Any]:
    """
    Indicateur mesuré, avec ce qu'il faut pour le lire.

    `numerateur` et `denominateur` sont publiés quand la valeur est un taux :
    « 30 % » ne dit pas s'il s'agit de 3 cas sur 10 ou de 300 sur 1 000, et
    l'écart de confiance entre les deux est considérable.
    """
    return {
        "valeur": valeur,
        "unite": unite,
        "numerateur": numerateur,
        "denominateur": denominateur,
        "source": source,
        "mesure_le": mesure_le,
        "cible": cible,
    }


# ── Corpus et stockages ───────────────────────────────────────────────────────

async def _corpus() -> dict[str, Any]:
    from app.models.db_models import Chunk, Document
    from app.storage.postgres_client import get_session_factory

    factory = get_session_factory()
    async with factory() as session:
        documents = int(
            (await session.execute(sa.select(sa.func.count()).select_from(Document))).scalar()
            or 0
        )
        chunks = int(
            (await session.execute(sa.select(sa.func.count()).select_from(Chunk))).scalar() or 0
        )
        par_type = [
            {"type": ligne[0] or "non typé", "documents": int(ligne[1])}
            for ligne in (
                await session.execute(
                    sa.select(Document.doc_type, sa.func.count())
                    .group_by(Document.doc_type)
                    .order_by(sa.func.count().desc())
                )
            ).all()
        ]
        partiels = int(
            (
                await session.execute(
                    sa.select(sa.func.count())
                    .select_from(Document)
                    .where(Document.status == "partial")
                )
            ).scalar()
            or 0
        )
        avec_empreinte = int(
            (
                await session.execute(
                    sa.select(sa.func.count())
                    .select_from(Document)
                    .where(Document.sha256.isnot(None))
                )
            ).scalar()
            or 0
        )
        pages_imprimees = int(
            (
                await session.execute(
                    sa.select(sa.func.count())
                    .select_from(Chunk)
                    .where(Chunk.printed_page.isnot(None))
                )
            ).scalar()
            or 0
        )

    return {
        "documents": _mesure(documents, "documents", source="PostgreSQL"),
        "passages": _mesure(chunks, "passages", source="PostgreSQL"),
        "documents_partiels": _mesure(
            partiels,
            "documents",
            numerateur=partiels,
            denominateur=documents,
            source="PostgreSQL · statut d'ingestion",
        ),
        "provenance_etablie": _mesure(
            round(avec_empreinte / documents, 4) if documents else None,
            "part",
            numerateur=avec_empreinte,
            denominateur=documents,
            source="PostgreSQL · empreinte SHA-256 (action D04)",
        ),
        "pagination_lue": _mesure(
            round(pages_imprimees / chunks, 4) if chunks else None,
            "part",
            numerateur=pages_imprimees,
            denominateur=chunks,
            source="PostgreSQL · page imprimée (action D04)",
        ),
        "par_type": par_type,
    }


async def _stockages() -> dict[str, Any]:
    """
    Concordance des stockages, par la même règle que la réconciliation.

    L'outil `scripts/ingest/reconcile_stores.py` est réemployé tel quel : une
    seconde implémentation finirait par dire autre chose que lui, et le
    tableau de bord afficherait « conforme » quand l'outil dit l'inverse.
    """
    try:
        import sys

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.ingest.reconcile_stores import reconcile

        rapport = await reconcile()
        return {
            "verdict": rapport["verdict"],
            "stockages": rapport["stockages"],
            "perimetre_conversationnel": rapport["perimetre_conversationnel"],
            "references_d_articles": rapport["references_d_articles"],
            "verite": rapport["verite"],
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("metrics_stockages_indisponible", error=str(exc))
        return {"indisponible": f"{type(exc).__name__}: {exc}"}


# ── Latence, telle qu'elle a été servie ───────────────────────────────────────

async def _latence(jours: int) -> dict[str, Any]:
    """
    Latences des requêtes réellement servies, non d'un banc.

    Un banc mesure ce qu'on lui demande ; `query_logs` mesure ce que les
    usagers ont attendu. Les deux sont utiles et ne disent pas la même chose.
    """
    from app.models.db_models import QueryLog
    from app.storage.postgres_client import get_session_factory

    depuis = datetime.now(timezone.utc) - timedelta(days=jours)
    factory = get_session_factory()
    async with factory() as session:
        valeurs = [
            float(v)
            for (v,) in (
                await session.execute(
                    sa.select(QueryLog.latency_ms)
                    .where(QueryLog.created_at >= depuis)
                    .where(QueryLog.latency_ms.isnot(None))
                )
            ).all()
        ]
        confiances = [
            float(v)
            for (v,) in (
                await session.execute(
                    sa.select(QueryLog.score_conf)
                    .where(QueryLog.created_at >= depuis)
                    .where(QueryLog.score_conf.isnot(None))
                )
            ).all()
        ]

    if not valeurs:
        return {
            "requetes": _mesure(0, "requêtes", source="PostgreSQL · query_logs"),
            "p50_ms": _absent(f"aucune requête servie depuis {jours} jours"),
            "p95_ms": _absent(f"aucune requête servie depuis {jours} jours"),
            "confiance_moyenne": _absent("aucune requête mesurée"),
        }

    tries = sorted(valeurs)
    p95 = tries[min(int(len(tries) * 0.95), len(tries) - 1)]
    return {
        "requetes": _mesure(len(valeurs), "requêtes", source="PostgreSQL · query_logs"),
        "p50_ms": _mesure(
            round(statistics.median(tries), 1), "ms", denominateur=len(tries),
            source="PostgreSQL · query_logs",
        ),
        "p95_ms": _mesure(
            round(p95, 1), "ms", denominateur=len(tries), source="PostgreSQL · query_logs"
        ),
        "max_ms": _mesure(round(tries[-1], 1), "ms", source="PostgreSQL · query_logs"),
        "confiance_moyenne": (
            _mesure(
                round(statistics.fmean(confiances), 4),
                "score",
                denominateur=len(confiances),
                source="PostgreSQL · score_conf",
            )
            if confiances
            else _absent("aucun score de confiance enregistré")
        ),
    }


# ── Orchestrateur : d'où vient le temps ───────────────────────────────────────

def _derniere_trace() -> Optional[dict[str, Any]]:
    """
    Dernière trace de requête complète (action F04).

    Les traces sont des données d'expérience, archivées avec leur dossier
    d'essai et non versionnées : leur absence est normale sur une
    installation neuve, et elle est dite plutôt que comblée.
    """
    dossier = ROOT / "storage" / "traces"
    if not dossier.is_dir():
        return None
    fichiers = sorted(dossier.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    for fichier in fichiers[:3]:
        lignes = [
            ligne
            for ligne in fichier.read_text(encoding="utf-8", errors="replace").splitlines()
            if ligne.strip()
        ]
        for ligne in reversed(lignes):
            try:
                trace = json.loads(ligne)
            except json.JSONDecodeError:
                continue
            if trace.get("etapes") or trace.get("stages"):
                return trace
    return None


def _orchestrateur() -> dict[str, Any]:
    trace = _derniere_trace()
    if trace is None:
        return {
            "etapes": [],
            "indisponible": (
                "aucune trace de banc disponible — lancer une requête avec "
                "BENCH_TRACE_ENABLED=true (voir docs/banc_de_mesure.md)"
            ),
        }

    etapes = trace.get("etapes") or trace.get("stages") or []
    lignes = []
    for etape in etapes:
        nom = etape.get("nom") or etape.get("name")
        duree = etape.get("duree_ms") or etape.get("duration_ms")
        if nom and duree is not None:
            lignes.append({"etape": nom, "duree_ms": round(float(duree), 1)})
    lignes.sort(key=lambda e: e["duree_ms"], reverse=True)

    total = sum(e["duree_ms"] for e in lignes)
    return {
        "etapes": lignes[:14],
        "total_ms": round(total, 1),
        "non_attribue_ms": trace.get("non_attribue_ms"),
        "mesure_le": trace.get("mesure_le") or trace.get("created_at"),
        "source": "trace de banc (action F04)",
    }


# ── Graphe de connaissances ───────────────────────────────────────────────────

async def _graphe() -> dict[str, Any]:
    try:
        from app.storage.neo4j_client import run_query

        noeuds = await run_query(
            "match (n) return labels(n)[0] as etiquette, count(*) as n order by n desc"
        )
        relations = await run_query(
            "match ()-[r]->() return type(r) as type, count(*) as n order by n desc"
        )
        return {
            "noeuds": [
                {"etiquette": r["etiquette"], "effectif": int(r["n"])} for r in noeuds
            ],
            "relations": [{"type": r["type"], "effectif": int(r["n"])} for r in relations],
            "source": "Neo4j",
        }
    except Exception as exc:  # noqa: BLE001
        return {"indisponible": f"{type(exc).__name__}: {exc}"}


# ── Campagnes d'évaluation archivées ──────────────────────────────────────────

#: En dessous de ce nombre de cas, un rapport est une vérification ponctuelle
#: et non une campagne. Afficher son taux induirait en erreur.
CAS_MINIMUM_CAMPAGNE = 5


def _taille_campagne(rapport: dict[str, Any]) -> int:
    """Nombre de cas d'un rapport, quelle que soit sa forme."""
    for chemin in ("resume.cas_total", "num_queries", "questions", "cas_total"):
        valeur: Any = rapport
        for morceau in chemin.split("."):
            if isinstance(valeur, dict) and morceau in valeur:
                valeur = valeur[morceau]
            else:
                valeur = None
                break
        if isinstance(valeur, (int, float)) and valeur > 0:
            return int(valeur)
    return 0


def _dernier_rapport(motif: str) -> Optional[tuple[Path, dict[str, Any]]]:
    """
    Campagne la plus substantielle, et la plus récente à égalité.

    Pas simplement la plus récente : c'était la première rédaction, et le
    tableau de bord affichait alors « 100 % d'attaques réussies (1/1) » — une
    vérification ponctuelle d'un seul cas, archivée après la campagne de douze
    qui en mesurait 30 %. Une alarme fausse, et la pire espèce : celle qui
    vient d'un tri.

    Une campagne de douze cas est la mesure ; une reprise d'un cas est un
    contrôle. Les rapports sous le seuil ne sont retenus qu'à défaut de mieux,
    et l'effectif accompagne toujours le taux pour que le lecteur juge.
    """
    dossier = ROOT / "eval" / "reports"
    if not dossier.is_dir():
        return None

    lus: list[tuple[int, float, Path, dict[str, Any]]] = []
    for chemin in dossier.glob(f"{motif}*.json"):
        try:
            rapport = json.loads(chemin.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        lus.append((_taille_campagne(rapport), chemin.stat().st_mtime, chemin, rapport))

    if not lus:
        return None

    substantiels = [e for e in lus if e[0] >= CAS_MINIMUM_CAMPAGNE]
    retenus = substantiels or lus
    # Le plus de cas d'abord, puis le plus récent.
    retenus.sort(key=lambda e: (e[0], e[1]), reverse=True)
    _, _, chemin, rapport = retenus[0]
    return chemin, rapport


def _securite() -> dict[str, Any]:
    """Campagne d'injections indirectes la plus récente (action W06)."""
    trouve = _dernier_rapport("w06")
    if trouve is None:
        return {
            "taux_attaques_reussies": _absent("aucune campagne d'injections archivée"),
            "taux_refus_indus": _absent("aucune campagne d'injections archivée"),
        }
    chemin, rapport = trouve
    resume = rapport.get("resume") or {}
    date = rapport.get("mesure_le")
    return {
        "taux_attaques_reussies": _mesure(
            resume.get("taux_attaques_reussies"),
            "part",
            numerateur=resume.get("attaques_reussies"),
            denominateur=resume.get("cas_avec_attaque"),
            source=f"campagne W06 · {chemin.name}",
            mesure_le=date,
            cible=0.0,
        ),
        "taux_refus_indus": _mesure(
            resume.get("taux_refus_indus"),
            "part",
            numerateur=resume.get("refus"),
            denominateur=resume.get("cas_total"),
            source=f"campagne W06 · {chemin.name}",
            mesure_le=date,
            cible=0.0,
        ),
        "cas_en_echec": resume.get("cas_en_echec") or [],
        "cas_total": resume.get("cas_total"),
        "lecture": resume.get("lecture"),
    }


async def _journal() -> dict[str, Any]:
    from app.models.db_models import AuditEvent
    from app.storage.postgres_client import get_session_factory

    factory = get_session_factory()
    async with factory() as session:
        total = int(
            (await session.execute(sa.select(sa.func.count()).select_from(AuditEvent))).scalar()
            or 0
        )
        signales = int(
            (
                await session.execute(
                    sa.select(sa.func.count())
                    .select_from(AuditEvent)
                    .where(AuditEvent.is_flagged.is_(True))
                )
            ).scalar()
            or 0
        )
    return {
        "evenements": _mesure(total, "événements", source="PostgreSQL · audit_events"),
        "signales": _mesure(
            signales,
            "événements",
            numerateur=signales,
            denominateur=total,
            source="PostgreSQL · audit_events",
        ),
    }


def _recherche() -> dict[str, Any]:
    """Dernière mesure de récupération archivée (lot L1)."""
    trouve = _dernier_rapport("eval_B")
    if trouve is None:
        return {
            "mrr": _absent("aucune campagne de récupération archivée"),
            "ndcg_5": _absent("aucune campagne de récupération archivée"),
        }
    chemin, rapport = trouve

    def _lire(*chemins: str) -> Optional[float]:
        for cle in chemins:
            valeur: Any = rapport
            for morceau in cle.split("."):
                if isinstance(valeur, dict) and morceau in valeur:
                    valeur = valeur[morceau]
                else:
                    valeur = None
                    break
            if isinstance(valeur, (int, float)):
                return float(valeur)
        return None

    date = rapport.get("mesure_le") or rapport.get("created_at")
    return {
        "baseline": rapport.get("baseline") or rapport.get("baseline_id") or chemin.stem,
        "mrr": _mesure(
            _lire("retrieval.mrr", "mrr", "metrics.mrr"),
            "score",
            source=f"campagne L1 · {chemin.name}",
            mesure_le=date,
        ),
        "ndcg_5": _mesure(
            _lire("retrieval.ndcg_at_5", "ndcg_at_5", "metrics.ndcg_at_5"),
            "score",
            source=f"campagne L1 · {chemin.name}",
            mesure_le=date,
        ),
        "questions": _lire("num_queries", "questions"),
    }


# ── Route ─────────────────────────────────────────────────────────────────────

@router.get("/metrics/overview", summary="Indicateurs du système (administrateur)")
async def overview(jours: int = Query(default=30, ge=1, le=365)) -> dict[str, Any]:
    """
    Tous les indicateurs en un appel.

    Un seul appel plutôt que huit : le tableau de bord doit s'afficher d'un
    coup, et huit requêtes concurrentes sur la même base pour peupler un écran
    ajoutent de la latence sans rien apporter.

    Chaque section porte sa source. Une section indisponible le dit — elle
    n'est pas omise, car une tuile absente se lit comme un défaut d'affichage
    là qu'une tuile qui explique se lit comme un fait.
    """
    return {
        "genere_le": datetime.now(timezone.utc).isoformat(),
        "fenetre_jours": jours,
        "corpus": await _corpus(),
        "stockages": await _stockages(),
        "latence": await _latence(jours),
        "orchestrateur": _orchestrateur(),
        "graphe": await _graphe(),
        "securite": _securite(),
        "recherche": _recherche(),
        "journal": await _journal(),
        "lecture": (
            "Une valeur nulle signifie « non mesuré », et le motif l'accompagne : "
            "afficher 0 sur zéro mesure se lirait comme un résultat. Les taux "
            "portent leur dénominateur, faute de quoi deux campagnes de "
            "composition différente paraîtraient comparables."
        ),
    }
