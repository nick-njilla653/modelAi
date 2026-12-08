"""
GOV-AI 2.0 — verser le corpus classé dans le système.

Registre d'actions : **I02** (reprise et réconciliation) appliquée au corpus
classé par le lot L0, et prérequis des évaluations du lot L1 sur un corpus
réel.

## L'écart que ce script comble

Le corpus classé compte 277 fichiers indexables en l'état, répartis par
hiérarchie normative sous `docs/corpus/`. Le système n'en avait **deux** :
le Code de procédure pénale et le Code pénal anglais, soit 1 226 passages.
Les 275 autres — lois, décrets, arrêtés, conventions — étaient classés,
inventoriés, documentés, et absents des index.

Les mesures du lot L1 portaient donc sur un corpus de deux documents, ce que
`docs/corpus/README.md` §8 signalait déjà : les 26 questions d'évaluation
visent la justice pénale, et seuls 4 fichiers indexables la concernent.

## Rejouable, et c'est le point

Chaque document est reconnu par l'**empreinte de son fichier**, non par son
nom. Un document déjà ingéré est donc sauté, et une exécution interrompue
reprend où elle s'est arrêtée sans produire de doublon. C'est l'exigence de
reprise de l'action I02, et c'est indispensable ici : l'ingestion de 275
documents dure des heures, et elle sera interrompue.

L'empreinte est lue dans `documents.sha256`, renseignée par l'ingestion
depuis l'action D04. Les deux documents ingérés avant cette action n'en ont
pas : ils sont reconnus par leur source, à défaut.

## Les scans

258 fichiers exigent l'OCR avant d'être exploitables. À 4,2 secondes par page
sur ce matériel et 3 247 pages, l'OCR seul demande près de quatre heures,
avant l'embedding. Ils sont donc exclus par défaut, et `--inclure-scans` les
prend — en connaissance de cause.

## Usage

    python scripts/corpus/ingest_corpus.py --simulation
    python scripts/corpus/ingest_corpus.py --apply
    python scripts/corpus/ingest_corpus.py --apply --inclure-scans
    python scripts/corpus/ingest_corpus.py --apply --limite 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORPUS = "docs/corpus"

#: Dossiers de premier niveau exclus de l'ingestion.
#:
#: `_a_ocriser` contient les scans, pris seulement sur demande explicite.
#: `_quarantaine` contient les doublons détectés par l'inventaire : les
#: ingérer ferait compter deux fois la même disposition dans les mesures.
EXCLUS = ("_quarantaine",)
SCANS = "_a_ocriser"

#: Type documentaire déduit du dossier de classement. Le classement a établi
#: ce type depuis le préambule de l'acte (lot L0) : le redéduire du texte à
#: l'ingestion risquerait de le contredire.
TYPE_PAR_DOSSIER: dict[str, str] = {
    "01_constitution": "constitution",
    "02_loi_organique": "loi",
    "03_loi": "loi",
    "04_ordonnance": "ordonnance",
    "05_acte_ohada": "acte_ohada",
    "06_convention": "convention",
    "07_decret": "decret",
    "08_arrete": "arrete",
    "09_circulaire": "circulaire",
    "10_note_de_service": "note_de_service",
    "11_decision": "decision",
    "12_guide_procedure": "guide",
    "99_autre": "autre",
}


def _force_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def lister_documents(racine: Path, inclure_scans: bool) -> list[tuple[Path, str]]:
    """
    Fichiers à ingérer, avec le type déduit de leur dossier de classement.

    Rendus triés par dossier puis par nom : une exécution interrompue reprend
    dans le même ordre, ce qui rend l'avancement lisible et la reprise
    prévisible.
    """
    trouves: list[tuple[Path, str]] = []
    for dossier in sorted(racine.iterdir()):
        if not dossier.is_dir() or dossier.name in EXCLUS:
            continue
        if dossier.name == SCANS and not inclure_scans:
            continue
        doc_type = TYPE_PAR_DOSSIER.get(dossier.name, "autre")
        for fichier in sorted(dossier.rglob("*.pdf")):
            trouves.append((fichier, doc_type))
    return trouves


async def empreintes_deja_ingerees() -> tuple[set[str], set[str]]:
    """
    Empreintes et sources déjà présentes.

    Les deux, parce que les documents ingérés avant l'action D04 n'ont pas
    d'empreinte : la source reste leur seul repère, à défaut.
    """
    import sqlalchemy as sa

    from app.models.db_models import Document
    from app.storage.postgres_client import get_session_factory

    factory = get_session_factory()
    async with factory() as session:
        lignes = (await session.execute(sa.select(Document))).scalars().all()
        empreintes = {ligne.sha256 for ligne in lignes if ligne.sha256}
        sources = {ligne.source for ligne in lignes if ligne.source}
    return empreintes, sources


async def ingerer(
    fichier: Path, doc_type: str, service: Any
) -> tuple[str, int, Optional[str]]:
    """
    Ingère un document. Rend (statut, nombre de passages, motif d'échec).

    Les exceptions ne remontent pas : un document illisible sur 275 ne doit
    pas arrêter l'ingestion des 274 autres. Le motif est conservé et rapporté
    à la fin, pour qu'un échec se voie au lieu de passer.
    """
    from app.models.domain import DocumentType
    from app.models.schemas import IngestRequest

    try:
        type_documentaire = DocumentType(doc_type)
    except ValueError:
        type_documentaire = None

    requete = IngestRequest(
        source=fichier.stem,
        doc_type=type_documentaire,
        jurisdiction="national",
        force_ocr=False,
        chunking_strategy="hybrid",
    )
    try:
        resultat = await service.ingest_document(str(fichier), requete)
    except Exception as exc:  # noqa: BLE001
        return "echec", 0, f"{type(exc).__name__}: {exc}"

    return resultat.status.value, len(resultat.chunks), None


async def _run(args: argparse.Namespace) -> int:
    racine = ROOT / CORPUS
    if not racine.is_dir():
        print(f"ERREUR : corpus introuvable : {racine}", file=sys.stderr)
        return 2

    documents = lister_documents(racine, args.inclure_scans)
    empreintes, sources = await empreintes_deja_ingerees()

    from app.services.ingestion.provenance import file_digest

    a_faire: list[tuple[Path, str]] = []
    deja = 0
    for fichier, doc_type in documents:
        try:
            digest = file_digest(fichier)
        except OSError:
            digest = None
        if (digest and digest in empreintes) or fichier.stem in sources:
            deja += 1
            continue
        a_faire.append((fichier, doc_type))

    if args.limite:
        a_faire = a_faire[: args.limite]

    print("── Ingestion du corpus classé ──")
    print(f"   fichiers du corpus       {len(documents)}")
    print(f"   déjà ingérés             {deja}")
    print(f"   à ingérer                {len(a_faire)}")
    print(f"   scans inclus             {'oui' if args.inclure_scans else 'non'}")
    print(f"   mode                     {'EXÉCUTION' if args.apply else 'SIMULATION'}\n")

    if not args.apply:
        for fichier, doc_type in a_faire[:20]:
            print(f"   {doc_type:<16} {fichier.name[:80]}")
        if len(a_faire) > 20:
            print(f"   … et {len(a_faire) - 20} autres")
        return 0

    if not a_faire:
        print("   rien à ingérer.")
        return 0

    from app.services.embedding.embedding_service import get_embedding_service
    from app.services.ingestion.ingestion_service import IngestionService

    service = IngestionService()
    service.set_embedding_service(get_embedding_service())

    compteurs = {"completed": 0, "partial": 0, "echec": 0}
    passages = 0
    echecs: list[dict[str, Any]] = []
    debut = time.perf_counter()

    for index, (fichier, doc_type) in enumerate(a_faire, start=1):
        t0 = time.perf_counter()
        statut, nb, motif = await ingerer(fichier, doc_type, service)
        duree = time.perf_counter() - t0
        compteurs[statut] = compteurs.get(statut, 0) + 1
        passages += nb
        if motif:
            echecs.append({"fichier": fichier.name, "motif": motif})

        ecoule = time.perf_counter() - debut
        reste = (ecoule / index) * (len(a_faire) - index)
        print(
            f"   [{index}/{len(a_faire)}] {statut:<10} {nb:>4} passages "
            f"{duree:6.1f} s  reste ~{reste / 60:5.1f} min  {fichier.name[:52]}"
        )
        if motif:
            print(f"        {motif[:140]}")

    duree_totale = time.perf_counter() - debut
    print("\n── Résultat ──")
    for cle, valeur in compteurs.items():
        if valeur:
            print(f"   {cle:<12} {valeur}")
    print(f"   passages      {passages}")
    print(f"   durée         {duree_totale / 60:.1f} min")

    if echecs:
        print(f"\n   {len(echecs)} échec(s) :")
        for echec in echecs[:10]:
            print(f"     {echec['fichier'][:60]} — {echec['motif'][:90]}")

    rapport = {
        "kind": "govai2.corpus.ingestion",
        "ingere_le": datetime.now(timezone.utc).isoformat(),
        "fichiers_du_corpus": len(documents),
        "deja_ingeres": deja,
        "traites": len(a_faire),
        "compteurs": compteurs,
        "passages": passages,
        "duree_minutes": round(duree_totale / 60, 1),
        "echecs": echecs,
    }
    if args.out:
        destination = Path(args.out)
        if not destination.is_absolute():
            destination = ROOT / destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n   rapport écrit : {destination}")

    return 0 if not echecs else 1


def main() -> int:
    _force_utf8_stdout()
    parser = argparse.ArgumentParser(description="Verse le corpus classé dans le système")
    parser.add_argument("--apply", action="store_true", help="Exécuter (sinon : simulation)")
    parser.add_argument(
        "--inclure-scans", action="store_true",
        help="Inclure les 258 fichiers à OCRiser (plusieurs heures)",
    )
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    async def run() -> int:
        try:
            return await _run(args)
        finally:
            for fermeture in ("close_postgres",):
                try:
                    from app.storage import postgres_client

                    await getattr(postgres_client, fermeture)()
                except Exception:  # noqa: BLE001
                    pass

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
