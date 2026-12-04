"""
GOV-AI 2.0 — Route d'ingestion de documents (/api/v1/ingest).
"""
from __future__ import annotations

import tempfile
import time
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from app.core.dependencies import get_audit_dep
from app.api.deps import require_gestionnaire
from app.core.logging import get_logger
from app.models.schemas import IngestResponse
from app.services.audit.security_filters import validate_filename

# L'ingestion du corpus exige le rang gestionnaire (action M01). Ce qui entre
# ici change ce dont **tous** les usagers reçoivent réponse, et ce qui en sort
# disparaît pour tous : c'est une responsabilité éditoriale, distincte du
# simple fait d'interroger le corpus.
#
# À ne pas confondre avec les pièces jointes de conversation
# (`/sessions/{id}/documents`), qu'un usager attache à sa seule conversation et
# qui n'atteignent aucun index partagé.
router = APIRouter(tags=["ingestion"], dependencies=[require_gestionnaire])
logger = get_logger(__name__)

_MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingestion d'un document juridique",
    description=(
        "Upload un document PDF/TXT/MD. "
        "Extraction → chunking → embedding → indexation Milvus + Elasticsearch."
    ),
)
async def ingest_document(
    file: UploadFile = File(..., description="Document à ingérer (PDF, TXT, MD)"),
    doc_type: str = Form("autre", description="Type documentaire (loi, decret, arrete…)"),
    institution: str = Form("", description="Institution émettrice"),
    jurisdiction: str = Form("national", description="Juridiction (national, NW, SW…)"),
    force_ocr: bool = Form(False, description="Forcer l'OCR même si le texte est extractible"),
    audit=Depends(get_audit_dep),
) -> IngestResponse:
    """
    Pipeline d'ingestion :
    1. Validation sécurité (nom de fichier, taille, extension)
    2. Extraction texte (PyMuPDF + OCR si nécessaire)
    3. Chunking structurel / taille fixe
    4. Embedding (mxbai-embed-large via Ollama)
    5. Indexation Milvus (dense) + Elasticsearch (BM25)
    6. Persistance métadonnées PostgreSQL
    """
    trace_id = str(uuid.uuid4())
    start = time.perf_counter()

    filename = file.filename or "document"

    # Validation nom de fichier
    is_valid, err_msg = validate_filename(filename)
    if not is_valid:
        raise HTTPException(status_code=400, detail=err_msg)

    # Lecture et vérification taille
    content = await file.read()
    if len(content) > _MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Fichier trop volumineux (max {_MAX_FILE_SIZE // 1024 // 1024} MB)",
        )

    suffix = Path(filename).suffix.lower() or ".bin"

    try:
        from app.services.ingestion.ingestion_service import IngestionService
        from app.models.schemas import IngestRequest
        from app.services.embedding import get_embedding_service

        ingest_request = IngestRequest(
            source=filename,           # dérivé du nom de fichier
            doc_type=doc_type or None,
            institution=institution or None,
            jurisdiction=jurisdiction or None,
            force_ocr=force_ocr,
        )

        ingestion_service = IngestionService()
        ingestion_service.set_embedding_service(get_embedding_service())

        # Écriture dans un fichier temporaire (le service attend un file_path)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        result = await ingestion_service.ingest_document(
            file_path=tmp_path,
            request=ingest_request,
        )

        # Nettoyage du fichier temporaire
        Path(tmp_path).unlink(missing_ok=True)

        response = ingestion_service.to_response(result)
        # to_response() utilise path.name (fichier temp) — on restaure le nom original
        response = response.model_copy(update={"filename": filename})

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("ingest_endpoint_error", trace_id=trace_id, error=str(exc), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Erreur d'ingestion : {exc}")

    latency_ms = (time.perf_counter() - start) * 1000

    await audit.log_ingestion(
        trace_id=trace_id,
        doc_id=response.document_id,
        filename=filename,
        doc_type=doc_type,
        language=response.language_detected.value if response.language_detected else "unknown",
        chunks_count=response.chunks_created,
        ocr_used=response.ocr_used,
        latency_ms=latency_ms,
        status=response.status,
    )

    return response


@router.delete(
    "/ingest/{doc_id}",
    summary="Suppression d'un document du corpus",
)
async def delete_document(doc_id: str, audit=Depends(get_audit_dep)) -> dict:
    """
    Supprime un document de PostgreSQL, Milvus, Elasticsearch et du graphe.

    L'issue est rapportée stockage par stockage, et le document n'est déclaré
    supprimé que si chaque stockage requis l'a confirmé (action I01).

    Deux défauts corrigés ici, tous deux silencieux :

    1. La requête Elasticsearch portait sur `doc_id.keyword`, un champ que le
       mapping ne déclare pas — il y définit `doc_id` en `keyword` sans
       sous-champ. `delete_by_query` ne supprimait donc rien, rendait 200, et
       la route répondait `{"status": "deleted"}`. Mesuré sur la pile :
       `term doc_id.keyword` → 0 correspondance, `term doc_id` → 2. Quatre
       chunks de documents supprimés le 31 août 2026 restaient interrogeables
       par BM25 le 4 décembre. Un document supprimé à la demande d'un
       utilisateur restait donc lisible dans les réponses.

    2. `elasticsearch_client.delete_by_doc_id` contenait déjà la requête
       juste et rendait le nombre de suppressions — et personne ne l'appelait.
       La route en avait recopié une version fautive. On appelle désormais la
       fonction du client : une seule implémentation, celle qui est testée.

    Chaque stockage est comparé à **ce qu'il détenait lui-même** avant la
    suppression, relevé juste avant. Sans ce point de comparaison, « 0
    supprimé » ne se distingue pas d'un succès — c'est précisément ce qui s'est
    produit. Et le prendre dans PostgreSQL pour tous les stockages serait tout
    aussi faux dans l'autre sens : purger un orphelin que PostgreSQL ne connaît
    plus se rapporterait alors « partiel » alors que la purge est exactement ce
    que l'on voulait.
    """
    # L'identifiant est validé avant de toucher au moindre stockage. Il arrive
    # du chemin de l'URL, et il entre dans une expression de filtrage Milvus :
    # une valeur mal formée doit être refusée, et non engager une suppression
    # partielle dont le premier stockage échoue après que les autres ont agi.
    try:
        uuid.UUID(doc_id)
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Identifiant de document invalide : un UUID est attendu.",
        ) from None

    try:
        import sqlalchemy as sa

        from app.models.db_models import Chunk, Document
        from app.services.ingestion.store_outcome import (
            StoreName,
            StoreOutcome,
            StoreWrite,
        )
        from app.storage.postgres_client import get_db_session

        outcome = StoreOutcome(operation=f"suppression du document {doc_id}")

        # Nombre de chunks connus de la source de vérité, relevé d'abord.
        async with get_db_session() as db_session:
            expected = int(
                (
                    await db_session.execute(
                        sa.select(sa.func.count()).select_from(Chunk).where(Chunk.doc_id == doc_id)
                    )
                ).scalar()
                or 0
            )
            document_exists = bool(
                (
                    await db_session.execute(
                        sa.select(sa.func.count()).select_from(Document).where(Document.id == doc_id)
                    )
                ).scalar()
            )

        # Milvus — relevé avant suppression, puis nombre effectivement
        # supprimé. Le relevé « après » ne conviendrait pas : une suppression
        # Milvus n'est visible qu'après compaction, et compter trop tôt
        # rapporterait un échec là où l'opération a réussi.
        try:
            from app.storage.milvus_client import count_by_doc_id
            from app.storage.milvus_client import delete_by_doc_id as milvus_delete

            before = count_by_doc_id(doc_id)
            removed_vectors = milvus_delete(doc_id)
            outcome.add(
                StoreWrite(
                    store=StoreName.MILVUS,
                    expected=before,
                    written=removed_vectors,
                )
            )
        except Exception as exc:  # noqa: BLE001
            outcome.add(
                StoreWrite(store=StoreName.MILVUS, expected=expected, error=str(exc))
            )

        # Elasticsearch — la fonction du client, qui rend le nombre supprimé.
        try:
            from app.storage.elasticsearch_client import count_by_doc_id as es_count
            from app.storage.elasticsearch_client import delete_by_doc_id as es_delete

            held = await es_count(doc_id)
            removed = await es_delete(doc_id)
            outcome.add(
                StoreWrite(
                    store=StoreName.ELASTICSEARCH, expected=held, written=removed
                )
            )
        except Exception as exc:  # noqa: BLE001
            outcome.add(
                StoreWrite(store=StoreName.ELASTICSEARCH, expected=expected, error=str(exc))
            )

        # PostgreSQL — suppression en cascade (chunks + document).
        try:
            async with get_db_session() as db_session:
                deleted = await db_session.execute(
                    sa.delete(Chunk).where(Chunk.doc_id == doc_id)
                )
                await db_session.execute(sa.delete(Document).where(Document.id == doc_id))
            outcome.add(
                StoreWrite(
                    store=StoreName.POSTGRES,
                    expected=expected,
                    written=deleted.rowcount if deleted.rowcount is not None else None,
                )
            )
        except Exception as exc:  # noqa: BLE001
            outcome.add(
                StoreWrite(store=StoreName.POSTGRES, expected=expected, error=str(exc))
            )

        # Le graphe doit suivre : un document supprimé du corpus mais laissé
        # dans le graphe continuerait d'alimenter les réponses. Facultatif au
        # sens de l'issue : son absence dégrade les réponses sans les fausser.
        try:
            from app.services.knowledge_graph.graph_builder import delete_document_graph

            await delete_document_graph(doc_id)
            outcome.add(
                StoreWrite(
                    store=StoreName.GRAPH, expected=0, written=0, required=False
                )
            )
        except Exception as exc:
            logger.warning("graph_delete_failed", doc_id=doc_id, error=str(exc))
            outcome.add(
                StoreWrite(
                    store=StoreName.GRAPH, expected=0, error=str(exc), required=False
                )
            )

        logger.info(
            "delete_document_outcome",
            doc_id=doc_id,
            statut=outcome.status.value,
            attendu=expected,
            message=outcome.message(),
        )

        return {
            # « deleted » est réservé au cas où chaque stockage requis l'a
            # confirmé. Autrement le statut porte le mot exact de l'issue, et
            # l'appelant sait qu'il reste quelque chose à faire.
            "status": "deleted" if outcome.complete else outcome.status.value,
            "doc_id": doc_id,
            "document_connu": document_exists,
            "chunks_attendus": expected,
            "issue": outcome.as_dict(),
        }

    except Exception as exc:
        logger.error("delete_document_error", doc_id=doc_id, error=str(exc))
        raise HTTPException(status_code=500, detail=f"Erreur de suppression : {exc}")


# ── Ingestion asynchrone (interface web) ──────────────────────────────────────
# L'OCR d'un document scanné dure plusieurs minutes. Une requête HTTP tenue
# ouverte pendant tout ce temps expose aux coupures et prive l'interface de tout
# retour : le téléversement rend donc la main, et l'avancement se sonde.


@router.post(
    "/ingest/async",
    status_code=202,
    summary="Dépose un document et lance son ingestion en tâche de fond",
)
async def ingest_document_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Document à ingérer (PDF, TXT, MD)"),
    source: str = Form(
        "",
        description=(
            "Libellé cité dans les réponses. Par défaut le nom du fichier — "
            "un fichier mal nommé produit alors des citations fausses."
        ),
    ),
    doc_type: str = Form("autre"),
    institution: str = Form(""),
    jurisdiction: str = Form("national"),
    force_ocr: bool = Form(False),
) -> dict:
    """Valide le fichier, l'écrit sur disque, puis lance l'ingestion détachée."""
    from app.models.schemas import IngestRequest
    from app.services.ingestion.ingest_jobs import get_ingest_registry, run_ingestion

    filename = file.filename or "document"

    is_valid, err_msg = validate_filename(filename)
    if not is_valid:
        raise HTTPException(status_code=400, detail=err_msg)

    content = await file.read()
    if len(content) > _MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Fichier trop volumineux (max {_MAX_FILE_SIZE // 1024 // 1024} MB)",
        )

    suffix = Path(filename).suffix.lower() or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    label = source.strip() or filename
    registry = get_ingest_registry()
    job = await registry.create(filename=filename, source=label)

    ingest_request = IngestRequest(
        source=label,
        doc_type=doc_type or None,
        institution=institution or None,
        jurisdiction=jurisdiction or None,
        force_ocr=force_ocr,
    )

    background_tasks.add_task(run_ingestion, job, tmp_path, ingest_request)
    logger.info("ingest_job_queued", job_id=job.job_id, filename=filename, source=label)

    return job.to_dict()


@router.get("/ingest/jobs", summary="Ingestions récentes")
async def list_ingest_jobs(limit: int = 20) -> list[dict]:
    from app.services.ingestion.ingest_jobs import get_ingest_registry

    return [job.to_dict() for job in get_ingest_registry().recent(limit)]


@router.get("/ingest/jobs/{job_id}", summary="Avancement d'une ingestion")
async def get_ingest_job(job_id: str) -> dict:
    from app.services.ingestion.ingest_jobs import get_ingest_registry

    job = get_ingest_registry().get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "Ingestion inconnue. Le suivi est conservé en mémoire du "
                "processus : un redémarrage de l'API l'efface."
            ),
        )
    return job.to_dict()
