"""
GOV-AI 2.0 — Client Milvus (base vectorielle HNSW).
Gère la collection govai_chunks avec index HNSW + COSINE.
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusException,
    connections,
    utility,
)

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_collection: Collection | None = None


def connect_milvus() -> None:
    """Établit la connexion Milvus."""
    settings = get_settings()
    try:
        connections.connect(
            alias="default",
            host=settings.milvus_host,
            port=settings.milvus_port,
        )
        logger.info("milvus_connected", host=settings.milvus_host, port=settings.milvus_port)
    except MilvusException as exc:
        logger.error("milvus_connection_failed", error=str(exc))
        raise


def get_collection_schema(dim: int) -> CollectionSchema:
    """Définit le schéma de la collection chunks."""
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=36),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=36),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="language", dtype=DataType.VARCHAR, max_length=10),
        FieldSchema(name="page", dtype=DataType.INT64),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="institution", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="jurisdiction", dtype=DataType.VARCHAR, max_length=256),
        # Référence citable du chunk (« Article 103 »), extraite à l'ingestion.
        FieldSchema(name="article_ref", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    return CollectionSchema(
        fields=fields,
        description="GOV-AI 2.0 — Chunks documentaires avec embeddings multilingues",
    )


def ensure_collection() -> Collection:
    """
    Crée ou récupère la collection Milvus, en se connectant si besoin.

    La connexion était supposée faite par ailleurs : l'application l'ouvre au
    démarrage. Un script qui ingère hors de l'application ne l'ouvrait pas, et
    `insert_chunks` échouait sur
    « ConnectionNotExistException: should create connection first ».

    Constaté le 8 décembre 2026 sur l'ingestion du corpus classé : trois
    documents sont entrés dans PostgreSQL et Elasticsearch **sans vecteurs**,
    et l'issue par stockage de l'action I01 l'a rapporté — « milvus échec,
    écrit None sur 3 attendus ». Sans elle, l'ingestion aurait été déclarée
    réussie et la recherche dense aurait silencieusement ignoré ces
    documents.

    La connexion est donc ouverte ici, au plus près du besoin, plutôt que
    laissée à la discipline de chaque appelant.
    """
    global _collection
    settings = get_settings()
    collection_name = settings.milvus_collection_chunks

    if _collection is not None:
        return _collection

    if not connections.has_connection("default"):
        connect_milvus()

    if not utility.has_collection(collection_name):
        schema = get_collection_schema(settings.milvus_dim)
        _collection = Collection(name=collection_name, schema=schema)
        logger.info("milvus_collection_created", name=collection_name)

        # Index HNSW
        index_params = {
            "index_type": settings.milvus_index_type,
            "metric_type": settings.milvus_metric_type,
            "params": {"M": 16, "efConstruction": 200},
        }
        _collection.create_index(field_name="embedding", index_params=index_params)
        logger.info("milvus_index_created", index_type=settings.milvus_index_type)
    else:
        _collection = Collection(name=collection_name)

    _collection.load()
    return _collection


def drop_collection() -> bool:
    """
    Supprime la collection de chunks.

    Nécessaire lorsque le schéma évolue : Milvus ne permet pas d'ajouter un champ
    à une collection existante, la collection doit être recréée puis réindexée.

    Returns:
        True si une collection a effectivement été supprimée.
    """
    global _collection
    settings = get_settings()
    collection_name = settings.milvus_collection_chunks

    _collection = None
    if not utility.has_collection(collection_name):
        logger.info("milvus_collection_absent", name=collection_name)
        return False

    utility.drop_collection(collection_name)
    logger.warning("milvus_collection_dropped", name=collection_name)
    return True


def insert_chunks(
    chunk_ids: list[str],
    doc_ids: list[str],
    contents: list[str],
    sources: list[str],
    languages: list[str],
    pages: list[int],
    chunk_indexes: list[int],
    doc_types: list[str],
    institutions: list[str],
    jurisdictions: list[str],
    article_refs: list[str],
    embeddings: list[list[float]],
) -> list[int]:
    """Insère des chunks dans Milvus. Retourne les IDs auto-générés."""
    collection = ensure_collection()
    data = [
        chunk_ids, doc_ids, contents, sources, languages, pages,
        chunk_indexes, doc_types, institutions, jurisdictions, article_refs,
        embeddings,
    ]
    result = collection.insert(data)
    collection.flush()
    inserted_ids: list[int] = result.primary_keys
    logger.info("milvus_chunks_inserted", count=len(inserted_ids))
    return inserted_ids


def search_dense(
    query_embedding: list[float],
    top_k: int = 20,
    filters: Optional[str] = None,
    ef: int = 64,
) -> list[dict[str, Any]]:
    """Recherche par similarité vectorielle (dense retrieval)."""
    collection = ensure_collection()
    search_params = {"metric_type": "COSINE", "params": {"ef": ef}}

    results = collection.search(
        data=[query_embedding],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        expr=filters,
        output_fields=[
            "chunk_id", "doc_id", "content", "source",
            "language", "page", "chunk_index", "doc_type",
            "institution", "jurisdiction", "article_ref",
        ],
    )

    hits = []
    for hit in results[0]:
        hits.append({
            "milvus_id": hit.id,
            "chunk_id": hit.entity.get("chunk_id", ""),
            "doc_id": hit.entity.get("doc_id", ""),
            "content": hit.entity.get("content", ""),
            "source": hit.entity.get("source", ""),
            "language": hit.entity.get("language", "unknown"),
            "page": hit.entity.get("page", 0),
            "chunk_index": hit.entity.get("chunk_index", 0),
            "doc_type": hit.entity.get("doc_type", ""),
            "institution": hit.entity.get("institution", ""),
            "jurisdiction": hit.entity.get("jurisdiction", ""),
            "article_ref": hit.entity.get("article_ref", ""),
            "dense_score": float(hit.score),
        })
    return hits


def _doc_id_expr(doc_id: str) -> str:
    """
    Expression de filtrage Milvus pour un document, identifiant validé.

    L'identifiant était auparavant interpolé tel quel dans l'expression. Il
    arrive du chemin de l'URL : une valeur contenant un guillemet refermait la
    chaîne et le reste était interprété comme du filtre — « a" or doc_id != "x »
    désigne alors tout autre chose que le document demandé, et l'expression
    porte sur une suppression. Les identifiants de documents sont des UUID
    produits par l'application ; on exige donc cette forme plutôt que
    d'échapper une syntaxe dont les règles ne sont pas les nôtres.
    """
    try:
        canonical = str(uuid.UUID(str(doc_id)))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(
            f"identifiant de document invalide (UUID attendu) : {doc_id!r}"
        ) from exc
    return f'doc_id == "{canonical}"'


def delete_by_chunk_ids(chunk_ids: list[str]) -> int:
    """
    Supprime des chunks nommément, et rend le nombre supprimé.

    Sert à purger les orphelins que la réconciliation relève : des entrées que
    l'index détient et que la source de vérité ignore. Les supprimer par
    document ne conviendrait pas, puisque leur document n'existe plus — c'est
    précisément ce qui les a laissées en place.

    Les identifiants sont validés en UUID avant d'entrer dans l'expression,
    pour la même raison que `_doc_id_expr` : un guillemet dans la valeur
    refermerait la chaîne et le reste porterait sur autre chose, sur une
    suppression.
    """
    if not chunk_ids:
        return 0
    canonical: list[str] = []
    for chunk_id in chunk_ids:
        try:
            canonical.append(str(uuid.UUID(str(chunk_id))))
        except (ValueError, AttributeError, TypeError) as exc:
            raise ValueError(
                f"identifiant de chunk invalide (UUID attendu) : {chunk_id!r}"
            ) from exc
    collection = ensure_collection()
    quoted = ", ".join(f'"{value}"' for value in canonical)
    result = collection.delete(expr=f"chunk_id in [{quoted}]")
    deleted = int(getattr(result, "delete_count", 0) or 0)
    logger.info("milvus_chunks_deleted_by_id", requested=len(canonical), count=deleted)
    return deleted


def count_by_doc_id(doc_id: str) -> int:
    """
    Nombre de chunks qu'une collection détient pour un document.

    Sert de point de comparaison avant et après une suppression : sans lui,
    « rien supprimé » ne se distingue pas d'un succès.
    """
    collection = ensure_collection()
    rows = collection.query(expr=_doc_id_expr(doc_id), output_fields=["chunk_id"])
    return len(rows)


def delete_by_doc_id(doc_id: str) -> int:
    """
    Supprime tous les chunks d'un document, et rend le nombre supprimé.

    Rendait `None` auparavant, en jetant le `MutationResult` : l'appelant
    n'avait aucun moyen de distinguer une suppression effective d'un appel sans
    effet, et la route de suppression annonçait le succès sans rien vérifier.
    """
    collection = ensure_collection()
    result = collection.delete(expr=_doc_id_expr(doc_id))
    deleted = int(getattr(result, "delete_count", 0) or 0)
    logger.info("milvus_chunks_deleted", doc_id=doc_id, count=deleted)
    return deleted


def check_milvus_connection() -> bool:
    """Vérifie la connexion Milvus (auto-connect si besoin)."""
    try:
        utility.list_collections()
        return True
    except Exception:
        # Tentative de connexion automatique
        try:
            connect_milvus()
            utility.list_collections()
            return True
        except Exception as exc:
            logger.error("milvus_health_check_failed", error=str(exc))
            return False


def disconnect_milvus() -> None:
    """Ferme la connexion Milvus."""
    global _collection
    _collection = None
    connections.disconnect("default")
    logger.info("milvus_disconnected")
