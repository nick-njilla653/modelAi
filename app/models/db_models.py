"""
GOV-AI 2.0 — Modèles SQLAlchemy 2.0 (ORM async).
Tables PostgreSQL : documents, chunks, sessions, query_logs, audit_events.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


# ── Comptes ───────────────────────────────────────────────────────────────────

class User(Base):
    """
    Table users — comptes authentifiés (action M01).

    Il n'existait aucune table de comptes : l'identité se résumait à un
    `user_id` que le client fournissait dans sa requête, et que rien ne
    vérifiait ni même n'enregistrait.

    Deux colonnes distinguent soigneusement les deux notions que le mot
    « profil » confondait :

      — `role` est un droit : ce que le compte peut atteindre. Il n'est pas
        choisi par son titulaire et ne figure pas dans son interface de
        rédaction ;
      — `redaction_style` est une préférence d'écriture, que son titulaire
        change quand il veut depuis le composeur. Elle n'accorde aucun droit.

    `username` est **enregistré en minuscules**, et la contrainte d'unicité
    porte donc sur la forme normalisée. Deux comptes « Nicol » et « nicol »
    seraient deux identités pour la base et une seule pour qui s'y connecte :
    l'un des deux pourrait se voir refuser son mot de passe sans comprendre, ou
    pire, atteindre les conversations de l'autre. Normaliser à l'écriture vaut
    mieux qu'un index fonctionnel : la recherche par nom reste une égalité
    simple, et la règle est vérifiable sans interroger PostgreSQL.
    Le nom tel que saisi est conservé dans `display_name`.
    """

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    username: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    email: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    password_hash: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="usager")
    #: Préférence de style, pas un droit. Voir `app.models.domain.UserProfile`.
    redaction_style: Mapped[str] = mapped_column(String(32), nullable=False, default="citizen")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (Index("ix_users_role", "role"),)

    def __repr__(self) -> str:  # pragma: no cover — confort de débogage
        return f"<User id={self.id!r} username={self.username!r} role={self.role!r}>"


# ── Documents ─────────────────────────────────────────────────────────────────

class Document(Base):
    """
    Table documents — chaque document ingéré dans le corpus.
    Correspond à l'entité TexteNormatif / Document de l'ontologie.
    """
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    file_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    source: Mapped[str] = mapped_column(String(512), nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="unknown")
    doc_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    institution: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    jurisdiction: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False, default="1.0")
    #: Date unique et ambiguë : elle ne dit pas laquelle des quatre elle porte.
    #: Conservée pour les documents déjà ingérés ; les colonnes ci-dessous la
    #: remplacent (action D04).
    date_document: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    # ── Provenance et dates distinctes (action D04) ───────────────────────────
    # Quatre dates se jouent, et les confondre fait dire au système des choses
    # fausses. `ingested_at` ci-dessous mesure le travail du système ; elle ne
    # dit **rien** de l'actualité juridique du texte, et l'en déduire est
    # l'inférence que l'action D04 interdit nommément.

    #: Empreinte du fichier reçu. Seule identité qui survive au renommage et
    #: au déplacement — c'est elle qui a permis au registre du corpus de
    #: retrouver 547 noms d'origine après classement.
    sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: Nom sous lequel le document est arrivé, avant toute normalisation.
    original_filename: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    #: Quand le fichier a été obtenu de sa source.
    accessed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    #: Quand l'acte a été pris. Extraite du préambule à l'ingestion.
    promulgated_on: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    #: Depuis quand il s'applique. Distincte de la précédente : un décret pris
    #: en décembre peut n'entrer en vigueur qu'au 1er janvier suivant.
    applicable_from: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    #: Texte que celui-ci modifie, s'il est présent au corpus. Permet de
    #: distinguer une version amendée de l'originale au lieu de les
    #: présenter comme deux textes sans lien.
    amends_document_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    #: Décalage constaté entre page du fichier et page imprimée, quand il est
    #: établi. Un PDF à page de garde et sommaire décale de deux ou trois.
    page_offset: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    ocr_used: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    extra_metadata: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    # Relations
    chunks: Mapped[list["Chunk"]] = relationship(
        "Chunk", back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_documents_language", "language"),
        Index("ix_documents_doc_type", "doc_type"),
        Index("ix_documents_institution", "institution"),
        Index("ix_documents_status", "status"),
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id!r} source={self.source!r}>"


# ── Chunks ────────────────────────────────────────────────────────────────────

class Chunk(Base):
    """
    Table chunks — segments de texte indexés dans Milvus + Elasticsearch.
    Provenance complète : source → page → chunk_index.
    """
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    doc_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    #: Page du **fichier**, telle que l'extracteur la numérote.
    page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    #: Numéro **imprimé** sur la page, quand il a pu être lu (action D04).
    #: Les deux diffèrent dès qu'un PDF comporte une page de garde : citer
    #: « p. 12 » envoie alors le lecteur à la page 8 de l'ouvrage. `None`
    #: signifie que la pagination n'a pas été lue — fréquent sur un scan — et
    #: le localisateur dit alors explicitement qu'il donne la page du fichier.
    printed_page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="unknown")
    chunk_strategy: Mapped[str] = mapped_column(String(32), default="fixed_size")
    # Référence citable (« Article 103 »), suffixée « (suite) » si héritée de
    # l'article précédent lors d'une continuation de page.
    article_ref: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    milvus_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    es_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    extra_metadata: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    # Relations
    document: Mapped["Document"] = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_doc_id", "doc_id"),
        Index("ix_chunks_language", "language"),
        Index("ix_chunks_milvus_id", "milvus_id"),
    )

    def __repr__(self) -> str:
        return f"<Chunk id={self.id!r} doc_id={self.doc_id!r} idx={self.chunk_index}>"


# ── Sessions ──────────────────────────────────────────────────────────────────

class Session(Base):
    """
    Table sessions — suivi des sessions utilisateur.
    Associe un user_id à un historique de requêtes.
    """
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    language: Mapped[str] = mapped_column(String(10), default="fr")
    profile_type: Mapped[str] = mapped_column(String(32), default="citizen")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_active: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    extra_data: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    # Relations
    query_logs: Mapped[list["QueryLog"]] = relationship(
        "QueryLog", back_populates="session", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_sessions_user_id", "user_id"),)


# ── Query Logs ────────────────────────────────────────────────────────────────

class QueryLog(Base):
    """
    Table query_logs — journal complet de chaque requête.
    Traçabilité C10 : requête, chunks récupérés, réponse, scores, latence.
    """
    __tablename__ = "query_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True
    )
    user_id: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(10), default="unknown")
    profile: Mapped[str] = mapped_column(String(32), default="citizen")
    intent: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    plan_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    retrieved_chunks_json: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    response_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    citations_json: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    score_conf: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    model_used: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    safety_flags: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Relations
    session: Mapped[Optional["Session"]] = relationship(
        "Session", back_populates="query_logs"
    )

    __table_args__ = (
        Index("ix_query_logs_session_id", "session_id"),
        Index("ix_query_logs_user_id", "user_id"),
        Index("ix_query_logs_created_at", "created_at"),
        Index("ix_query_logs_language", "language"),
    )


# ── Audit Events ──────────────────────────────────────────────────────────────

class AuditEvent(Base):
    """
    Table audit_events — événements d'audit horodatés et non modifiables.
    Conformité C10 : journalisation sécurisée de toutes les interactions.
    """
    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    session_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    payload_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    is_flagged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index("ix_audit_events_event_type", "event_type"),
        Index("ix_audit_events_session_id", "session_id"),
        Index("ix_audit_events_is_flagged", "is_flagged"),
        Index("ix_audit_events_created_at", "created_at"),
    )


# ── Fine-Tuning Jobs ──────────────────────────────────────────────────────────

class FinetuneJob(Base):
    """
    Table finetune_jobs — suivi des jobs d'entraînement fine-tuning.
    Un job = une session d'adaptation d'un modèle sur des documents.
    """
    __tablename__ = "finetune_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    target: Mapped[str] = mapped_column(String(32), nullable=False)   # "embedding" | "llm" | "reranker"
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    # pending | dataset_building | training | evaluating | completed | failed
    base_model: Mapped[str] = mapped_column(String(256), nullable=False)
    output_model_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    ollama_model_name: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    documents_count: Mapped[int] = mapped_column(Integer, default=0)
    dataset_size: Mapped[int] = mapped_column(Integer, default=0)
    epochs: Mapped[int] = mapped_column(Integer, default=3)
    batch_size: Mapped[int] = mapped_column(Integer, default=16)
    learning_rate: Mapped[float] = mapped_column(Float, default=2e-5)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    loss_history: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    logs: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    evaluations: Mapped[list["EvaluationComparison"]] = relationship(
        "EvaluationComparison", back_populates="job", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_finetune_jobs_status", "status"),
        Index("ix_finetune_jobs_target", "target"),
        Index("ix_finetune_jobs_is_active", "is_active"),
    )


# ── Evaluation Comparisons ────────────────────────────────────────────────────

class EvaluationComparison(Base):
    """
    Table evaluation_comparisons — résultats de comparaison entre modèles.
    Compare original vs fine-tuné vs modèles de référence mondiaux.
    """
    __tablename__ = "evaluation_comparisons"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("finetune_jobs.id", ondelete="CASCADE"), nullable=False
    )
    original_metrics: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    finetuned_metrics: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    reference_metrics: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    test_queries: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    sample_responses: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    job: Mapped["FinetuneJob"] = relationship("FinetuneJob", back_populates="evaluations")

    __table_args__ = (Index("ix_eval_comparisons_job_id", "job_id"),)


class SessionDocument(Base):
    """
    Document attaché à une conversation, et à elle seule.

    Distinct de `Document` : celui-ci nourrit le corpus global et devient
    visible de toutes les conversations ; celui-là ne quitte jamais la sienne.

    L'isolement est structurel et non conditionnel : ces documents ne sont
    écrits ni dans Milvus ni dans Elasticsearch. Un filtre `session_id` oublié
    dans un seul chemin de récupération suffirait sinon à faire apparaître la
    pièce jointe d'un utilisateur dans la réponse faite à un autre — un défaut
    qui ne s'annonce pas.
    """
    __tablename__ = "session_documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    #: Libellé cité dans les réponses ; par défaut le nom du fichier.
    source: Mapped[str] = mapped_column(String(512), nullable=False)
    language: Mapped[str] = mapped_column(String(10), default="unknown")
    doc_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    ocr_used: Mapped[bool] = mapped_column(Boolean, default=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    chunks: Mapped[list["SessionDocumentChunk"]] = relationship(
        "SessionDocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
    )


class SessionDocumentChunk(Base):
    """
    Un passage d'un document de conversation, avec son vecteur.

    Le vecteur est stocké ici plutôt que dans Milvus : une pièce jointe fait
    quelques dizaines de passages, une comparaison en mémoire est instantanée,
    et rien ne peut alors fuir vers le corpus partagé.
    """
    __tablename__ = "session_document_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("session_documents.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    article_ref: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    #: Vecteur d'embedding, sérialisé en JSON.
    embedding: Mapped[Optional[list[float]]] = mapped_column(JSON, nullable=True)

    document: Mapped["SessionDocument"] = relationship(
        "SessionDocument", back_populates="chunks"
    )


Index("ix_session_document_chunks_session", SessionDocumentChunk.session_id)
