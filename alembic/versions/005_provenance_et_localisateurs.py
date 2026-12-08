"""Provenance des textes et localisateurs exacts

Action D04 du plan d'audit. `documents` portait une seule date — `date_document`,
une chaîne qui ne disait pas laquelle des quatre elle était —, pas d'empreinte,
et un champ `version` valant « 1.0 » pour tous les documents.

Quatre dates se jouent, et les confondre fait dire au système des choses
fausses :

    accessed_at      quand le fichier a été obtenu de sa source
    ingested_at      quand le système l'a traité (déjà présente)
    promulgated_on   quand l'acte a été pris
    applicable_from  depuis quand il s'applique

`ingested_at` mesure le travail du système. Elle ne dit **rien** de l'actualité
juridique du texte, et l'en déduire est l'inférence que D04 interdit nommément :
un document ingéré hier peut être abrogé depuis dix ans.

`chunks.printed_page` sépare la page du fichier du numéro imprimé sur la page.
Un PDF de code commence par une page de garde et un sommaire : la page 12 du
fichier porte alors le numéro 8. Citer « p. 12 » envoie le lecteur à la mauvaise
page de l'ouvrage, citer « p. 8 » rend le passage introuvable dans le fichier.

Les colonnes sont toutes nullable et aucune n'est remplie par cette migration.
Les renseigner demande de réingérer les documents : l'empreinte exige le
fichier, les dates exigent le préambule, la page imprimée exige le texte de
chaque page. Inventer ces valeurs pour les documents déjà présents serait
exactement ce que l'action corrige — une provenance qui paraît établie et ne
l'est pas. `NULL` se lit « non établi », et c'est la vérité.

Revision ID: 005_provenance_et_localisateurs
Revises: 004_users_and_ownership
Create Date: 2026-12-08 00:00:00.000000
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "005_provenance_et_localisateurs"
down_revision: Union[str, None] = "004_users_and_ownership"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("sha256", sa.String(64), nullable=True))
    op.add_column(
        "documents", sa.Column("original_filename", sa.String(512), nullable=True)
    )
    op.add_column(
        "documents", sa.Column("accessed_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "documents",
        sa.Column("promulgated_on", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("applicable_from", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents", sa.Column("amends_document_id", sa.String(36), nullable=True)
    )
    op.add_column("documents", sa.Column("page_offset", sa.Integer(), nullable=True))

    # L'empreinte sert à reconnaître un document déjà présent : l'index la rend
    # interrogeable sans parcourir la table. Non unique à dessein — deux
    # entrées du même contenu sont une anomalie à constater, pas une insertion
    # à refuser au niveau du schéma.
    op.create_index("ix_documents_sha256", "documents", ["sha256"])
    # Retrouver les versions dérivées d'un texte.
    op.create_index("ix_documents_amends", "documents", ["amends_document_id"])

    op.add_column("chunks", sa.Column("printed_page", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("chunks", "printed_page")
    op.drop_index("ix_documents_amends", table_name="documents")
    op.drop_index("ix_documents_sha256", table_name="documents")
    for column in (
        "page_offset",
        "amends_document_id",
        "applicable_from",
        "promulgated_on",
        "accessed_at",
        "original_filename",
        "sha256",
    ):
        op.drop_column("documents", column)
