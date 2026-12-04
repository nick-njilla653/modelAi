"""Comptes authentifiés et propriété des conversations

Action M01 du plan d'audit. L'application n'avait aucune table de comptes :
l'identité se résumait à un `user_id` fourni par le client, que rien ne
vérifiait et que `sessions.user_id` n'enregistrait même pas — la colonne
existait et restait NULL pour toutes les conversations.

Deux colonnes distinctes sur `users`, parce que le mot « profil » confondait
deux notions :

  — `role` est un droit : ce que le compte peut atteindre (usager,
    gestionnaire, administrateur). Son titulaire ne le choisit pas ;
  — `redaction_style` est une préférence d'écriture, que son titulaire change
    quand il veut. Elle n'accorde aucun accès.

Les conversations déjà présentes gardent `user_id` à NULL. Elles ne sont
**pas** attribuées à un compte : personne ne peut dire à qui elles
appartenaient, et les donner au premier administrateur créé serait inventer
une provenance. Le contrôle de propriété les traite comme celles d'autrui,
donc inaccessibles par l'API — ce qui est le comportement voulu pour des
conversations sans propriétaire vérifiable. Elles restent lisibles en base
pour l'audit.

Revision ID: 004_users_and_ownership
Revises: 003_session_documents
Create Date: 2026-12-04 00:00:00.000000
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "004_users_and_ownership"
down_revision: Union[str, None] = "003_session_documents"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(36), primary_key=True),
        # Enregistré en minuscules : l'unicité porte sur la forme normalisée,
        # sinon « Nicol » et « nicol » seraient deux comptes pour la base et un
        # seul pour qui s'y connecte.
        sa.Column("username", sa.String(128), nullable=False, unique=True),
        sa.Column("display_name", sa.String(256), nullable=True),
        sa.Column("email", sa.String(256), nullable=True),
        # Nullable : un compte peut exister sans mot de passe utilisable, et
        # l'authentification refuse alors — plutôt qu'une empreinte factice
        # qui donnerait l'illusion d'un secret.
        sa.Column("password_hash", sa.String(256), nullable=True),
        sa.Column("role", sa.String(32), nullable=False, server_default="usager"),
        sa.Column(
            "redaction_style", sa.String(32), nullable=False, server_default="citizen"
        ),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_users_role", "users", ["role"])

    # `sessions.user_id` et `query_logs.user_id` existent déjà (migration 001)
    # et ne changent pas de forme. Ils deviennent seulement renseignés : la
    # route de requête y inscrit l'identité du jeton, et le contrôle de
    # propriété s'appuie dessus.


def downgrade() -> None:
    op.drop_index("ix_users_role", table_name="users")
    op.drop_table("users")
