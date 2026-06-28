"""add files.expires_at (OpenAI FileObject optional)

Revision ID: 0002_files_expires_at
Revises: 0001_init
Create Date: 2026-06-28 00:00:00.000000

Nullable column; v1 never populates it but the OpenAI SDK's ``FileObject``
type includes the optional, so the wire shape round-trips it byte-for-byte.
Downgrade drops the column.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_files_expires_at"
down_revision: str | None = "0001_init"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "files",
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("files", "expires_at")
