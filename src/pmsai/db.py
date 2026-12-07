"""PostgreSQL connections. Admin for pipelines; read-only for LLM-generated SQL."""
from __future__ import annotations

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from . import config


def admin(autocommit: bool = False, vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(config.ADMIN_DATABASE_URL, autocommit=autocommit)
    if vector:
        register_vector(conn)
    return conn


def run_sql_file(conn: psycopg.Connection, path: Path) -> None:
    """Execute a .sql file (several statements) in one transaction."""
    with conn.cursor() as cur:
        cur.execute(path.read_text(encoding="utf-8"))
    conn.commit()
