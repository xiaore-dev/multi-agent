"""数据库连接和初始化。"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from app.core.config import get_settings


class Database:
    """SQLite 数据库管理器。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        """Initialize database manager.

        Args:
            db_path: Path to SQLite database file. If None, uses config default.
        """
        if db_path is None:
            settings = get_settings()
            # Default to data directory in project root
            db_path = Path("data/agenthub.db")
        
        self.db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None

    def _ensure_db_directory(self) -> None:
        """Ensure the database directory exists."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        """Create or get database connection.

        Returns:
            SQLite connection object.
        """
        if self._connection is None:
            self._ensure_db_directory()
            self._connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
            )
            self._connection.row_factory = sqlite3.Row
        return self._connection

    def close(self) -> None:
        """Close database connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @contextmanager
    def session(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager for database session with automatic commit/rollback.

        Yields:
            Database connection.
        """
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute SQL statement.

        Args:
            sql: SQL statement.
            params: Statement parameters.

        Returns:
            Cursor object.
        """
        conn = self.connect()
        return conn.execute(sql, params)

    def executescript(self, script: str) -> None:
        """Execute SQL script.

        Args:
            script: SQL script with multiple statements.
        """
        conn = self.connect()
        conn.executescript(script)
        conn.commit()

    def init_schema(self) -> None:
        """Initialize database schema."""
        schema = """
        -- Sessions table
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        -- Messages table
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        );

        -- Index for faster message lookup by session
        CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
        """
        self.executescript(schema)


# Global database instance
_db: Database | None = None


def get_database() -> Database:
    """Get or create global database instance.

    Returns:
        Database instance.
    """
    global _db
    if _db is None:
        _db = Database()
    return _db


def close_database() -> None:
    """Close global database connection."""
    global _db
    if _db is not None:
        _db.close()
        _db = None
