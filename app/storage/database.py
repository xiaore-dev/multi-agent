"""数据库连接和初始化。"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from app.core.config import get_settings


class Database:
    """SQLite 数据库管理器。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        """初始化数据库管理器。

        Args:
            db_path: SQLite 数据库文件路径。如果为 None，使用配置默认值。
        """
        if db_path is None:
            settings = get_settings()
            # 默认使用项目根目录的 data 目录
            db_path = Path("data/agenthub.db")
        
        self.db_path = Path(db_path)
        self._connection: sqlite3.Connection | None = None

    def _ensure_db_directory(self) -> None:
        """确保数据库目录存在。"""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        """创建或获取数据库连接。

        Returns:
            SQLite 连接对象。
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
        """关闭数据库连接。"""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @contextmanager
    def session(self) -> Generator[sqlite3.Connection, None, None]:
        """数据库会话上下文管理器，自动提交/回滚。

        Yields:
            数据库连接。
        """
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """执行 SQL 语句。

        Args:
            sql: SQL 语句。
            params: 语句参数。

        Returns:
            Cursor 对象。
        """
        conn = self.connect()
        return conn.execute(sql, params)

    def executescript(self, script: str) -> None:
        """执行 SQL 脚本。

        Args:
            script: 包含多条语句的 SQL 脚本。
        """
        conn = self.connect()
        conn.executescript(script)
        conn.commit()

    def init_schema(self) -> None:
        """初始化数据库模式。"""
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
    """关闭全局数据库连接。"""
    global _db
    if _db is not None:
        _db.close()
        _db = None
