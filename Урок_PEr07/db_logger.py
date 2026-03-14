"""
Простой модуль для логирования работы RAG-ассистента в SQLite.

Основная цель — сохранять историю взаимодействий:
- вопрос пользователя
- полученный ответ
- флаг, был ли ответ из кеша
- количество найденных фрагментов векторного поиска
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Tuple


@dataclass
class DBLoggerConfig:
    """
    Конфигурация логера.

    Attributes:
        db_path: Путь к файлу SQLite-базы.
    """

    db_path: Path = Path("rag_logs.db")


class DBLogger:
    """
    Логер, который записывает события в SQLite-базу.

    Использование:

        logger = DBLogger()
        logger.log_interaction(
            query="Вопрос пользователя",
            answer="Ответ ассистента",
            is_cached=False,
            search_results=[("текст чанка", "source.txt", 0.1)],
        )
    """

    def __init__(self, config: Optional[DBLoggerConfig] = None) -> None:
        self.config = config or DBLoggerConfig()
        self._ensure_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.config.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _ensure_db(self) -> None:
        """
        Создает таблицу для логов, если её ещё нет.
        """
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    is_cached INTEGER NOT NULL,
                    search_results_count INTEGER NOT NULL,
                    search_results_json TEXT,
                    user_id TEXT,
                    response_time_ms INTEGER
                )
                """
            )
            # Миграция: добавить колонки, если их ещё нет (старые БД)
            for col in ("user_id", "response_time_ms"):
                try:
                    conn.execute(f"ALTER TABLE interactions ADD COLUMN {col} {'TEXT' if col == 'user_id' else 'INTEGER'}")
                except sqlite3.OperationalError:
                    pass

    def log_interaction(
        self,
        query: str,
        answer: str,
        *,
        is_cached: bool,
        search_results: Optional[
            Iterable[Tuple[str, str, float]]
        ] = None,
        user_id: Optional[str] = None,
        response_time_ms: Optional[int] = None,
    ) -> None:
        """
        Логирует одно взаимодействие с ассистентом.

        Args:
            query: Вопрос пользователя.
            answer: Ответ ассистента.
            is_cached: True, если ответ взят из кеша.
            search_results: Итерация из (chunk_text, source, distance).
            user_id: Идентификатор пользователя (например, Telegram user id).
            response_time_ms: Время ответа в миллисекундах.
        """
        results_list = list(search_results or [])

        payload = [
            {
                "chunk": chunk,
                "source": source,
                "distance": distance,
            }
            for chunk, source, distance in results_list
        ]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interactions (
                    created_at,
                    query,
                    answer,
                    is_cached,
                    search_results_count,
                    search_results_json,
                    user_id,
                    response_time_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.utcnow().isoformat(timespec="seconds"),
                    query,
                    answer,
                    1 if is_cached else 0,
                    len(results_list),
                    json.dumps(payload, ensure_ascii=False),
                    user_id,
                    response_time_ms,
                ),
            )

    def get_stats(self) -> dict:
        """
        Возвращает агрегированную статистику по логам.
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            total = conn.execute("SELECT COUNT(*) AS c FROM interactions").fetchone()["c"]
            from_cache = conn.execute("SELECT COUNT(*) AS c FROM interactions WHERE is_cached = 1").fetchone()["c"]
            unique = conn.execute(
                "SELECT COUNT(DISTINCT user_id) AS c FROM interactions WHERE user_id IS NOT NULL"
            ).fetchone()["c"]
            avg_row = conn.execute(
                "SELECT AVG(response_time_ms) AS a FROM interactions WHERE response_time_ms IS NOT NULL"
            ).fetchone()
        avg_ms = int(avg_row["a"]) if avg_row["a"] is not None else 0
        return {
            "total_requests": total,
            "from_cache": from_cache,
            "unique_users": unique,
            "avg_response_time_ms": avg_ms,
        }

    def get_logs_csv(self) -> str:
        """
        Возвращает все записи логов в формате CSV (с заголовком).
        """
        import csv
        import io
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                "SELECT id, created_at, query, answer, is_cached, search_results_count FROM interactions ORDER BY id"
            )
            rows = cur.fetchall()
        out = io.StringIO()
        writer = csv.writer(out, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["id", "created_at", "query", "answer", "is_cached", "search_results_count"])
        for row in rows:
            writer.writerow([
                row["id"],
                row["created_at"],
                row["query"],
                row["answer"],
                row["is_cached"],
                row["search_results_count"],
            ])
        return out.getvalue()

