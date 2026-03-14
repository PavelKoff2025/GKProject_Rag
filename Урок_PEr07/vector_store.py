"""
Обёртка над EmbeddingStore для более явной работы с "векторным хранилищем".

Этот модуль служит тонким слоем над `embeddings.EmbeddingStore`, чтобы
код, который оперирует понятием "vector store", имел отдельный, понятный
интерфейс и не зависел напрямую от реализации на ChromaDB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

from embeddings import EmbeddingStore


@dataclass
class VectorStoreConfig:
    """
    Конфигурация для векторного хранилища.
    """

    collection_name: str = "rag_documents"
    persist_directory: str = "./chroma_db"
    embedding_model: str = "text-embedding-3-small"
    api_key: Optional[str] = None


class VectorStore:
    """
    Высокоуровневый фасад над `EmbeddingStore`.
    """

    def __init__(self, config: Optional[VectorStoreConfig] = None) -> None:
        self.config = config or VectorStoreConfig()
        self._store = EmbeddingStore(
            collection_name=self.config.collection_name,
            persist_directory=self.config.persist_directory,
            embedding_model=self.config.embedding_model,
            api_key=self.config.api_key,
        )

    def add_documents(self, documents: List[Tuple[str, str]]) -> None:
        """
        Проксирует добавление документов во внутренний EmbeddingStore.
        """
        self._store.add_documents(documents)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        """
        Выполняет семантический поиск по документам.
        """
        return self._store.search(query, top_k=top_k)

    def clear(self) -> None:
        """
        Очищает коллекцию документов.
        """
        self._store.clear_collection()

    @property
    def raw_store(self) -> EmbeddingStore:
        """
        Доступ к исходному EmbeddingStore при необходимости.
        """
        return self._store

