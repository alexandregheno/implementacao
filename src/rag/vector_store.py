"""Interface abstrata e implementações de vector store."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class VectorStoreBase(ABC):
    """Interface abstrata para bancos vetoriais (Pinecone, FAISS, Chroma)."""

    @abstractmethod
    def add_documents(self, texts: list[str], metadatas: list[dict[str, Any]] | None = None) -> None:
        """Indexa documentos no vector store."""

    @abstractmethod
    def similarity_search(self, query: str, k: int = 4) -> list[str]:
        """Busca documentos similares à query."""

    @abstractmethod
    def clear(self) -> None:
        """Remove todos os documentos indexados."""


class FAISSVectorStore(VectorStoreBase):
    """Implementação local com FAISS (sem Pinecone)."""

    def __init__(self, embeddings: Any) -> None:
        self._embeddings = embeddings
        self._vectorstore: Any = None
        self._texts: list[str] = []

    def add_documents(self, texts: list[str], metadatas: list[dict[str, Any]] | None = None) -> None:
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document

        docs = [
            Document(page_content=t, metadata=m or {})
            for t, m in zip(texts, metadatas or [{}] * len(texts))
        ]
        if self._vectorstore is None:
            self._vectorstore = FAISS.from_documents(docs, self._embeddings)
        else:
            self._vectorstore.add_documents(docs)
        self._texts.extend(texts)
        logger.info("FAISS: %d documentos indexados", len(texts))

    def similarity_search(self, query: str, k: int = 4) -> list[str]:
        if self._vectorstore is None:
            return []
        results = self._vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in results]

    def clear(self) -> None:
        self._vectorstore = None
        self._texts = []


class PineconeVectorStore(VectorStoreBase):
    """Implementação com Pinecone."""

    def __init__(self, embeddings: Any, index_name: str, api_key: str) -> None:
        self._embeddings = embeddings
        self._index_name = index_name
        self._api_key = api_key
        self._vectorstore: Any = None

    def _ensure_index(self) -> None:
        from pinecone import Pinecone, ServerlessSpec
        from langchain_community.vectorstores import Pinecone as LangchainPinecone

        pc = Pinecone(api_key=self._api_key)
        if self._index_name not in [idx.name for idx in pc.list_indexes()]:
            pc.create_index(
                name=self._index_name,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self._index = pc.Index(self._index_name)
        self._vectorstore = LangchainPinecone(self._index, self._embeddings.embed_query, "text")

    def add_documents(self, texts: list[str], metadatas: list[dict[str, Any]] | None = None) -> None:
        from langchain_core.documents import Document

        self._ensure_index()
        docs = [
            Document(page_content=t, metadata=m or {})
            for t, m in zip(texts, metadatas or [{}] * len(texts))
        ]
        if self._vectorstore is None:
            from langchain_community.vectorstores import Pinecone as LangchainPinecone
            self._vectorstore = LangchainPinecone.from_documents(docs, self._embeddings, index_name=self._index_name)
        else:
            self._vectorstore.add_documents(docs)
        logger.info("Pinecone: %d documentos indexados", len(texts))

    def similarity_search(self, query: str, k: int = 4) -> list[str]:
        self._ensure_index()
        if self._vectorstore is None:
            return []
        results = self._vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in results]

    def clear(self) -> None:
        self._vectorstore = None


def create_vector_store(
    backend: str,
    embeddings: Any,
    pinecone_api_key: str = "",
    pinecone_index: str = "",
) -> VectorStoreBase:
    """
    Fábrica (Factory) que instancia a implementação adequada de banco vetorial.
    
    Permite alternar de forma transparente entre FAISS (armazenamento vetorial local em memória, sem custos)
    e Pinecone (banco vetorial gerenciado em nuvem).
    """
    if backend == "pinecone" and pinecone_api_key:
        return PineconeVectorStore(embeddings, pinecone_index, pinecone_api_key)
    return FAISSVectorStore(embeddings)
