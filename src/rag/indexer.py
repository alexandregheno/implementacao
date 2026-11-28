"""Indexação de documentos: chunking, embeddings e upsert no vector store."""

from __future__ import annotations

import logging
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

import config
from src.rag.vector_store import VectorStoreBase, create_vector_store

logger = logging.getLogger(__name__)


class KnowledgeIndexer:
    """Indexa a base de conhecimento para recuperação RAG vetorial densa."""

    def __init__(
        self,
        vector_store: VectorStoreBase | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        """Inicializa o indexador configurando o divisor de texto recursivo e o repositório vetorial."""
        self.chunk_size = chunk_size or config.RAG_CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.RAG_CHUNK_OVERLAP
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self._embeddings = None
        self._vector_store = vector_store

    def _get_embeddings(self) -> OpenAIEmbeddings:
        """Instancia sob demanda o modelo de embeddings da OpenAI para vetorização textual."""
        if self._embeddings is None:
            if not config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY não configurada para embeddings")
            self._embeddings = OpenAIEmbeddings(
                model=config.OPENAI_EMBEDDING_MODEL,
                api_key=config.OPENAI_API_KEY,
            )
        return self._embeddings

    def _get_vector_store(self) -> VectorStoreBase:
        """Instancia sob demanda o banco de vetores configurado (FAISS local ou Pinecone cloud)."""
        if self._vector_store is None:
            self._vector_store = create_vector_store(
                backend=config.VECTOR_STORE_BACKEND,
                embeddings=self._get_embeddings(),
                pinecone_api_key=config.PINECONE_API_KEY,
                pinecone_index=config.PINECONE_INDEX_NAME,
            )
        return self._vector_store

    def index_documents(self, documents: dict[str, str]) -> int:
        """
        Segmenta a documentação em pedaços (chunks), gera os embeddings e armazena os vetores no repositório.
        
        Retorna a quantidade total de chunks indexados.
        """
        all_chunks: list[str] = []
        all_metadata: list[dict[str, Any]] = []

        for doc_name, content in documents.items():
            chunks = self._splitter.split_text(content)
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({"source": doc_name, "chunk_id": i})

        if not all_chunks:
            logger.warning("Nenhum chunk gerado para indexação")
            return 0

        try:
            store = self._get_vector_store()
            store.add_documents(all_chunks, all_metadata)
            logger.info("Indexados %d chunks de %d documentos", len(all_chunks), len(documents))
            return len(all_chunks)
        except Exception as exc:
            logger.error("Erro na indexação RAG: %s", exc)
            raise

    def get_vector_store(self) -> VectorStoreBase:
        """Retorna instância do vector store."""
        return self._get_vector_store()
