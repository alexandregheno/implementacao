"""RAG local por palavras-chave — sem embeddings nem APIs pagas."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> set[str]:
    """
    Segmenta o texto em um conjunto de palavras normalizadas em minúsculas (stop-words mínimas ignoradas).
    
    Utilizado para cálculo de sobreposição léxica rápida sem custo computacional de embeddings.
    """
    return {t.lower() for t in re.findall(r"\w+", text) if len(t) > 2}


def _split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Divide documentos longos em fragmentos (chunks) menores preservando a coerência semântica de seções e parágrafos.
    
    Aplica sobreposição (overlap) para não perder o contexto entre as bordas de dois trechos adjacentes.
    """
    sections = re.split(r"\n(?=#{1,3}\s)", text)
    chunks: list[str] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if len(section) <= chunk_size:
            chunks.append(section)
            continue
        paragraphs = section.split("\n\n")
        current = ""
        for para in paragraphs:
            if len(current) + len(para) + 2 <= chunk_size:
                current = f"{current}\n\n{para}".strip() if current else para
            else:
                if current:
                    chunks.append(current)
                if len(para) > chunk_size:
                    for i in range(0, len(para), chunk_size - overlap):
                        chunks.append(para[i : i + chunk_size])
                    current = ""
                else:
                    current = para
        if current:
            chunks.append(current)
    return chunks


class LocalKnowledgeBase:
    """Base de conhecimento local em memória para busca RAG léxica (sem dependência de APIs externas)."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        """Inicializa a base com tamanhos de chunk e sobreposição configuráveis."""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunks: list[str] = []
        self._metadatas: list[dict[str, Any]] = []

    def index_documents(self, documents: dict[str, str]) -> int:
        """
        Processa e indexa todos os manuais e requisitos fornecidos dividindo-os em chunks.
        
        Retorna o total de trechos indexados na base.
        """
        self._chunks.clear()
        self._metadatas.clear()
        for doc_name, content in documents.items():
            for i, chunk in enumerate(_split_into_chunks(content, self.chunk_size, self.chunk_overlap)):
                self._chunks.append(chunk)
                self._metadatas.append({"source": doc_name, "chunk_id": i})
        logger.info("RAG local: %d chunks indexados (sem API)", len(self._chunks))
        return len(self._chunks)

    def similarity_search(self, query: str, k: int = 4) -> list[str]:
        """
        Busca os k trechos da documentação com maior sobreposição léxica em relação à consulta.
        
        Ordena os fragmentos pela relevância de palavras-chave para injetar contexto na IA ou no validador local.
        """
        if not self._chunks:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return self._chunks[:k]

        scored: list[tuple[float, str]] = []
        for chunk in self._chunks:
            chunk_tokens = _tokenize(chunk)
            if not chunk_tokens:
                continue
            overlap = len(query_tokens & chunk_tokens)
            score = overlap / len(query_tokens)
            scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [chunk for score, chunk in scored[:k] if score > 0] or [c for _, c in scored[:k]]


class LocalRetriever:
    """Interface de recuperação de contexto para abastecer os analisadores semânticos."""

    def __init__(self, knowledge_base: LocalKnowledgeBase, k: int = 4) -> None:
        """Inicializa o retriever conectado à base local."""
        self.kb = knowledge_base
        self.k = k

    def retrieve_context(self, query: str) -> str:
        """
        Recupera e concatena os trechos mais relevantes da documentação para servir de contexto explicativo.
        """
        chunks = self.kb.similarity_search(query, k=self.k)
        return "\n\n---\n\n".join(chunks) if chunks else "Nenhum contexto encontrado."

    def get_relevant_rules(self, topic: str) -> list[str]:
        """Retorna regras relevantes para um tópico."""
        return self.kb.similarity_search(topic, k=self.k)
