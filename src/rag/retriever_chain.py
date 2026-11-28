"""Chain LangChain para consulta semântica com contexto recuperado via RAG."""

from __future__ import annotations

import logging
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
from src.rag.vector_store import VectorStoreBase

logger = logging.getLogger(__name__)

RETRIEVAL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Você é um especialista em migração de dados ERP. "
        "Use o contexto recuperado da documentação para responder com precisão. "
        "Se o contexto não for suficiente, indique isso claramente.",
    ),
    (
        "human",
        "Contexto da documentação:\n{context}\n\n"
        "Pergunta: {question}\n\n"
        "Resposta:",
    ),
])


class RetrieverChain:
    """Encadeia recuperação RAG com LLM para consultas semânticas."""

    def __init__(
        self,
        vector_store: VectorStoreBase,
        model_name: str | None = None,
        k: int = 4,
    ) -> None:
        """Inicializa a cadeia RAG conectando o banco de vetores e definindo o número de trechos k a recuperar."""
        self.vector_store = vector_store
        self.k = k
        self._llm = None
        self._model_name = model_name or config.OPENAI_MODEL

    def _get_llm(self) -> ChatOpenAI:
        """Instancia o modelo LLM da OpenAI para geração da resposta final."""
        if self._llm is None:
            if not config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY não configurada")
            self._llm = ChatOpenAI(
                model=self._model_name,
                api_key=config.OPENAI_API_KEY,
                temperature=0,
            )
        return self._llm

    def retrieve_context(self, query: str) -> str:
        """
        Recupera os trechos mais relevantes do vector store baseados na busca por similaridade vetorial.
        """
        chunks = self.vector_store.similarity_search(query, k=self.k)
        return "\n\n---\n\n".join(chunks) if chunks else "Nenhum contexto encontrado."

    def query(self, question: str) -> str:
        """
        Executa o pipeline RAG completo (Retrieve + Generate):
        1. Recupera o contexto da documentação;
        2. Alimenta o prompt do sistema com o contexto;
        3. Invoca o LLM para responder à dúvida sobre requisitos ou regras de negócio.
        """
        if config.OFFLINE_MODE:
            return self.retrieve_context(question)

        context = self.retrieve_context(question)
        chain = RETRIEVAL_PROMPT | self._get_llm() | StrOutputParser()
        try:
            return chain.invoke({"context": context, "question": question})
        except Exception as exc:
            logger.error("Erro na consulta RAG: %s", exc)
            return f"Erro na consulta: {exc}"

    def get_relevant_rules(self, topic: str) -> list[str]:
        """
        Retorna a lista de regras e requisitos textuais relevantes para um tópico específico (ex.: 'impostos', 'datas').
        """
        return self.vector_store.similarity_search(topic, k=self.k)
