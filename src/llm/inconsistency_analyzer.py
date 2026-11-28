"""Análise semântica de inconsistências via LLM + RAG (item 10)."""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
from src.anonymization.anonymizer import anonymize_for_llm
from src.models import Inconsistency, Severity
from src.rag.retriever_chain import RetrieverChain

logger = logging.getLogger(__name__)

SEMANTIC_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Você é um analista de qualidade de dados especializado em migração ERP. "
        "Analise os dados fornecidos comparando com a documentação de requisitos. "
        "Identifique inconsistências SEMÂNTICAS (significado diferente entre origem e destino, "
        "regras de negócio violadas, campos com interpretação ambígua). "
        "NÃO reporte problemas puramente estruturais (encoding, delimitador) já cobertos por outras validações. "
        "Responda APENAS em JSON válido, array de objetos com campos: "
        "linha, coluna, tipo, descricao, valor_encontrado, valor_esperado, severidade, sugestao.",
    ),
    (
        "human",
        "Documentação de requisitos (contexto RAG):\n{context}\n\n"
        "Schema esperado:\n{schema}\n\n"
        "Amostra anonimizada dos dados:\n{data_sample}\n\n"
        "Colunas do arquivo: {columns}\n\n"
        "Retorne JSON array de inconsistências semânticas encontradas:",
    ),
])


class SemanticInconsistencyAnalyzer:
    """Analisa inconsistências semânticas usando LLM e RAG."""

    def __init__(self, retriever: RetrieverChain | None = None) -> None:
        """Inicializa o analisador semântico OpenAI integrando a cadeia de recuperação RAG."""
        self.retriever = retriever
        self._llm: ChatOpenAI | None = None

    def _get_llm(self) -> ChatOpenAI:
        """Instancia e configura o cliente ChatOpenAI sob demanda com temperatura zero."""
        if self._llm is None:
            if not config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY não configurada")
            self._llm = ChatOpenAI(
                model=config.OPENAI_MODEL,
                api_key=config.OPENAI_API_KEY,
                temperature=0,
            )
        return self._llm

    def analyze(
        self,
        df: pd.DataFrame,
        arquivo: str,
        expected_schema: dict[str, dict[str, Any]],
        focus_columns: list[str] | None = None,
    ) -> list[Inconsistency]:
        """
        Executa a análise semântica avançada utilizando os modelos GPT da OpenAI.
        
        Gera o prompt alimentado pelo contexto RAG e uma amostra previamente anonimizada
        (conforme LGPD), retornando as violações semânticas estruturadas em JSON.
        """
        if config.OFFLINE_MODE:
            logger.info("Modo offline: análise semântica ignorada")
            return []

        columns = focus_columns or list(df.columns)
        query = f"regras de negócio campos {', '.join(columns[:5])} migração ERP"
        context = ""
        if self.retriever:
            context = self.retriever.retrieve_context(query)
        else:
            context = "Documentação não indexada."

        payload = anonymize_for_llm(df=df, sample_rows=15)
        schema_str = json.dumps(expected_schema, ensure_ascii=False, indent=2)

        chain = SEMANTIC_PROMPT | self._get_llm() | StrOutputParser()

        try:
            response = chain.invoke({
                "context": context,
                "schema": schema_str,
                "data_sample": json.dumps(payload.get("dataframe_sample", []), ensure_ascii=False),
                "columns": ", ".join(columns),
            })
            return self._parse_response(response, arquivo)
        except Exception as exc:
            logger.error("Erro na análise semântica: %s", exc)
            return [
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=None,
                    tipo="erro_llm",
                    descricao=f"Falha na análise semântica: {exc}",
                    severidade=Severity.LOW.value,
                    fonte="semantico",
                )
            ]

    def _parse_response(self, response: str, arquivo: str) -> list[Inconsistency]:
        """
        Processa a resposta textual do modelo OpenAI, validando a estrutura do JSON.
        
        Converte cada item retornado em instâncias de Inconsistency com severidades e tipos adequados.
        """
        issues: list[Inconsistency] = []

        # Extrai JSON da resposta (pode vir com markdown)
        text = response.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]

        try:
            data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("inconsistencias", data.get("issues", [data]))
            if not isinstance(data, list):
                return issues

            for item in data:
                if not isinstance(item, dict):
                    continue
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=item.get("linha"),
                        coluna=item.get("coluna"),
                        tipo=item.get("tipo", "divergencia_semantica"),
                        descricao=item.get("descricao", "Divergência semântica detectada"),
                        valor_encontrado=item.get("valor_encontrado"),
                        valor_esperado=item.get("valor_esperado"),
                        severidade=item.get("severidade", Severity.MEDIUM.value),
                        sugestao=item.get("sugestao"),
                        fonte="semantico",
                    )
                )
        except json.JSONDecodeError as exc:
            logger.warning("Resposta LLM não é JSON válido: %s", exc)
            if "semântic" in response.lower() or "diverg" in response.lower():
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=None,
                        coluna=None,
                        tipo="divergencia_semantica",
                        descricao=response[:300],
                        severidade=Severity.MEDIUM.value,
                        fonte="semantico",
                    )
                )

        logger.info("Análise semântica: %d inconsistências em %s", len(issues), arquivo)
        return issues
