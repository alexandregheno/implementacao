"""Análise semântica local baseada em regras + RAG por palavras-chave (sem custo)."""

from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

from src.models import Inconsistency, Severity
from src.rag.local_retriever import LocalRetriever

logger = logging.getLogger(__name__)

# Padrões de regras semânticas extraídas da documentação de requisitos
SEMANTIC_RULE_PATTERNS = [
    {
        "id": "valor_liquido_impostos",
        "column_hints": ["valor_total", "valor", "total"],
        "doc_keywords": ["impostos", "líquido", "liquido", "bruto", "icms"],
        "schema_keywords": ["líquido", "liquido", "sem impostos"],
        "tipo": "divergencia_semantica",
        "descricao": (
            "Campo '{coluna}' no legado pode incluir impostos (valor bruto); "
            "no destino representa valor líquido sem impostos"
        ),
        "valor_esperado": "Valor líquido sem impostos (conforme documentação)",
        "sugestao": (
            "Confirmar com o cliente se os valores incluem impostos e aplicar "
            "regra de conversão para valor líquido"
        ),
        "severidade": Severity.MEDIUM.value,
    },
    {
        "id": "cpf_cnpj_sem_mascara",
        "column_hints": ["cpf", "cnpj", "cpf_cnpj", "documento"],
        "doc_keywords": ["sem máscara", "sem mascara", "remover pontuação", "pontos, traços"],
        "schema_keywords": ["sem máscara", "sem mascara", "dígitos", "formatação", "cpf", "cnpj"],
        "tipo": "divergencia_semantica",
        "descricao": (
            "Campo '{coluna}' deve conter CPF/CNPJ sem máscara no destino; "
            "arquivo legado pode usar formatação pontuada"
        ),
        "valor_esperado": "CPF/CNPJ apenas dígitos",
        "sugestao": "Remover pontuação na conversão e validar dígitos verificadores",
        "severidade": Severity.MEDIUM.value,
    },
    {
        "id": "unificacao_duplicados",
        "column_hints": ["pessoa", "cpf", "cnpj", "nome", "cpf_cnpj", "nome_cliente"],
        "doc_keywords": ["unific", "duplicad", "mesmo cpf", "mesmo cnpj"],
        "schema_keywords": [],
        "tipo": "regra_negocio",
        "descricao": (
            "Documentação exige unificação de cadastros duplicados por CPF/CNPJ; "
            "verificar se registros repetidos serão consolidados na migração"
        ),
        "valor_esperado": "Um registro por CPF/CNPJ",
        "sugestao": "Aplicar regra de unificação mantendo cadastro mais recente",
        "severidade": Severity.HIGH.value,
    },
]


def _column_matches_hint(column: str, hints: list[str]) -> bool:
    """Verifica se o nome da coluna coincide com alguma das palavras-chave esperadas."""
    col_lower = column.lower().replace(" ", "_")
    return any(h in col_lower for h in hints)


def _context_supports_rule(context: str, doc_keywords: list[str]) -> bool:
    """Verifica se o contexto RAG recuperado dos manuais contém os termos que fundamentam a regra de negócio."""
    ctx_lower = context.lower()
    return any(kw.lower() in ctx_lower for kw in doc_keywords)


def _schema_supports_rule(
    column: str,
    expected_schema: dict[str, dict[str, Any]],
    schema_keywords: list[str],
) -> bool:
    """Verifica se a descrição do campo no schema corrobora a exigência da regra."""
    if not schema_keywords:
        return True
    for field, spec in expected_schema.items():
        if _column_matches_hint(column, [field]) or column == field:
            desc = str(spec.get("descricao", "")).lower()
            if any(kw.lower() in desc for kw in schema_keywords):
                return True
    return False


def _column_has_masked_documents(df: pd.DataFrame, column: str) -> bool:
    """Verifica se a coluna contém CPFs ou CNPJs formatados com pontuação (máscara)."""
    pattern = re.compile(r"\d{3}\.\d{3}\.\d{3}-\d{2}|\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}")
    for val in df[column]:
        if val and pattern.search(str(val)):
            return True
    return False


def _count_duplicate_business_keys(df: pd.DataFrame, hints: list[str]) -> int:
    """Conta a ocorrência de cadastros duplicados considerando chaves de negócio (ex.: CPF, CNPJ, nome)."""
    cols = [c for c in df.columns if _column_matches_hint(c, hints)]
    if not cols:
        return 0
    return max(int(df[col].duplicated(keep=False).sum()) for col in cols)


class LocalSemanticAnalyzer:
    """
    Motor de validação semântica heurístico e offline (zero custo de API).
    
    Combina recuperação RAG léxica (palavras-chave em manuais) com regras conceituais pré-definidas
    para identificar divergências semânticas típicas em migrações ERP.
    """

    def __init__(self, retriever: LocalRetriever | None = None) -> None:
        """Inicializa o analisador conectando o retriever léxico local."""
        self.retriever = retriever

    def analyze(
        self,
        df: pd.DataFrame,
        arquivo: str,
        expected_schema: dict[str, dict[str, Any]],
        focus_columns: list[str] | None = None,
    ) -> list[Inconsistency]:
        """
        Executa a análise semântica local baseada em regras de negócio contra o contexto dos manuais.
        
        Verifica:
        1. Necessidade de unificação de duplicidades por CPF/CNPJ;
        2. Presença de máscaras em documentos onde o destino exige apenas dígitos;
        3. Divergência entre valores com impostos (bruto) vs. líquidos sem impostos.
        """
        columns = focus_columns or list(df.columns)
        query = f"regras de negócio campos {', '.join(columns[:5])} migração ERP valor impostos"
        semantic_query = "CPF CNPJ máscara unificação duplicados valor líquido impostos migração"
        context = ""
        if self.retriever:
            context = self.retriever.retrieve_context(query)
            rule_context = self.retriever.retrieve_context(semantic_query)
            if rule_context and rule_context not in context:
                context = f"{context}\n\n---\n\n{rule_context}" if context else rule_context

        issues: list[Inconsistency] = []
        seen: set[str] = set()

        for rule in SEMANTIC_RULE_PATTERNS:
            if not _context_supports_rule(context, rule["doc_keywords"]):
                continue

            if rule["id"] == "unificacao_duplicados":
                dup_hints = ["pessoa", "cpf", "cnpj", "nome", "cpf_cnpj", "nome_cliente"]
                if _count_duplicate_business_keys(df, dup_hints) == 0:
                    continue
                rule_id = rule["id"]
                if rule_id in seen:
                    continue
                seen.add(rule_id)
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=None,
                        coluna=None,
                        tipo=rule["tipo"],
                        descricao=rule["descricao"],
                        valor_esperado=rule["valor_esperado"],
                        severidade=rule["severidade"],
                        sugestao=rule["sugestao"],
                        fonte="semantico_local",
                    )
                )
                continue

            matched_cols = [
                c for c in columns
                if _column_matches_hint(c, rule["column_hints"])
            ]
            if not matched_cols:
                continue

            for col in matched_cols:
                if not _schema_supports_rule(col, expected_schema, rule["schema_keywords"]):
                    continue

                rule_id = f"{rule['id']}:{col}"
                if rule_id in seen:
                    continue

                if rule["id"] == "cpf_cnpj_sem_mascara":
                    if not _column_has_masked_documents(df, col):
                        continue
                elif rule["id"] == "valor_liquido_impostos":
                    if col not in df.columns:
                        continue
                    has_values = any(str(v).strip() for v in df[col])
                    if not has_values:
                        continue

                seen.add(rule_id)
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=None,
                        coluna=col,
                        tipo=rule["tipo"],
                        descricao=rule["descricao"].format(coluna=col),
                        valor_esperado=rule["valor_esperado"],
                        severidade=rule["severidade"],
                        sugestao=rule["sugestao"],
                        fonte="semantico_local",
                    )
                )

        # Extrai alertas explícitos do contexto (ex.: linhas com **ATENÇÃO**)
        for match in re.finditer(r"\*\*ATENÇÃO\*\*[^`\n]*`(\w+)`", context, re.IGNORECASE):
            field = match.group(1)
            if field in df.columns:
                key = f"atencao:{field}"
                if key not in seen:
                    seen.add(key)
                    issues.append(
                        Inconsistency(
                            arquivo=arquivo,
                            linha=None,
                            coluna=field,
                            tipo="divergencia_semantica",
                            descricao=(
                                f"Documentação alerta sobre interpretação divergente do campo '{field}' "
                                "entre sistema legado e ERP destino"
                            ),
                            severidade=Severity.MEDIUM.value,
                            sugestao="Revisar seção de divergência semântica na documentação de requisitos",
                            fonte="semantico_local",
                        )
                    )

        logger.info("Análise semântica local: %d inconsistências em %s", len(issues), arquivo)
        return issues
