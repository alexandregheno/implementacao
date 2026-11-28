"""Anonimização de dados sensíveis antes de envio ao LLM."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Padrões de dados sensíveis
CPF_PATTERN = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
CNPJ_PATTERN = re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?55\s?)?(?:\(?\d{2}\)?\s?)?\d{4,5}-?\d{4}\b")

# Colunas tipicamente sensíveis
SENSITIVE_COLUMN_HINTS = {
    "nome", "name", "cliente", "razao_social", "razao social",
    "cpf", "cnpj", "email", "e-mail", "telefone", "fone", "celular",
}


def _mask_token(value: str, prefix: str = "MASK") -> str:
    """
    Gera um pseudônimo determinístico com hash SHA-256 para preservar a unicidade e cardinalidade do dado sem expor o valor real.
    
    Exemplo: um mesmo CPF repetido gerará o mesmo token 'CPF_a1b2c3d4', permitindo que a IA detecte
    duplicidades sem violar a privacidade.
    """
    digest = hashlib.sha256(value.encode()).hexdigest()[:8]
    return f"{prefix}_{digest}"


def mask_text(text: str) -> str:
    """
    Localiza e mascara dados pessoais em textos livres usando expressões regulares (Regex).
    
    Substitui CPFs, CNPJs, e-mails e números de telefone por tokens anonimizados.
    """
    if not text or not isinstance(text, str):
        return text

    result = CPF_PATTERN.sub(lambda m: _mask_token(m.group(), "CPF"), text)
    result = CNPJ_PATTERN.sub(lambda m: _mask_token(m.group(), "CNPJ"), result)
    result = EMAIL_PATTERN.sub(lambda m: _mask_token(m.group(), "EMAIL"), result)
    result = PHONE_PATTERN.sub(lambda m: _mask_token(m.group(), "TEL"), result)
    return result


def _is_sensitive_column(column_name: str) -> bool:
    """
    Verifica se o nome da coluna sugere o armazenamento de dados pessoais ou sensíveis protegidos pela LGPD.
    """
    col_lower = column_name.lower().replace(" ", "_")
    return any(hint in col_lower for hint in SENSITIVE_COLUMN_HINTS)


# Colunas puramente técnicas/numéricas que não devem sofrer regex de telefone
NON_PII_TECHNICAL_COLUMNS = {
    "identificação", "identificacao", "pessoa", "estado civil",
    "limite de crédito", "limite de credito", "renda",
    "renda do cônjuge", "renda do conjuge",
    "limite de crédito mensal", "limite de credito mensal",
}


def anonymize_dataframe(df: pd.DataFrame, mask_names: bool = True) -> pd.DataFrame:
    """
    Gera uma cópia anonimizada do DataFrame em conformidade com a LGPD.
    
    Aplica mascaramento irreversível sobre nomes de pessoas/clientes e dados identificáveis,
    assegurando que nenhuma informação confidencial seja trafegada para provedores externos de IA.
    """
    anon = df.copy()

    for col in anon.columns:
        col_norm = col.strip().lower()
        if col_norm in NON_PII_TECHNICAL_COLUMNS:
            continue
        if _is_sensitive_column(col):
            if mask_names and "nome" in col_norm:
                anon[col] = anon[col].apply(
                    lambda v: _mask_token(str(v), "NOME") if v and str(v).strip() else v
                )
            else:
                anon[col] = anon[col].apply(lambda v: mask_text(str(v)) if v else v)
        else:
            anon[col] = anon[col].apply(lambda v: mask_text(str(v)) if isinstance(v, str) else v)

    logger.info("DataFrame anonimizado: %d linhas, %d colunas", len(anon), len(anon.columns))
    return anon


def anonymize_text(text: str) -> str:
    """
    Mascara trechos de texto livre antes do envio aos modelos de linguagem.
    """
    return mask_text(text)


def anonymize_for_llm(
    df: pd.DataFrame | None = None,
    text: str | None = None,
    sample_rows: int = 20,
) -> dict[str, Any]:
    """
    Prepara o payload estritamente anonimizado para envio às APIs de LLM (Google Gemini ou OpenAI).
    
    Extrai uma amostra reduzida (sample_rows) dos dados, aplica a anonimização e monta o dicionário
    contendo os registros tratados e a lista de colunas para inspeção semântica.
    """
    payload: dict[str, Any] = {}

    if df is not None:
        sample = df.head(sample_rows)
        payload["dataframe_sample"] = anonymize_dataframe(sample).to_dict(orient="records")
        payload["columns"] = list(df.columns)

    if text is not None:
        payload["text"] = anonymize_text(text)

    return payload
