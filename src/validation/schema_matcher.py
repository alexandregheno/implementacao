"""Comparação de schema/nomenclatura com fuzzy matching."""

from __future__ import annotations

import logging
from typing import Any

from rapidfuzz import fuzz, process

from src.models import Inconsistency, Severity

logger = logging.getLogger(__name__)


def match_columns_to_schema(
    received_columns: list[str],
    expected_schema: dict[str, dict[str, Any]],
    threshold: int = 80,
    arquivo: str = "",
) -> tuple[dict[str, str | None], list[Inconsistency]]:
    """
    Compara os nomes das colunas da planilha legada com o schema oficial do ERP usando correspondência aproximada (Fuzzy Matching).
    
    Etapas executadas:
    1. Calcula a similaridade de Levenshtein (via RapidFuzz WRatio) entre cada coluna recebida e os campos oficiais;
    2. Nomenclatura Divergente: mapeia colunas com similaridade >= threshold mas < 95% (ex.: 'CPF_CNPJ' -> 'CNPJ ou CPF');
    3. Nomenclatura Não Mapeada: identifica colunas extras do legado que não existem no ERP destino;
    4. Campos Obrigatórios Ausentes: detecta quando um campo marcado como obrigatório não foi encontrado no arquivo (severidade CRÍTICA).
    
    Retorna uma tupla contendo o dicionário de mapeamento {coluna_legada: coluna_oficial} e a lista de inconsistências.
    """
    expected_fields = list(expected_schema.keys())
    mapping: dict[str, str | None] = {}
    inconsistencies: list[Inconsistency] = []

    for col in received_columns:
        match = process.extractOne(
            col,
            expected_fields,
            scorer=fuzz.WRatio,
        )

        if match and match[1] >= threshold:
            mapping[col] = match[0]
            if match[1] < 95:
                inconsistencies.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=None,
                        coluna=col,
                        tipo="nomenclatura_divergente",
                        descricao=f"Coluna '{col}' mapeada para '{match[0]}' com confiança {match[1]:.0f}%",
                        valor_encontrado=col,
                        valor_esperado=match[0],
                        severidade=Severity.MEDIUM.value if match[1] < 90 else Severity.LOW.value,
                        sugestao=f"Renomear '{col}' para '{match[0]}' ou confirmar equivalência",
                        fonte="schema",
                    )
                )
        else:
            mapping[col] = None
            inconsistencies.append(
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=col,
                    tipo="nomenclatura_nao_mapeada",
                    descricao=f"Coluna '{col}' não corresponde a nenhum campo do padrão",
                    valor_encontrado=col,
                    severidade=Severity.HIGH.value,
                    sugestao="Verificar se coluna é necessária ou renomear conforme padrão",
                    fonte="schema",
                )
            )

    # Campos obrigatórios ausentes
    mapped_expected = {v for v in mapping.values() if v}
    for field, spec in expected_schema.items():
        if spec.get("obrigatorio") and field not in mapped_expected:
            inconsistencies.append(
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=field,
                    tipo="campo_obrigatorio_ausente",
                    descricao=f"Campo obrigatório '{field}' ausente no arquivo",
                    valor_esperado=field,
                    severidade=Severity.CRITICAL.value,
                    sugestao=f"Incluir coluna '{field}' no arquivo de origem",
                    fonte="schema",
                )
            )

    logger.info(
        "Schema matching: %d colunas recebidas, %d mapeadas, %d inconsistências",
        len(received_columns),
        sum(1 for v in mapping.values() if v),
        len(inconsistencies),
    )
    return mapping, inconsistencies
