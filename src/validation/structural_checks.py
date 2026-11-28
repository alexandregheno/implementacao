"""Checagens determinísticas de inconsistências estruturais (itens 1-9)."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

import pandas as pd

from src.ingestion.file_loader import count_columns_per_line, read_raw_lines
from src.models import Inconsistency, Severity

logger = logging.getLogger(__name__)

# Padrões de detecção
# Mojibake ocorre quando bytes UTF-8 (0xC3, 0xC2) são decodificados como Windows-1252 / ISO-8859-1
# Gerando sequências como: Ã©, Ã£, Ã§, Ã¡, Ã³, Ãª, Ãº, Ãµ, Â§, Â« ou replacement character \uFFFD
MOJIBAKE_PATTERN = re.compile(
    r"(?:[\uFFFD]|Ã[\xa0-\xbf\x80-\x9f]|Ã[¡¢£¤¥¦§¨©ª«¬­®¯°±²³´µ¶·¸¹º»¼½¾¿]|Ã[a-z]|Â[¡¢£¤¥¦§¨©«¬­®¯±²³´µ¶·¸¹»¼½¾¿])"
)
DATE_ISO_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DATE_BR_PATTERN = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")
DATE_US_PATTERN = re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$")
BR_DECIMAL_PATTERN = re.compile(r"^\d{1,3}(\.\d{3})*,\d+$|^\d+,\d+$")
US_DECIMAL_PATTERN = re.compile(r"^\d{1,3}(,\d{3})*\.\d+$|^\d+\.\d+$")
UNESCAPED_QUOTE_PATTERN = re.compile(r'"[^"]*"[^",\n\r;|]*"')
NEWLINE_IN_FIELD_PATTERN = re.compile(r'"[^"]*\n[^"]*"')


def _line_number(idx: Any, line_offset: int = 2) -> int:
    """
    Calcula o número da linha física no arquivo original a partir do índice do DataFrame.
    
    Ajusta o deslocamento dependendo se o arquivo possui cabeçalho (offset=2) ou é Smart Pipe (offset=1).
    """
    return int(idx) + line_offset


def _describe(linha: int | None, coluna: str | None, problema: str, valor: str | None = None) -> str:
    """
    Formata uma mensagem textual clara e padronizada descrevendo a localização e natureza do erro.
    """
    parts: list[str] = []
    if linha is not None:
        parts.append(f"Na linha {linha}")
    if coluna:
        parts.append(("na" if parts else "Na") + f" coluna '{coluna}'")
    loc = " e ".join(parts) if parts else "No arquivo"
    if valor:
        return f"{loc} {problema}: {valor}"
    return f"{loc} {problema}"


def check_encoding_issues(
    df: pd.DataFrame,
    arquivo: str,
    raw_text: str | None = None,
) -> list[Inconsistency]:
    """
    [Item 1 do TCC] Detecta corrupção de caracteres acentuados decorrente de encoding incorreto (mojibake).
    
    Identifica sequências típicas em que bytes UTF-8 foram interpretados como ISO-8859-1 / Windows-1252
    (ex.: 'Ã©', 'Ã§', 'Ã£', replacement character '\uFFFD'), preservando caracteres válidos em maiúsculo (ex.: 'JOÃO').
    """
    issues: list[Inconsistency] = []

    for col in df.columns:
        for idx, val in df[col].items():
            if not val or not isinstance(val, str):
                continue
            if MOJIBAKE_PATTERN.search(val):
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=int(idx) + 2,  # +1 header, +1 1-based
                        coluna=col,
                        tipo="encoding",
                        descricao="Caractere corrompido detectado (possível encoding incorreto)",
                        valor_encontrado=val[:50],
                        valor_esperado="UTF-8 válido",
                        severidade=Severity.MEDIUM.value,
                        sugestao="Reexportar arquivo com encoding UTF-8",
                    )
                )

    if raw_text and MOJIBAKE_PATTERN.search(raw_text[:5000]):
        issues.append(
            Inconsistency(
                arquivo=arquivo,
                linha=None,
                coluna=None,
                tipo="encoding",
                descricao="Arquivo contém sequências típicas de mojibake (ex: Ã©)",
                severidade=Severity.HIGH.value,
                sugestao="Converter encoding de Windows-1252 para UTF-8",
            )
        )

    return issues


def check_delimiter_issues(
    file_path: str,
    arquivo: str,
    expected_columns: int | None = None,
    encoding: str | None = None,
    delimiter: str | None = None,
) -> list[Inconsistency]:
    """
    [Item 2 do TCC] Detecta linhas com número divergente de colunas (delimitadores a mais ou a menos).
    
    Suporta arquivos CSV tradicionais e arquivos no padrão SGI Smart com múltiplos tipos de registros
    (verificando a quantidade esperada de cada registro individualmente via catálogo de layouts).
    """
    issues: list[Inconsistency] = []
    try:
        raw_lines = read_raw_lines(file_path, encoding)
        from src.ingestion.file_loader import detect_encoding, detect_delimiter
        from pathlib import Path
        import json

        path = Path(file_path)
        enc = encoding or detect_encoding(path)
        delim = delimiter or detect_delimiter(path, enc)
        col_counts = count_columns_per_line(raw_lines, delim)

        if not col_counts:
            return issues

        # Verificar se é arquivo no padrão SGI Smart (delimitador pipe e primeiro campo indicando registro)
        is_smart_pipe = delim == "|"
        smart_layouts: dict[str, int] = {}
        if is_smart_pipe:
            catalog_path = Path("data/layouts_smart.json")
            if catalog_path.exists():
                try:
                    with open(catalog_path, encoding="utf-8") as f:
                        catalog_data = json.load(f).get("registros", {})
                        for reg_cod, reg_info in catalog_data.items():
                            smart_layouts[reg_cod] = len(reg_info.get("campos", []))
                except Exception:
                    pass

        header_cols = col_counts[0] if col_counts[0] > 0 else (expected_columns or 0)
        ref_cols = expected_columns or header_cols

        for i, count in enumerate(col_counts, start=1):
            if count <= 0:
                continue

            # Se for formato Smart, obter a quantidade esperada daquele registro específico
            expected_for_line = ref_cols
            line_str = raw_lines[i - 1].strip() if i <= len(raw_lines) else ""
            if is_smart_pipe and line_str and smart_layouts:
                first_token = line_str.split("|")[0].strip('"\r\n ')
                if first_token in smart_layouts:
                    expected_for_line = smart_layouts[first_token]
                elif i == 1:
                    continue
            elif i == 1:
                # Na linha 1 de CSV tradicional, é o próprio header
                continue

            if count != expected_for_line:
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=i,
                        coluna=None,
                        tipo="delimitador",
                        descricao=f"Linha com {count} colunas, esperado {expected_for_line}",
                        valor_encontrado=str(count),
                        valor_esperado=str(expected_for_line),
                        severidade=Severity.HIGH.value,
                        sugestao="Verificar delimitadores, quebras de linha em campos ou aspas no registro",
                    )
                )
    except Exception as exc:
        logger.warning("Erro na checagem de delimitador: %s", exc)

    return issues


def check_date_format(
    df: pd.DataFrame,
    arquivo: str,
    date_columns: list[str] | None = None,
    line_offset: int = 2,
) -> list[Inconsistency]:
    """
    [Item 3 do TCC] Detecta inconsistências de formato e valores inválidos em colunas temporais (datas).
    
    Verificações realizadas:
    1. Datas inexistentes no calendário (ex.: 31/02 ou mês > 12);
    2. Concorrência de múltiplos formatos na mesma coluna (ex.: AAAA-MM-DD misturado com DD/MM/AAAA);
    3. Valores que não representam datas válidas.
    """
    issues: list[Inconsistency] = []
    cols = date_columns or [c for c in df.columns if "data" in c.lower() or "dt_" in c.lower()]

    for col in cols:
        if col not in df.columns:
            continue

        formats_found: set[str] = set()
        for idx, val in df[col].items():
            if not val or not str(val).strip():
                continue
            val_str = str(val).strip()
            linha = _line_number(idx, line_offset)

            if DATE_ISO_PATTERN.match(val_str):
                try:
                    datetime.strptime(val_str, "%Y-%m-%d")
                    formats_found.add("AAAA-MM-DD")
                except ValueError:
                    issues.append(
                        Inconsistency(
                            arquivo=arquivo,
                            linha=linha,
                            coluna=col,
                            tipo="data_invalida",
                            descricao=_describe(linha, col, "possui data inválida", val_str),
                            valor_encontrado=val_str,
                            valor_esperado="AAAA-MM-DD",
                            severidade=Severity.HIGH.value,
                        )
                    )
                continue

            if DATE_BR_PATTERN.match(val_str) or DATE_US_PATTERN.match(val_str):
                parts = val_str.replace("-", "/").split("/")
                try:
                    p1, p2, year = int(parts[0]), int(parts[1]), int(parts[2])
                    if p1 > 12 and p2 <= 12:
                        formats_found.add("DD/MM/AAAA")
                        datetime(year, p2, p1)
                    elif p2 > 12 and p1 <= 12:
                        formats_found.add("MM/DD/AAAA")
                        datetime(year, p1, p2)
                    else:
                        formats_found.add("DD/MM/AAAA")
                        datetime(year, p2, p1)
                except ValueError:
                    issues.append(
                        Inconsistency(
                            arquivo=arquivo,
                            linha=linha,
                            coluna=col,
                            tipo="data_invalida",
                            descricao=_describe(linha, col, "possui data inválida", val_str),
                            valor_encontrado=val_str,
                            severidade=Severity.HIGH.value,
                        )
                    )
            else:
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=linha,
                        coluna=col,
                        tipo="formato_data",
                        descricao=_describe(
                            linha, col, "possui data em formato não reconhecido", val_str
                        ),
                        valor_encontrado=val_str,
                        valor_esperado="AAAA-MM-DD ou DD/MM/AAAA",
                        severidade=Severity.MEDIUM.value,
                    )
                )

        if len(formats_found) > 1:
            formats = ", ".join(sorted(formats_found))
            issues.append(
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=col,
                    tipo="formato_data_misto",
                    descricao=_describe(None, col, f"possui formatos de data mistos ({formats})"),
                    valor_encontrado=formats,
                    valor_esperado="Um único formato (AAAA-MM-DD no Smart)",
                    severidade=Severity.HIGH.value,
                    sugestao="Padronizar datas para AAAA-MM-DD (layout Smart) ou DD/MM/AAAA",
                )
            )

    return issues


def check_numeric_format(
    df: pd.DataFrame,
    arquivo: str,
    numeric_columns: list[str] | None = None,
    line_offset: int = 2,
) -> list[Inconsistency]:
    """
    [Item 4 do TCC] Detecta texto indevido em colunas numéricas e divergência de separadores decimais.
    
    Verificações realizadas:
    1. Presença de caracteres alfabéticos em campos de valores, quantidades e preços (ex.: 'abc', 'V.1.9');
    2. Mistura de padrões decimais no mesmo arquivo (padrão brasileiro com vírgula '1.234,56' vs. americano com ponto '1234.56').
    """
    issues: list[Inconsistency] = []
    cols = numeric_columns or [
        c for c in df.columns
        if any(k in c.lower() for k in ("valor", "preco", "qtd", "quantidade", "total"))
    ]

    for col in cols:
        if col not in df.columns:
            continue

        br_count = us_count = text_count = 0
        for idx, val in df[col].items():
            if not val or not str(val).strip():
                continue
            val_str = str(val).strip()
            linha = _line_number(idx, line_offset)

            if BR_DECIMAL_PATTERN.match(val_str):
                br_count += 1
            elif US_DECIMAL_PATTERN.match(val_str):
                us_count += 1
            elif re.match(r"^-?\d+([.,]\d+)?$", val_str.replace(".", "").replace(",", "")):
                pass
            else:
                text_count += 1
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=linha,
                        coluna=col,
                        tipo="numerico_texto",
                        descricao=_describe(linha, col, "possui valor numérico inválido", val_str),
                        valor_encontrado=val_str,
                        severidade=Severity.HIGH.value,
                    )
                )

        if br_count > 0 and us_count > 0:
            issues.append(
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=col,
                    tipo="formato_numerico_misto",
                    descricao=_describe(None, col, "possui formatos numéricos mistos (BR e US)"),
                    severidade=Severity.HIGH.value,
                    sugestao="Padronizar separador decimal e de milhar",
                )
            )

    return issues


def check_quote_issues(
    file_path: str,
    arquivo: str,
    encoding: str | None = None,
    delimiter: str | None = None,
) -> list[Inconsistency]:
    """
    [Item 5 do TCC] Detecta aspas internas não escapadas que corrompem o parsing do arquivo CSV.
    
    Verifica se existem aspas soltas no meio do texto sem a duplicação padrão ("").
    É desativado em arquivos Smart Pipe para evitar falsos positivos nas convenções de barra vertical.
    """
    if delimiter == "|":
        return []
    issues: list[Inconsistency] = []
    try:
        raw_lines = read_raw_lines(file_path, encoding)
        for i, line in enumerate(raw_lines, start=1):
            if UNESCAPED_QUOTE_PATTERN.search(line):
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=i,
                        coluna=None,
                        tipo="aspas_nao_escapadas",
                        descricao=_describe(i, None, "possui aspas internas não escapadas"),
                        valor_encontrado=line[:80].strip(),
                        severidade=Severity.MEDIUM.value,
                        sugestao='Escapar aspas duplicando-as ("") ou usar qualificador',
                    )
                )
    except Exception as exc:
        logger.warning("Erro na checagem de aspas: %s", exc)

    return issues


def check_newlines_in_fields(
    file_path: str,
    arquivo: str,
    encoding: str | None = None,
    delimiter: str | None = None,
) -> list[Inconsistency]:
    """
    [Item 6 do TCC] Detecta quebras de linha indevidas no meio de campos textuais.
    
    Identifica campos multiline mal formatados que causam a divisão prematura de uma linha lógica
    em múltiplas linhas físicas, corrompendo a contagem de colunas das linhas subsequentes.
    """
    if delimiter == "|":
        return []
    issues: list[Inconsistency] = []
    try:
        content = "\n".join(read_raw_lines(file_path, encoding))
        for match in NEWLINE_IN_FIELD_PATTERN.finditer(content):
            issues.append(
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=None,
                    tipo="quebra_linha_campo",
                    descricao=_describe(None, None, "possui quebra de linha dentro do campo"),
                    valor_encontrado=match.group()[:60],
                    severidade=Severity.MEDIUM.value,
                    sugestao="Remover quebras de linha ou escapar campo corretamente",
                )
            )
    except Exception as exc:
        logger.warning("Erro na checagem de quebras de linha: %s", exc)

    return issues[:10]


def check_primary_foreign_keys(
    df: pd.DataFrame,
    arquivo: str,
    pk_column: str | None = None,
    fk_specs: list[dict[str, Any]] | None = None,
    reference_tables: dict[str, pd.DataFrame] | None = None,
    line_offset: int = 2,
) -> list[Inconsistency]:
    """
    [Itens 7 e 8 do TCC] Valida restrições relacionais de integridade de entidade e integridade referencial.
    
    Verificações realizadas:
    1. Chave Primária (PK) Nula ou Vazia: identifica registros sem identificador (severidade CRÍTICA);
    2. Chave Primária (PK) Duplicada: identifica colisão de códigos únicos na mesma entidade (severidade CRÍTICA);
    3. Chave Estrangeira (FK) Órfã: detecta referências a códigos que não existem na tabela pai relacionada (severidade ALTA).
    """
    issues: list[Inconsistency] = []
    reference_tables = reference_tables or {}

    if pk_column and pk_column in df.columns:
        nulls = df[pk_column].apply(lambda x: not x or str(x).strip() == "")
        for idx in df[nulls].index:
            linha = _line_number(idx, line_offset)
            issues.append(
                Inconsistency(
                    arquivo=arquivo,
                    linha=linha,
                    coluna=pk_column,
                    tipo="pk_nula",
                    descricao=_describe(linha, pk_column, "possui chave primária vazia"),
                    severidade=Severity.CRITICAL.value,
                )
            )

        dupes = df[df[pk_column].duplicated(keep=False) & ~nulls]
        for idx, row in dupes.iterrows():
            linha = _line_number(idx, line_offset)
            valor = str(row[pk_column])
            issues.append(
                Inconsistency(
                    arquivo=arquivo,
                    linha=linha,
                    coluna=pk_column,
                    tipo="pk_duplicada",
                    descricao=_describe(linha, pk_column, "possui chave primária duplicada", valor),
                    valor_encontrado=valor,
                    severidade=Severity.CRITICAL.value,
                )
            )

    for spec in fk_specs or []:
        col = spec["column"]
        ref_table = spec["ref_table"]
        ref_col = spec.get("ref_column", col)

        if col not in df.columns or ref_table not in reference_tables:
            continue

        ref_values = set(reference_tables[ref_table][ref_col].astype(str).str.strip())
        for idx, val in df[col].items():
            if not val or str(val).strip() == "":
                continue
            if str(val).strip() not in ref_values:
                linha = _line_number(idx, line_offset)
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=linha,
                        coluna=col,
                        tipo="fk_orfa",
                        descricao=_describe(
                            linha, col, "possui chave estrangeira sem correspondência", str(val)
                        ),
                        valor_encontrado=str(val),
                        severidade=Severity.HIGH.value,
                    )
                )

    return issues


def check_duplicates_and_orphans(
    df: pd.DataFrame,
    arquivo: str,
    business_key: list[str] | None = None,
    related_df: pd.DataFrame | None = None,
    related_key: str | None = None,
    local_key: str | None = None,
    line_offset: int = 2,
) -> list[Inconsistency]:
    """
    [Item 9 do TCC] Detecta duplicidade por chaves de negócio (Business Keys) e registros órfãos.
    
    Identifica registros repetidos que possuem IDs diferentes no sistema legado mas compartilham
    a mesma chave natural de negócio (ex.: mesmo CPF ou CNPJ de cliente), exigindo unificação cadastral.
    """
    issues: list[Inconsistency] = []

    if business_key:
        existing = [k for k in business_key if k in df.columns]
        if existing:
            dupes = df[df.duplicated(subset=existing, keep=False)]
            col_label = ", ".join(existing)
            for idx, row in dupes.iterrows():
                linha = _line_number(idx, line_offset)
                valor = " | ".join(str(row[k]) for k in existing)
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=linha,
                        coluna=col_label,
                        tipo="duplicidade",
                        descricao=_describe(linha, col_label, "possui registro duplicado", valor),
                        valor_encontrado=valor,
                        severidade=Severity.HIGH.value,
                        sugestao="Unificar cadastros duplicados por CPF/CNPJ ou nome",
                    )
                )

    if related_df is not None and related_key and local_key:
        if local_key in df.columns and related_key in related_df.columns:
            ref_set = set(related_df[related_key].astype(str).str.strip())
            for idx, val in df[local_key].items():
                if val and str(val).strip() and str(val).strip() not in ref_set:
                    linha = _line_number(idx, line_offset)
                    issues.append(
                        Inconsistency(
                            arquivo=arquivo,
                            linha=linha,
                            coluna=local_key,
                            tipo="orfao",
                            descricao=_describe(
                                linha, local_key, "possui registro órfão", str(val)
                            ),
                            valor_encontrado=str(val),
                            severidade=Severity.MEDIUM.value,
                        )
                    )

    return issues


def run_all_structural_checks(
    df: pd.DataFrame,
    arquivo: str,
    file_path: str | None = None,
    encoding: str | None = None,
    delimiter: str | None = None,
    schema_config: dict[str, Any] | None = None,
    reference_tables: dict[str, pd.DataFrame] | None = None,
) -> list[Inconsistency]:
    """
    Orquestrador determinístico que executa em sequência todas as 9 checagens estruturais.
    
    Processa de forma paralela/otimizada o DataFrame e o arquivo bruto, retornando
    a lista completa e tipada de todas as inconsistências estruturais detectadas.
    """
    schema_config = schema_config or {}
    line_offset = int(schema_config.get("line_offset", 2))
    all_issues: list[Inconsistency] = []

    raw_text = None
    if file_path:
        try:
            raw_text = "".join(read_raw_lines(file_path, encoding)[:100])
        except Exception:
            pass

    all_issues.extend(check_encoding_issues(df, arquivo, raw_text))

    if file_path:
        all_issues.extend(
            check_delimiter_issues(file_path, arquivo, len(df.columns), encoding, delimiter)
        )
        all_issues.extend(check_quote_issues(file_path, arquivo, encoding, delimiter))
        all_issues.extend(check_newlines_in_fields(file_path, arquivo, encoding, delimiter))

    all_issues.extend(
        check_date_format(df, arquivo, schema_config.get("date_columns"), line_offset)
    )
    all_issues.extend(
        check_numeric_format(df, arquivo, schema_config.get("numeric_columns"), line_offset)
    )
    all_issues.extend(
        check_primary_foreign_keys(
            df,
            arquivo,
            pk_column=schema_config.get("pk_column"),
            fk_specs=schema_config.get("fk_specs"),
            reference_tables=reference_tables,
            line_offset=line_offset,
        )
    )
    all_issues.extend(
        check_duplicates_and_orphans(
            df,
            arquivo,
            business_key=schema_config.get("business_key"),
            related_df=reference_tables.get(schema_config.get("related_table", "")) if reference_tables else None,
            related_key=schema_config.get("related_key"),
            local_key=schema_config.get("local_key"),
            line_offset=line_offset,
        )
    )

    logger.info("Checagens estruturais em %s: %d inconsistências", arquivo, len(all_issues))
    return all_issues
