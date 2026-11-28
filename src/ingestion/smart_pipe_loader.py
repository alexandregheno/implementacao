"""Leitura de arquivos no formato pipe-delimited do SGI Smart."""

from __future__ import annotations

import csv
import logging
import re
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from src.ingestion.file_loader import detect_encoding, read_raw_lines

logger = logging.getLogger(__name__)

QUOTE_PATTERN = re.compile(r'^"(.*)"$', re.DOTALL)


def _parse_pipe_line(line: str) -> list[str]:
    """
    Realiza o parse de uma linha delimitada por pipe ('|') respeitando campos cercados por aspas duplas.
    
    Evita que delimitadores ou quebras internas dentro de textos com aspas sejam tratados como novas colunas.
    """
    reader = csv.reader(StringIO(line), delimiter="|", quotechar='"')
    try:
        return next(reader)
    except StopIteration:
        return line.split("|")


def load_smart_pipe_file(
    file_path: str | Path,
    registro_esperado: str | None = None,
    encoding: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Carrega arquivos de importação no padrão multi-registro do SGI Smart (pipe-delimited).
    
    Características tratadas:
    1. Arquivos sem cabeçalho onde a 1ª coluna identifica o tipo do registro (ex.: '01.10' para pessoas);
    2. Suporte a arquivos mistos contendo múltiplos registros em linhas alternadas;
    3. Normalização do número de colunas (padding com vazios para linhas com campos opcionais omitidos).
    
    Retorna uma tupla com o DataFrame carregado e um dicionário de metadados da estrutura.
    """
    path = Path(file_path)
    enc = encoding or detect_encoding(path)
    lines = [ln.rstrip("\r\n") for ln in read_raw_lines(path, enc) if ln.strip()]

    if not lines:
        raise ValueError(f"Arquivo vazio: {path}")

    primeira = _parse_pipe_line(lines[0])
    identificacao = primeira[0].strip('"').strip() if primeira else ""

    codigo_registro = registro_esperado or identificacao
    metadata: dict[str, Any] = {
        "arquivo": path.name,
        "formato": "smart_pipe",
        "registro": codigo_registro,
        "encoding": enc,
        "delimiter": "|",
        "identificacao_primeira_linha": identificacao,
        "total_linhas": len(lines),
    }

    rows: list[list[str]] = []
    tipos_linha: list[str] = []

    for i, line in enumerate(lines, start=1):
        cols = _parse_pipe_line(line)
        if not cols:
            continue
        id_campo = cols[0].strip('"').strip()
        tipos_linha.append(id_campo)
        if registro_esperado and id_campo != registro_esperado:
            continue
        rows.append(cols)

    if not rows:
        raise ValueError(f"Nenhum registro '{codigo_registro}' encontrado em {path.name}")

    # Nomes genéricos; schema real vem do layout catalog
    max_cols = max(len(r) for r in rows)
    colunas = ["IDENTIFICAÇÃO"] + [f"CAMPO_{i}" for i in range(1, max_cols)]

    normalized_rows = []
    for row in rows:
        padded = row + [""] * (max_cols - len(row))
        normalized_rows.append(padded)

    df = pd.DataFrame(normalized_rows, columns=colunas[:max_cols])
    metadata["registros_encontrados"] = sorted(set(tipos_linha))
    metadata["registro_unico"] = len(set(tipos_linha)) == 1

    logger.info(
        "Smart pipe %s: %d linhas, registro=%s",
        path.name,
        len(df),
        codigo_registro,
    )
    return df, metadata


def apply_layout_column_names(
    df: pd.DataFrame,
    registro: dict[str, Any],
) -> pd.DataFrame:
    """
    Substitui os nomes genéricos das colunas ('CAMPO_1', 'CAMPO_2') pelos nomes oficiais do layout Smart.
    
    Mapeia posicionalmente cada campo de acordo com a ordem definida na especificação do ERP
    (ex.: campo 1 vira 'PESSOA', campo 3 vira 'FANTASIA', etc.), permitindo que as validações
    estruturais e semânticas operem sobre nomes de negócio legíveis.
    """
    campos = registro.get("campos", [])
    rename_map = {}
    for i, campo in enumerate(campos):
        col_key = f"CAMPO_{i}" if i > 0 else "IDENTIFICAÇÃO"
        if i == 0:
            rename_map["IDENTIFICAÇÃO"] = campo["nome"]
        elif col_key in df.columns:
            rename_map[col_key] = campo["nome"]

    out = df.rename(columns=rename_map)
    # Remove colunas genéricas extras sem mapeamento
    keep = ["IDENTIFICAÇÃO"] + [c["nome"] for c in campos]
    existing = [c for c in keep if c in out.columns]
    extra = [c for c in out.columns if c.startswith("CAMPO_")]
    return out.drop(columns=extra, errors="ignore")
