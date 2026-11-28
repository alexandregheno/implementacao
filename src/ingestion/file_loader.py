"""Carregamento de arquivos CSV/TXT/XLSX com detecção de encoding e delimitador."""

from __future__ import annotations

import csv
import logging
from io import StringIO
from pathlib import Path
from typing import Any

import chardet
import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".tsv", ".xlsx", ".xls"}


def detect_encoding(file_path: Path, sample_size: int = 100_000) -> str:
    """
    Identifica automaticamente a codificação de caracteres do arquivo (ex.: UTF-8, Windows-1252, ISO-8859-1).
    
    Analisa os primeiros bytes da amostra via biblioteca chardet, prevenindo erros
    de decodificação ao carregar planilhas legadas no pipeline.
    """
    with open(file_path, "rb") as f:
        raw = f.read(sample_size)
    result = chardet.detect(raw)
    encoding = result.get("encoding") or "utf-8"
    logger.info("Encoding detectado para %s: %s (confiança: %s)", file_path.name, encoding, result.get("confidence"))
    return encoding


def detect_delimiter(file_path: Path, encoding: str) -> str:
    """
    Detecta o caractere separador de colunas utilizado no arquivo tabular (vírgula, ponto e vírgula, tabulação ou pipe).
    
    Combina o sniffer padrão do Python com uma contagem de frequência de fallback para
    assegurar a leitura correta das colunas independentemente da origem do arquivo.
    """
    with open(file_path, encoding=encoding, errors="replace") as f:
        sample = f.read(8192)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        # Fallback por frequência
        counts = {d: sample.count(d) for d in [",", ";", "\t", "|"]}
        return max(counts, key=counts.get) if any(counts.values()) else ","


def load_file(
    file_path: str | Path,
    encoding: str | None = None,
    delimiter: str | None = None,
    **read_kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Carrega arquivo CSV/TXT/XLSX e retorna DataFrame com metadados de leitura.

    Returns:
        Tupla (DataFrame, metadados) com encoding, delimitador e avisos.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Extensão não suportada: {suffix}. Suportadas: {SUPPORTED_EXTENSIONS}")

    metadata: dict[str, Any] = {"arquivo": path.name, "warnings": []}

    try:
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path, **read_kwargs)
            metadata["encoding"] = "N/A"
            metadata["delimiter"] = "N/A"
            return df, metadata

        enc = encoding or detect_encoding(path)
        delim = delimiter or detect_delimiter(path, enc)
        metadata["encoding"] = enc
        metadata["delimiter"] = delim

        df = pd.read_csv(
            path,
            encoding=enc,
            delimiter=delim,
            dtype=str,
            keep_default_na=False,
            on_bad_lines="warn",
            **read_kwargs,
        )
        return df, metadata

    except Exception as exc:
        logger.error("Erro ao carregar %s: %s", path, exc)
        metadata["warnings"].append(str(exc))
        raise


def load_multiple_files(file_paths: list[str | Path]) -> dict[str, tuple[pd.DataFrame, dict[str, Any]]]:
    """
    Carrega em lote múltiplos arquivos tabulares, acumulando DataFrames e metadados.
    
    Possui tratamento de exceções por arquivo para garantir que a falha de leitura
    em uma planilha não interrompa a validação das demais.
    """
    results: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
    for fp in file_paths:
        path = Path(fp)
        try:
            results[path.name] = load_file(path)
        except Exception as exc:
            logger.warning("Falha ao carregar %s: %s", path.name, exc)
    return results


def read_raw_lines(file_path: str | Path, encoding: str | None = None) -> list[str]:
    """
    Lê o conteúdo textual bruto de um arquivo linha a linha preservando quebras originais.
    
    Fundamental para as validações estruturais determinísticas (checagem de aspas não escapadas,
    delimitadores divergentes e quebras de linha indevidas no meio de campos).
    """
    path = Path(file_path)
    enc = encoding or detect_encoding(path)
    with open(path, encoding=enc, errors="replace") as f:
        return f.readlines()


def count_columns_per_line(raw_lines: list[str], delimiter: str) -> list[int]:
    """
    Calcula a quantidade de colunas presentes em cada linha física do arquivo.
    
    Usa o analisador CSV padrão respeitando aspas; retorna a lista de contagens ou -1
    em linhas onde houver erro de sintaxe CSV (ex.: aspas não fechadas).
    """
    counts = []
    for line in raw_lines:
        try:
            row = next(csv.reader(StringIO(line), delimiter=delimiter))
            counts.append(len(row))
        except csv.Error:
            counts.append(-1)
    return counts
