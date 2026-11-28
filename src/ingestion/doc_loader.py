"""Carregamento de documentação de requisitos (PDF, MD, TXT)."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_DOC_EXTENSIONS = {".pdf", ".md", ".txt", ".markdown"}


def load_document(file_path: str | Path) -> str:
    """
    Carrega o conteúdo textual de um documento de requisitos ou manual de ERP.
    
    Suporta arquivos PDF (via extração com pypdf), Markdown (.md) e texto puro (.txt).
    O texto extraído alimenta a base de conhecimento RAG para análise semântica pela IA.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Documento não encontrado: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_DOC_EXTENSIONS:
        raise ValueError(f"Extensão de documento não suportada: {suffix}")

    if suffix == ".pdf":
        return _load_pdf(path)
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    """
    Extrai o texto completo de todas as páginas de um arquivo PDF.
    
    Concatena o conteúdo extraído das páginas mantendo a integridade textual
    para o processo posterior de fragmentação (chunking) do RAG.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("Instale pypdf para leitura de PDF: pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages)
    logger.info("PDF carregado: %s (%d páginas)", path.name, len(reader.pages))
    return text


def load_documents(file_paths: list[str | Path]) -> dict[str, str]:
    """
    Carrega em lote múltiplos documentos de requisitos retornando um dicionário {nome_arquivo: conteudo_texto}.
    
    Ignora falhas individuais para permitir que o pipeline continue mesmo se algum manual secundário estiver corrompido.
    """
    docs: dict[str, str] = {}
    for fp in file_paths:
        path = Path(fp)
        try:
            docs[path.name] = load_document(path)
        except Exception as exc:
            logger.warning("Falha ao carregar documento %s: %s", path.name, exc)
    return docs
