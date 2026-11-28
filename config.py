"""Configurações centralizadas do projeto."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Raiz do projeto (compatível com local e Colab)
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

load_dotenv(PROJECT_ROOT / ".env")

# API keys e modelos
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "erp-migracao-kb")
PINECONE_ENVIRONMENT: str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")

# Google Gemini / Antigravity (API gratuita via Google AI Studio)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Pipeline
OFFLINE_MODE: bool = os.getenv("OFFLINE_MODE", "false").lower() in {"1", "true", "yes"}
# FREE_MODE=true: nunca chama OpenAI (RAG e semântica locais, sem custo)
FREE_MODE: bool = os.getenv("FREE_MODE", "true").lower() in {"1", "true", "yes"}
# semantic backend: local (gratuito) | gemini (Google AI Studio gratuito) | openai (pago)
SEMANTIC_BACKEND: str = os.getenv("SEMANTIC_BACKEND", "local").lower()
FUZZY_MATCH_THRESHOLD: int = int(os.getenv("FUZZY_MATCH_THRESHOLD", "80"))
RAG_CHUNK_SIZE: int = int(os.getenv("RAG_CHUNK_SIZE", "500"))
RAG_CHUNK_OVERLAP: int = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# Vector store: pinecone | faiss (local, sem API Pinecone)
VECTOR_STORE_BACKEND: str = os.getenv("VECTOR_STORE_BACKEND", "faiss")

# Garante diretório de saída
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
