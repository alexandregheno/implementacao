"""Testes do carregador de configuração."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_pipeline_config


def test_load_default_config() -> None:
    cfg = load_pipeline_config()
    assert len(cfg.planilhas) >= 1
    assert all(p.exists() for p in cfg.planilhas)
    assert len(cfg.schema) > 0
    assert cfg.planilha_specs[0].registro == "01.10"


def test_config_paths_resolved() -> None:
    cfg = load_pipeline_config(PROJECT_ROOT / "data" / "pipeline_config.json")
    assert cfg.planilhas[0].is_absolute()
    assert cfg.config_path is not None
    assert cfg.layout_catalog is not None


def test_filter_arquivo_smart() -> None:
    from src.config_loader import load_pipeline_config_for_file

    cfg = load_pipeline_config_for_file(
        PROJECT_ROOT / "data" / "pipeline_config.json",
        "base_compilada_pessoas.txt",
    )
    assert len(cfg.planilhas) == 1
    assert cfg.planilhas[0].name == "base_compilada_pessoas.txt"
    assert cfg.schema
