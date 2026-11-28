"""Testes do parser de layout Smart (PDF → JSON)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.doc_loader import load_document
from src.ingestion.smart_layout_parser import parse_layout_text, validate_layout_catalog

PDF_PATH = PROJECT_ROOT / "data" / "layout_importacao_smart_2.2.5.pdf"


@pytest.fixture(scope="module")
def catalog() -> dict:
    if not PDF_PATH.exists():
        pytest.skip("PDF de layout não encontrado")
    return parse_layout_text(load_document(PDF_PATH))


def _field_names(catalog: dict, registro: str) -> list[str]:
    return [campo["nome"] for campo in catalog["registros"][registro]["campos"]]


class TestRegistro0110:
    def test_ativo_restricao_limite_separados(self, catalog: dict) -> None:
        names = _field_names(catalog, "01.10")
        assert "ATIVO" in names
        assert "RESTRICÃO DE CRÉDITO" in names
        assert "LIMITE DE CRÉDITO MENSAL" in names
        assert "ATIVO RESTRICÃO DE CRÉDITO LIMITE DE CRÉDITO MENSAL" not in names

    def test_mae_sem_enums_misturados(self, catalog: dict) -> None:
        mae = next(c for c in catalog["registros"]["01.10"]["campos"] if c["nome"] == "MAE")
        assert "ATIVO" not in mae["descricao"]
        assert "S - Sim" not in mae["descricao"]


class TestRegistro0215:
    def test_tipo_forma_pagamento_separado(self, catalog: dict) -> None:
        names = _field_names(catalog, "02.15")
        assert names == ["IDENTIFICAÇÃO", "CÓDIGO", "DESCRIÇÃO", "CÓDIGO_SEFAZ", "TIPO FORMA PAGAMENTO"]
        sefaz = next(c for c in catalog["registros"]["02.15"]["campos"] if c["nome"] == "CÓDIGO_SEFAZ")
        assert "TIPO FORMA PAGAMENTO" not in sefaz["nome"]
        assert "01-" in sefaz["descricao"] or "Dinheiro" in sefaz["descricao"]


class TestRegistro0350:
    def test_preco_desconto_marca_cor_separados(self, catalog: dict) -> None:
        names = _field_names(catalog, "03.50")
        assert "PRECO" in names
        assert "DESCONTO" in names
        assert "MARCA" in names
        assert "COR" in names
        assert not any("P A G E" in name for name in names)
        assert not any("PRODUTO. DESCONTO" in name for name in names)


class TestRegistro0250:
    def test_campos_financeiros_sem_fusao(self, catalog: dict) -> None:
        names = _field_names(catalog, "02.50")
        assert "PAGAMENTOS" in names
        assert "JUROS PAGOS" in names
        assert "SALDO" in names
        assert "DATA BAIXA" in names
        assert "EMISSÃO" in names
        assert not any(name.startswith("P A G E") for name in names)


class TestAllLayouts:
    def test_nenhum_campo_suspeito(self, catalog: dict) -> None:
        issues = validate_layout_catalog(catalog)
        assert issues == [], f"Campos suspeitos: {issues[:5]}"

    def test_todos_registros_tem_campos(self, catalog: dict) -> None:
        empty = [
            code for code, reg in catalog["registros"].items() if not reg.get("campos")
        ]
        assert empty == [], f"Registros sem campos: {empty}"
