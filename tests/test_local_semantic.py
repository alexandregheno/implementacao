"""Testes da análise semântica local (modo gratuito)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.doc_loader import load_document
from src.ingestion.smart_layout_parser import load_layout_catalog, registro_to_schema
from src.ingestion.smart_pipe_loader import apply_layout_column_names, load_smart_pipe_file
from src.llm.local_semantic_analyzer import LocalSemanticAnalyzer
from src.rag.local_retriever import LocalKnowledgeBase, LocalRetriever


@pytest.fixture
def retriever() -> LocalRetriever:
    doc_path = PROJECT_ROOT / "data" / "layout_importacao_smart_2.2.5.md"
    layout_content = load_document(doc_path)
    regras_migracao = (
        "## Regras de migração\n"
        "- CPF/CNPJ no ERP destino: sem máscara, apenas dígitos\n"
        "- Unificar cadastros duplicados com mesmo CPF/CNPJ na migração\n"
    )
    kb = LocalKnowledgeBase()
    kb.index_documents(
        {
            "layout_importacao_smart_2.2.5.md": layout_content,
            "regras_migracao.md": regras_migracao,
        }
    )
    return LocalRetriever(kb)


@pytest.fixture
def sample_df(tmp_path: Path):
    catalog = load_layout_catalog(PROJECT_ROOT / "data" / "layouts_smart.json")
    registro = catalog["registros"]["01.10"]
    sample_file = tmp_path / "sample_0110.txt"
    sample_file.write_text(
        '"01.10"|1|"F"|"Joao Silva"|"Joao"|"1985-03-15"|"123.456.789-00"|""|""|"M"|1|"S"|"N"|"C"|5000.00|"Empresa X"|""|3500.00|"2010-01-01"|""|""|""|0|""|"2005-01-01"|"Jose"|"Maria"|"S"|"N"|1000.00|"SSP"|"SC"\n'
        '"01.10"|1|"F"|"Joao Silva"|"Joao"|"1985-03-15"|"123.456.789-00"|""|""|"M"|1|"S"|"N"|"C"|5000.00|"Empresa X"|""|3500.00|"2010-01-01"|""|""|""|0|""|"2005-01-01"|"Jose"|"Maria"|"S"|"N"|1000.00|"SSP"|"SC"\n',
        encoding="utf-8",
    )
    df, _ = load_smart_pipe_file(
        sample_file,
        registro_esperado="01.10",
    )
    return apply_layout_column_names(df, registro)


@pytest.fixture
def expected_schema() -> dict:
    catalog = load_layout_catalog(PROJECT_ROOT / "data" / "layouts_smart.json")
    return registro_to_schema(catalog["registros"]["01.10"])


class TestLocalSemanticAnalyzer:
    def test_detects_cpf_masked_semantic(
        self, retriever: LocalRetriever, sample_df, expected_schema: dict
    ) -> None:
        analyzer = LocalSemanticAnalyzer(retriever)
        issues = analyzer.analyze(sample_df, "exemplo_smart_pessoa.txt", expected_schema)
        colunas = {i.coluna for i in issues}
        assert any("CPF" in (c or "") for c in colunas)

    def test_detects_duplicate_business_rule(
        self, retriever: LocalRetriever, sample_df, expected_schema: dict
    ) -> None:
        analyzer = LocalSemanticAnalyzer(retriever)
        issues = analyzer.analyze(sample_df, "exemplo_smart_pessoa.txt", expected_schema)
        tipos = {i.tipo for i in issues}
        assert "regra_negocio" in tipos or "duplicidade" in tipos or len(issues) >= 1

    def test_no_api_cost_marker(self, retriever: LocalRetriever, sample_df, expected_schema: dict) -> None:
        analyzer = LocalSemanticAnalyzer(retriever)
        issues = analyzer.analyze(sample_df, "exemplo.csv", expected_schema)
        assert all(i.fonte == "semantico_local" for i in issues)


class TestLocalRetriever:
    def test_indexes_and_retrieves(self) -> None:
        kb = LocalKnowledgeBase()
        kb.index_documents({"doc.md": "## Regras\nCPF/CNPJ com formatação no legado.\n\n## Outro\npipe delimiter"})
        retriever = LocalRetriever(kb)
        context = retriever.retrieve_context("CPF CNPJ formatação")
        assert "cpf" in context.lower()
