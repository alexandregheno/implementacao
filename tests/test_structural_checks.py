"""Testes unitários para validações estruturais."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import Inconsistency
from src.validation.structural_checks import (
    check_date_format,
    check_duplicates_and_orphans,
    check_encoding_issues,
    check_numeric_format,
    check_primary_foreign_keys,
)
from src.validation.schema_matcher import match_columns_to_schema
from src.anonymization.anonymizer import anonymize_dataframe, mask_text


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id_cliente": ["1", "2", "3", "1"],
        "nome_cliente": ["João", "Maria", "Pedro", "João"],
        "cpf_cnpj": ["123.456.789-00", "98765432100", "11122233344", "123.456.789-00"],
        "data_cadastro": ["15/03/2024", "03/15/2024", "31/02/2024", "15/03/2024"],
        "valor_total": ["1.250,50", "1250.50", "abc", "1.250,50"],
    })


class TestEncodingChecks:
    def test_detects_mojibake(self) -> None:
        df = pd.DataFrame({"nome": ["JosÃ© Silva", "Maria"]})
        issues = check_encoding_issues(df, "test.csv")
        assert len(issues) >= 1
        assert issues[0].tipo == "encoding"


class TestDateFormat:
    def test_detects_invalid_date(self, sample_df: pd.DataFrame) -> None:
        issues = check_date_format(sample_df, "test.csv", date_columns=["data_cadastro"])
        tipos = {i.tipo for i in issues}
        assert "data_invalida" in tipos or "formato_data" in tipos

    def test_detects_mixed_formats(self, sample_df: pd.DataFrame) -> None:
        issues = check_date_format(sample_df, "test.csv", date_columns=["data_cadastro"])
        tipos = {i.tipo for i in issues}
        assert "formato_data_misto" in tipos or "formato_data" in tipos

    def test_accepts_iso_dates(self) -> None:
        df = pd.DataFrame({"data": ["1985-03-15", "2010-08-20"]})
        issues = check_date_format(df, "test.txt", date_columns=["data"], line_offset=1)
        assert issues == []


class TestNumericFormat:
    def test_detects_text_in_numeric(self, sample_df: pd.DataFrame) -> None:
        issues = check_numeric_format(sample_df, "test.csv", numeric_columns=["valor_total"])
        text_issues = [i for i in issues if i.tipo == "numerico_texto"]
        assert len(text_issues) >= 1

    def test_detects_mixed_decimal_formats(self, sample_df: pd.DataFrame) -> None:
        issues = check_numeric_format(sample_df, "test.csv", numeric_columns=["valor_total"])
        mixed = [i for i in issues if i.tipo == "formato_numerico_misto"]
        assert len(mixed) >= 1


class TestPrimaryForeignKeys:
    def test_detects_duplicate_pk(self, sample_df: pd.DataFrame) -> None:
        issues = check_primary_foreign_keys(sample_df, "test.csv", pk_column="id_cliente")
        dupes = [i for i in issues if i.tipo == "pk_duplicada"]
        assert len(dupes) >= 1

    def test_detects_orphan_fk(self) -> None:
        df = pd.DataFrame({"id_cliente": ["1", "2"], "id_loja": ["10", "99"]})
        ref = pd.DataFrame({"id": ["10", "20"]})
        issues = check_primary_foreign_keys(
            df,
            "test.csv",
            fk_specs=[{"column": "id_loja", "ref_table": "lojas", "ref_column": "id"}],
            reference_tables={"lojas": ref},
        )
        orphans = [i for i in issues if i.tipo == "fk_orfa"]
        assert len(orphans) == 1
        assert orphans[0].valor_encontrado == "99"


class TestDuplicates:
    def test_detects_business_key_duplicates(self, sample_df: pd.DataFrame) -> None:
        issues = check_duplicates_and_orphans(
            sample_df,
            "test.csv",
            business_key=["cpf_cnpj", "nome_cliente"],
        )
        assert len(issues) >= 1
        assert issues[0].tipo == "duplicidade"


class TestSchemaMatcher:
    def test_maps_similar_columns(self) -> None:
        schema = {
            "nome_cliente": {"obrigatorio": True},
            "cpf_cnpj": {"obrigatorio": True},
            "data_cadastro": {"obrigatorio": True},
        }
        mapping, issues = match_columns_to_schema(
            ["nome", "cpf", "dt_cadastro"],
            schema,
            threshold=60,
            arquivo="test.csv",
        )
        assert mapping["nome"] == "nome_cliente"
        assert any(i.tipo == "nomenclatura_divergente" for i in issues)

    def test_detects_missing_required(self) -> None:
        schema = {
            "id_cliente": {"obrigatorio": True},
            "nome_cliente": {"obrigatorio": True},
        }
        _, issues = match_columns_to_schema(["nome_cliente"], schema, arquivo="test.csv")
        missing = [i for i in issues if i.tipo == "campo_obrigatorio_ausente"]
        assert len(missing) == 1


class TestAnonymizer:
    def test_masks_cpf(self) -> None:
        result = mask_text("CPF: 123.456.789-00")
        assert "123.456.789-00" not in result
        assert "CPF_" in result

    def test_anonymizes_dataframe(self) -> None:
        df = pd.DataFrame({
            "nome_cliente": ["João Silva"],
            "cpf_cnpj": ["123.456.789-00"],
            "email": ["joao@email.com"],
        })
        anon = anonymize_dataframe(df)
        assert "João Silva" not in anon["nome_cliente"].iloc[0]
        assert "123.456.789-00" not in anon["cpf_cnpj"].iloc[0]
