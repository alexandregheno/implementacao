"""Testes do resumo agrupado de inconsistências."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import Inconsistency, Severity
from src.reporting.summary import format_console_summary, group_inconsistencies
from src.validation.structural_checks import check_quote_issues


def test_groups_duplicate_pk_by_column() -> None:
    issues = [
        Inconsistency("arq.txt", 1, "PESSOA", "pk_duplicada", "x", "1", severidade=Severity.CRITICAL.value),
        Inconsistency("arq.txt", 3, "PESSOA", "pk_duplicada", "x", "1", severidade=Severity.CRITICAL.value),
    ]
    groups = group_inconsistencies(issues)
    assert len(groups) == 1
    assert groups[0].linhas == [1, 3]
    assert "Nas linhas 1 e 3" in groups[0].descricao()
    assert "coluna 'PESSOA'" in groups[0].descricao()


def test_console_summary_is_compact() -> None:
    issues = [
        Inconsistency("arq.txt", 3, "LIMITE DE CRÉDITO", "numerico_texto", "x", "abc", severidade="alta"),
        Inconsistency("arq.txt", 3, "LIMITE DE CRÉDITO", "numerico_texto", "x", "abc", severidade="alta"),
    ]
    text = format_console_summary(issues)
    assert "problema(s)" in text
    assert "linha 3" in text
    assert "LIMITE DE CRÉDITO" in text
    assert text.count("\n") < 6


def test_skips_quote_checks_on_smart_pipe(tmp_path: Path) -> None:
    path = tmp_path / "pessoa.txt"
    path.write_text('"01.10"|1|"F"|"João"\n', encoding="utf-8")
    assert check_quote_issues(str(path), path.name, delimiter="|") == []


def test_console_summary_semantic_active_with_zero_semantic_issues() -> None:
    issues = [
        Inconsistency("arq.txt", 1, "PESSOA", "pk_duplicada", "x", "1", severidade="alta", fonte="estrutural"),
    ]
    text = format_console_summary(issues, semantic_active=True, backend_name="gemini")
    assert "[VALIDAÇÕES ESTRUTURAIS" in text
    assert "[VALIDAÇÃO SEMÂNTICA" in text
    assert "(GEMINI)" in text
    assert "Nenhuma divergência semântica ou quebra de regra de negócio encontrada pela IA." in text
    assert "Arquivo em conformidade com as regras de negócio" in text


def test_console_summary_semantic_active_with_semantic_issues() -> None:
    issues = [
        Inconsistency("arq.txt", 1, "PESSOA", "pk_duplicada", "x", "1", severidade="alta", fonte="estrutural"),
        Inconsistency("arq.txt", None, "VALOR", "divergencia_semantica", "x", "10", severidade="media", fonte="semantico_gemini"),
    ]
    text = format_console_summary(issues, semantic_active=True, backend_name="gemini")
    assert "[VALIDAÇÕES ESTRUTURAIS" in text
    assert "[VALIDAÇÃO SEMÂNTICA" in text
    assert "1 ocorrência(s) em 1 problema(s):" in text
    assert "VALOR" in text

