"""Testes do relatório HTML."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import Inconsistency, PipelineResult, Severity
from src.reporting.html_report import build_html_report
from src.reporting.report_builder import build_report, export_report


def test_build_html_contains_summary() -> None:
    result = PipelineResult(
        inconsistencias=[
            Inconsistency(
                arquivo="teste.txt",
                linha=2,
                coluna="PESSOA",
                tipo="pk_duplicada",
                descricao="Chave primária duplicada",
                severidade=Severity.CRITICAL.value,
                fonte="estrutural",
            )
        ],
        timings={"total": 0.5, "validar_estrutural": 0.1},
        metadata={"modo": "semântica local", "arquivos": ["teste.txt"]},
    )
    report = build_report(result)
    html = build_html_report(report, result)

    assert "<!DOCTYPE html>" in html
    assert "Relatório de Inconsistências" in html
    assert "PESSOA" in html
    assert "Crítica" in html
    assert "teste.txt" in html


def test_export_report_includes_html(tmp_path: Path) -> None:
    result = PipelineResult(inconsistencias=[], metadata={})
    paths = export_report(result, output_dir=tmp_path, prefix="demo")

    assert "html" in paths
    assert paths["html"].exists()
    content = paths["html"].read_text(encoding="utf-8")
    assert "Nenhuma inconsistência encontrada" in content
