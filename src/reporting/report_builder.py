"""Consolida resultados e gera relatórios em JSON, CSV, Excel e HTML."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

import config
from src.models import Inconsistency, PipelineResult
from src.reporting.html_report import build_html_report
from src.reporting.summary import group_inconsistencies

logger = logging.getLogger(__name__)


def inconsistencies_to_dataframe(inconsistencies: list[Inconsistency]) -> pd.DataFrame:
    """
    Converte a lista de objetos Inconsistency em um pandas DataFrame estruturado.
    
    Cria colunas padronizadas (arquivo, linha, coluna, tipo, descrição, valores, severidade, sugestão e fonte)
    para alimentar exportadores CSV, Excel e análises tabulares.
    """
    if not inconsistencies:
        return pd.DataFrame(columns=[
            "arquivo", "linha", "coluna", "tipo", "descricao",
            "valor_encontrado", "valor_esperado", "severidade", "sugestao", "fonte",
        ])
    return pd.DataFrame([i.to_dict() for i in inconsistencies])


def build_report(result: PipelineResult) -> dict[str, Any]:
    """
    Monta a estrutura hierárquica e estatística completa do relatório de auditoria de dados.
    
    Calcula os totais consolidados, agrupamento por causa-raiz, distribuição por severidade,
    quebras por tipo de erro e distribuição por fonte de validação (estrutural vs. semântica da IA).
    """
    df = inconsistencies_to_dataframe(result.inconsistencias)

    summary = {
        "total_inconsistencias": len(result.inconsistencias),
        "total_problemas": len(group_inconsistencies(result.inconsistencias)),
        "por_tipo": df["tipo"].value_counts().to_dict() if not df.empty else {},
        "por_severidade": df["severidade"].value_counts().to_dict() if not df.empty else {},
        "por_fonte": df["fonte"].value_counts().to_dict() if not df.empty else {},
        "timings": result.timings,
        "metadata": result.metadata,
    }

    return {
        "summary": summary,
        "inconsistencias": [i.to_dict() for i in result.inconsistencias],
        "resumo": [g.to_dict() for g in group_inconsistencies(result.inconsistencias)],
    }


def export_report(
    result: PipelineResult,
    output_dir: str | Path | None = None,
    prefix: str = "relatorio",
) -> dict[str, Path]:
    """
    Exporta o relatório consolidado de validação em múltiplos formatos:
    1. JSON: formato bruto estruturado para integração via APIs;
    2. CSV (Resumo): tabela agregada por problema com indicação das linhas afetadas;
    3. CSV (Detalhado): lista completa de cada ocorrência individual;
    4. Excel (.xlsx): pasta de trabalho com abas 'Resumo' e 'Detalhado';
    5. HTML: relatório visual autossuficiente com design moderno para apresentação à banca do TCC.
    
    Retorna um dicionário com os caminhos dos arquivos físicos gerados na pasta output/.
    """
    out = Path(output_dir or config.OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    report = build_report(result)
    df = inconsistencies_to_dataframe(result.inconsistencias)

    paths: dict[str, Path] = {}

    json_path = out / f"{prefix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    paths["json"] = json_path

    csv_path = out / f"{prefix}.csv"
    resumo_rows = report.get("resumo") or []
    if resumo_rows:
        pd.DataFrame(resumo_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(
            columns=[
                "arquivo", "linhas", "coluna", "tipo", "descricao",
                "valores", "ocorrencias", "severidade", "sugestao", "fonte",
            ]
        ).to_csv(csv_path, index=False, encoding="utf-8-sig")
    paths["csv"] = csv_path

    detalhado_path = out / f"{prefix}_detalhado.csv"
    df.to_csv(detalhado_path, index=False, encoding="utf-8-sig")
    paths["csv_detalhado"] = detalhado_path

    excel_path = out / f"{prefix}.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        if resumo_rows:
            pd.DataFrame(resumo_rows).to_excel(writer, sheet_name="Resumo", index=False)
        df.to_excel(writer, sheet_name="Detalhado", index=False)
    paths["excel"] = excel_path

    html_path = out / f"{prefix}.html"
    html_path.write_text(build_html_report(report, result), encoding="utf-8")
    paths["html"] = html_path

    logger.info("Relatório exportado em %s (json, csv, xlsx, html)", out)
    return paths
