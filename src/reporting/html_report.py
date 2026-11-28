"""Gera relatório HTML visual para apresentação (banca TCC)."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

from src.models import PipelineResult

SEVERITY_ORDER = {"critica": 0, "alta": 1, "media": 2, "baixa": 3}
SEVERITY_LABELS = {
    "critica": "Crítica",
    "alta": "Alta",
    "media": "Média",
    "baixa": "Baixa",
}
FONTE_LABELS = {
    "estrutural": "Estrutural",
    "schema": "Schema",
    "semantico_local": "Semântica local",
    "semantico_gemini": "Semântica (Gemini)",
    "semantico_openai": "Semântica (OpenAI)",
    "semantico": "Semântica (LLM)",
}


def _esc(value: Any) -> str:
    """Escapa caracteres HTML para prevenir injeção de tags indesejadas e tratar valores nulos."""
    if value is None:
        return "—"
    return html.escape(str(value))


def _severity_class(severidade: str) -> str:
    """Retorna a classe CSS correspondente ao nível de severidade para estilização dos badges."""
    return severidade.lower() if severidade.lower() in SEVERITY_LABELS else "media"


def _sort_issues(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ordena a lista de inconsistências por gravidade (Crítica > Alta > Média > Baixa), arquivo e linha."""
    return sorted(
        issues,
        key=lambda item: (
            SEVERITY_ORDER.get(str(item.get("severidade", "")).lower(), 99),
            str(item.get("arquivo", "")),
            item.get("linha") if item.get("linha") is not None else -1,
            str(item.get("tipo", "")),
        ),
    )


def build_html_report(report: dict[str, Any], result: PipelineResult | None = None) -> str:
    """
    Gera o documento HTML autossuficiente (single-file com CSS inline) para apresentação visual à banca do TCC.
    
    Componentes da interface gerada:
    1. Cabeçalho moderno com identificação do projeto TCC II (UFFS), arquivo avaliado e data;
    2. Cards de métricas rápidas (total de problemas agrupados, ocorrências e contagem por severidade);
    3. Gráficos/Tabelas de distribuição por tipo de inconsistência, fonte de detecção e tempos por etapa;
    4. Tabela interativa detalhada listando cada inconsistência com cores, badges e sugestões de correção.
    """
    summary = report.get("summary", {})
    issues = _sort_issues(report.get("inconsistencias", []))
    metadata = summary.get("metadata") or (result.metadata if result else {})
    timings = summary.get("timings") or {}
    generated_at = datetime.now().strftime("%d/%m/%Y %H:%M")

    total = summary.get("total_inconsistencias", len(issues))
    total_problemas = summary.get("total_problemas") or len(report.get("resumo") or [])
    por_severidade = summary.get("por_severidade") or {}
    por_tipo = summary.get("por_tipo") or {}
    por_fonte = summary.get("por_fonte") or {}

    modo = metadata.get("modo_semantico") or metadata.get("modo") or "validação estrutural"
    agente = metadata.get("agente") or "Validador Estrutural Determinístico (Regras 1 a 9)"
    data_exec = metadata.get("data_execucao") or generated_at
    arquivos = (
        metadata.get("arquivos_processados")
        or metadata.get("arquivos")
        or metadata.get("data_files")
        or []
    )

    stat_cards = [
        ("Problemas (agrupados)", str(total_problemas or total), "stat-total"),
        ("Ocorrências", str(total), "stat-alta"),
        ("Críticas", str(por_severidade.get("critica", 0)), "stat-critica"),
        ("Alta severidade", str(por_severidade.get("alta", 0)), "stat-alta"),
    ]

    stat_cards_html = "\n".join(
        f"""<div class="stat-card {css}">
  <span class="stat-value">{_esc(value)}</span>
  <span class="stat-label">{_esc(label)}</span>
</div>"""
        for label, value, css in stat_cards
    )

    tipo_rows = "".join(
        f"<tr><td>{_esc(tipo)}</td><td>{count}</td></tr>"
        for tipo, count in sorted(por_tipo.items(), key=lambda x: -x[1])
    ) or '<tr><td colspan="2" class="empty">Nenhuma inconsistência</td></tr>'

    fonte_rows = "".join(
        f"<tr><td>{_esc(FONTE_LABELS.get(fonte, fonte))}</td><td>{count}</td></tr>"
        for fonte, count in sorted(por_fonte.items(), key=lambda x: -x[1])
    ) or '<tr><td colspan="2" class="empty">—</td></tr>'

    timing_rows = "".join(
        f"<tr><td>{_esc(etapa.replace('_', ' ').title())}</td>"
        f"<td>{tempo:.3f} s</td></tr>"
        for etapa, tempo in timings.items()
        if etapa != "total"
    )
    total_time = timings.get("total")
    if total_time is not None:
        timing_rows += (
            f'<tr class="timing-total"><td>Total</td><td>{total_time:.3f} s</td></tr>'
        )

    arquivos_html = ""
    if arquivos:
        items = "".join(f"<li>{_esc(a)}</li>" for a in arquivos)
        arquivos_html = f"""
        <section class="panel">
          <h2>Arquivos analisados</h2>
          <ul class="file-list">{items}</ul>
        </section>"""

    if issues:
        grouped = report.get("resumo") or []
        if grouped:
            issue_rows = []
            for item in grouped:
                sev = _severity_class(str(item.get("severidade", "media")))
                issue_rows.append(
                    f"""<tr>
  <td><span class="badge badge-{sev}">{_esc(SEVERITY_LABELS.get(sev, sev))}</span></td>
  <td>{_esc(item.get('arquivo'))}</td>
  <td class="num">{_esc(item.get('linhas'))}</td>
  <td>{_esc(item.get('coluna'))}</td>
  <td class="num">{_esc(item.get('ocorrencias'))}</td>
  <td class="desc">{_esc(item.get('descricao'))}</td>
</tr>"""
                )
            issues_table = "\n".join(issue_rows)
            issues_section = f"""
        <section class="panel panel-table">
          <div class="panel-header">
            <h2>Resumo das inconsistências</h2>
            <p>{len(grouped)} problema(s) · {total} ocorrência(s)</p>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Severidade</th>
                  <th>Arquivo</th>
                  <th>Linha(s)</th>
                  <th>Coluna</th>
                  <th>Qtd</th>
                  <th>Descrição</th>
                </tr>
              </thead>
              <tbody>
                {issues_table}
              </tbody>
            </table>
          </div>
        </section>"""
        else:
            issues_section = """
        <section class="panel panel-success">
          <h2>Nenhuma inconsistência encontrada</h2>
          <p>Os arquivos analisados estão em conformidade com as validações executadas.</p>
        </section>"""
    else:
        issues_section = """
        <section class="panel panel-success">
          <h2>Nenhuma inconsistência encontrada</h2>
          <p>Os arquivos analisados estão em conformidade com as validações executadas.</p>
        </section>"""

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Relatório de Inconsistências — Migração ERP</title>
  <style>
    :root {{
      --bg: #f0f4f8;
      --surface: #ffffff;
      --text: #1e293b;
      --muted: #64748b;
      --accent: #1e40af;
      --accent-light: #dbeafe;
      --border: #e2e8f0;
      --critica: #991b1b;
      --critica-bg: #fee2e2;
      --alta: #c2410c;
      --alta-bg: #ffedd5;
      --media: #a16207;
      --media-bg: #fef9c3;
      --baixa: #166534;
      --baixa-bg: #dcfce7;
      --shadow: 0 4px 24px rgba(15, 23, 42, 0.08);
      --radius: 12px;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      min-height: 100vh;
    }}
    .hero {{
      background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 50%, #2563eb 100%);
      color: #fff;
      padding: 2.5rem 2rem 3rem;
    }}
    .hero-inner {{ max-width: 1200px; margin: 0 auto; }}
    .hero-tag {{
      display: inline-block;
      background: rgba(255,255,255,0.15);
      padding: 0.35rem 0.85rem;
      border-radius: 999px;
      font-size: 0.8rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      margin-bottom: 1rem;
    }}
    .hero h1 {{
      font-size: clamp(1.5rem, 4vw, 2.25rem);
      font-weight: 700;
      margin-bottom: 0.5rem;
    }}
    .hero p {{ opacity: 0.9; max-width: 640px; }}
    .hero-meta {{
      margin-top: 1.25rem;
      font-size: 0.875rem;
      opacity: 0.85;
    }}
    .container {{
      max-width: 1200px;
      margin: -1.5rem auto 3rem;
      padding: 0 1.25rem;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }}
    .stat-card {{
      background: var(--surface);
      border-radius: var(--radius);
      padding: 1.25rem;
      box-shadow: var(--shadow);
      border: 1px solid var(--border);
    }}
    .stat-value {{
      display: block;
      font-size: 2rem;
      font-weight: 700;
      line-height: 1.1;
    }}
    .stat-label {{
      font-size: 0.85rem;
      color: var(--muted);
      margin-top: 0.25rem;
    }}
    .stat-critica .stat-value {{ color: var(--critica); }}
    .stat-alta .stat-value {{ color: var(--alta); }}
    .stat-media .stat-value {{ color: var(--media); }}
    .stat-total .stat-value {{ color: var(--accent); }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 1.5rem;
      margin-bottom: 1.5rem;
    }}
    .panel {{
      background: var(--surface);
      border-radius: var(--radius);
      padding: 1.5rem;
      box-shadow: var(--shadow);
      border: 1px solid var(--border);
      margin-bottom: 1.5rem;
    }}
    .panel h2 {{
      font-size: 1.1rem;
      margin-bottom: 1rem;
      color: var(--accent);
    }}
    .panel-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.5rem;
      margin-bottom: 1rem;
    }}
    .panel-header p {{ color: var(--muted); font-size: 0.875rem; }}
    .mini-table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    .mini-table th, .mini-table td {{
      text-align: left;
      padding: 0.5rem 0.75rem;
      border-bottom: 1px solid var(--border);
    }}
    .mini-table th {{ color: var(--muted); font-weight: 600; }}
    .mini-table td:last-child {{ text-align: right; font-weight: 600; }}
    .mini-table .empty {{ color: var(--muted); font-style: italic; }}
    .timing-total td {{ font-weight: 700; border-top: 2px solid var(--border); }}
    .file-list {{ padding-left: 1.25rem; color: var(--muted); }}
    .file-list li {{ margin: 0.25rem 0; }}
    .panel-success {{
      text-align: center;
      padding: 3rem;
      background: var(--baixa-bg);
      border-color: #86efac;
    }}
    .panel-success h2 {{ color: var(--baixa); }}
    .table-wrap {{
      overflow-x: auto;
      margin: 0 -0.5rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.875rem;
    }}
    thead th {{
      background: var(--accent-light);
      color: var(--accent);
      font-weight: 600;
      text-align: left;
      padding: 0.75rem;
      white-space: nowrap;
      position: sticky;
      top: 0;
    }}
    tbody td {{
      padding: 0.75rem;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    tbody tr:hover {{ background: #f8fafc; }}
    .num {{ text-align: center; font-variant-numeric: tabular-nums; }}
    .desc {{ max-width: 280px; }}
    code {{
      background: #f1f5f9;
      padding: 0.15rem 0.4rem;
      border-radius: 4px;
      font-size: 0.8rem;
    }}
    .badge {{
      display: inline-block;
      padding: 0.2rem 0.55rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .badge-critica {{ background: var(--critica-bg); color: var(--critica); }}
    .badge-alta {{ background: var(--alta-bg); color: var(--alta); }}
    .badge-media {{ background: var(--media-bg); color: var(--media); }}
    .badge-baixa {{ background: var(--baixa-bg); color: var(--baixa); }}
    footer {{
      text-align: center;
      padding: 2rem;
      color: var(--muted);
      font-size: 0.8rem;
    }}
    @media print {{
      body {{ background: #fff; }}
      .hero {{ background: #1e40af; print-color-adjust: exact; -webkit-print-color-adjust: exact; }}
      .panel {{ break-inside: avoid; box-shadow: none; }}
      thead th {{ position: static; }}
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="hero-inner">
      <span class="hero-tag">TCC — UFFS</span>
      <h1>Relatório de Inconsistências em Migração de Dados ERP</h1>
      <p>Validação estrutural e semântica de arquivos de importação conforme layout e documentação configurados.</p>
      <div class="hero-meta">
        Data de execução: {_esc(data_exec)} · Agente utilizado: {_esc(agente)} · Modo: {_esc(modo)}
      </div>
    </div>
  </header>

  <main class="container">
    <div class="stats">
      {stat_cards_html}
    </div>

    {arquivos_html}

    <div class="grid-2">
      <section class="panel">
        <h2>Por tipo de inconsistência</h2>
        <table class="mini-table">
          <thead><tr><th>Tipo</th><th>Qtd</th></tr></thead>
          <tbody>{tipo_rows}</tbody>
        </table>
      </section>
      <section class="panel">
        <h2>Por fonte de detecção</h2>
        <table class="mini-table">
          <thead><tr><th>Fonte</th><th>Qtd</th></tr></thead>
          <tbody>{fonte_rows}</tbody>
        </table>
      </section>
    </div>

    <section class="panel">
      <h2>Tempos de execução</h2>
      <table class="mini-table">
        <thead><tr><th>Etapa</th><th>Tempo</th></tr></thead>
        <tbody>{timing_rows or '<tr><td colspan="2" class="empty">—</td></tr>'}</tbody>
      </table>
    </section>

    {issues_section}
  </main>

  <footer>
    Protótipo acadêmico — Identificação de Inconsistências em Migração de Dados ERP · Universidade Federal da Fronteira Sul
  </footer>
</body>
</html>"""
