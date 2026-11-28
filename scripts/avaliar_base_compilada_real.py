#!/usr/bin/env python3
"""
Avaliação experimental oficial sobre a base REAL compilada (data/base_compilada_pessoas.txt,
15.973 registros reais consolidados de Cristal + HL, 32 colunas = 511.136 campos validados).

Procedimento metodológico:
1. Lê os 15.973 registros reais de data/base_compilada_pessoas.txt (preservando o arquivo original intacto);
2. Mapeia no gabarito os erros reais nativos existentes (códigos alfanuméricos em PESSOA, ex.: 'V22', 'V1');
3. Injeta de forma controlada 39 inconsistências variadas (estruturais + regras de negócio) em registros reais
   para testar a cobertura das 10 regras e viabilizar o cálculo rigoroso de VP, FP, FN, VN, Precisão, Revocação
   e F1-Score (conforme orientação da banca/orientadora);
4. Executa o pipeline em modo Estrutural puro e em modo Híbrido (RAG + Google Gemini 3.5 Flash Lite);
5. Salva as métricas consolidadas em output/metricas_base_compilada_real.json.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.config_loader import load_pipeline_config_for_file
from src.ingestion.smart_pipe_loader import _parse_pipe_line
from src.metrics.evaluator import evaluate
from src.models import Inconsistency
from src.pipeline import MigrationPipeline, setup_logging

BASE_REAL_PATH = PROJECT_ROOT / "data" / "base_compilada_pessoas.txt"
TEST_FILE_PATH = PROJECT_ROOT / "output" / "base_compilada_avaliacao.txt"
GABARITO_PATH = PROJECT_ROOT / "output" / "gabarito_base_compilada.json"
METRICAS_OUT = PROJECT_ROOT / "output" / "metricas_base_compilada_real.json"

TOTAL_COLUNAS = 32
NUMERIC_INDICES = {1, 10, 14, 17, 22, 29}


def _quote_field(val: str, col_idx: int) -> str:
    clean = (val or "").strip()
    if clean.startswith('"') and clean.endswith('"') and len(clean) >= 2:
        clean = clean[1:-1]
    clean = clean.replace('"', "")
    if col_idx in NUMERIC_INDICES and clean and re.match(r"^-?\d+(?:\.\d+)?$", clean):
        return clean
    return f'"{clean}"'


def _is_valid_number(val: str) -> bool:
    s = (val or "").strip().strip('"')
    if not s:
        return True
    return bool(re.match(r"^-?\d+(?:\.\d+)?$", s))


def preparar_base_e_gabarito() -> tuple[int, list[dict], dict[str, int]]:
    if not BASE_REAL_PATH.exists():
        raise FileNotFoundError(f"Base real compilada não encontrada: {BASE_REAL_PATH}")

    raw_lines = [ln.rstrip("\r\n") for ln in BASE_REAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    total_linhas = len(raw_lines)
    gabarito: list[dict] = []
    resumo_tipos: dict[str, int] = {}

    def add_gab(linha: int | None, coluna: str | None, tipo: str, descricao: str, valor: str | None = None):
        gabarito.append({
            "arquivo": TEST_FILE_PATH.name,
            "linha": linha,
            "coluna": coluna,
            "tipo": tipo,
            "descricao": descricao,
            "valor_encontrado": valor,
        })
        resumo_tipos[tipo] = resumo_tipos.get(tipo, 0) + 1

    # Linhas reais selecionadas para injeção controlada (longe de códigos V1/V22 nativos)
    linhas_pk_duplicada = [25, 250, 1500, 5000, 12000]
    linhas_delimitador = [40, 400, 2200, 7500, 14000]
    linhas_encoding = [52, 600, 3100, 6200, 9800, 13500]
    linhas_data_invalida = [65, 700, 4100, 8200, 11500]
    linhas_data_mista = [78, 850, 4500, 9100]
    linhas_num_texto = [90, 950, 5200, 8800, 10500, 14800]
    linhas_num_misto = [102, 1200, 6800]

    parsed_rows: list[list[str]] = []
    for ln in raw_lines:
        cols = _parse_pipe_line(ln)
        if len(cols) < TOTAL_COLUNAS:
            cols = cols + [""] * (TOTAL_COLUNAS - len(cols))
        elif len(cols) > TOTAL_COLUNAS:
            cols = cols[:TOTAL_COLUNAS]
        parsed_rows.append(cols)

    linhas_saida: list[str] = []

    for idx, cols in enumerate(parsed_rows, start=1):
        # 1) Registra erro real nativo já presente na base compilada (PESSOA alfanumérico, ex.: V22)
        cod_pessoa = (cols[1] or "").strip().strip('"')
        if cod_pessoa and not _is_valid_number(cod_pessoa) and idx not in linhas_pk_duplicada:
            add_gab(idx, "PESSOA", "numerico_texto", f"Código alfanumérico real nativo em PESSOA: {cod_pessoa}", cod_pessoa)

        # 2) Injeção de 5 violações semânticas / regras de negócio nas primeiras 15 linhas reais
        if idx == 3:
            cols[2] = "F"
            cols[8] = "254896321"
            add_gab(idx, "INSCRIÇÃO ESTADUAL", "regra_negocio", "Pessoa Física com Inscrição Estadual preenchida", "254896321")
        elif idx == 6:
            cols[2] = "F"
            cols[17] = "1500.00"
            cols[14] = "950000.00"
            add_gab(idx, "LIMITE DE CRÉDITO", "regra_negocio", "Limite de crédito desproporcional à renda", "950000.00")
        elif idx == 9:
            cols[27] = "ATIVO"
            add_gab(idx, "ATIVO", "divergencia_semantica", "Valor fora do domínio S/N no campo ATIVO", "ATIVO")
        elif idx == 12:
            cols[2] = "F"
            cols[6] = "COMERCIAL EXEMPLO LTDA"
            add_gab(idx, "CPF/CNPJ", "divergencia_semantica", "Razão social inserida no campo CPF/CNPJ", "COMERCIAL EXEMPLO LTDA")
        elif idx == 14:
            cols[5] = "1900-01-01"
            add_gab(idx, "NASCIMENTO/FUNDAÇÃO", "divergencia_semantica", "Data fictícia padronizada (1900-01-01)", "1900-01-01")

        # 3) Injeção controlada de erros estruturais ao longo da base real
        if idx in linhas_pk_duplicada:
            prev_cod = (parsed_rows[idx - 2][1] or "").strip().strip('"')
            cols[1] = prev_cod
            add_gab(idx - 1, "PESSOA", "pk_duplicada", f"Chave primária duplicada: {prev_cod}", prev_cod)
            add_gab(idx, "PESSOA", "pk_duplicada", f"Chave primária duplicada: {prev_cod}", prev_cod)

        if idx in linhas_encoding:
            cols[3] = f"JoÃ£o ConceicÃ£o {idx}"
            add_gab(idx, "NOME", "encoding", "Caractere corrompido (mojibake)", cols[3])

        if idx in linhas_data_invalida:
            cols[24] = "2020-02-31"
            add_gab(idx, "DATA EMISSÃO RG", "data_invalida", "Data inexistente no calendário", "2020-02-31")

        if idx in linhas_data_mista:
            cols[5] = "15/03/1988"

        if idx in linhas_num_texto:
            cols[14] = "ISENTO"
            add_gab(idx, "LIMITE DE CRÉDITO", "numerico_texto", "Texto em campo numérico", "ISENTO")

        if idx in linhas_num_misto:
            cols[29] = "5.000,50"

        formatted = [_quote_field(v, i) for i, v in enumerate(cols)]
        if idx in linhas_delimitador:
            formatted = formatted[:30]
            add_gab(idx, None, "delimitador", "Número de colunas divergente: 30 (esperado 32)", "30")

        linhas_saida.append("|".join(formatted))

    # Alertas em nível de coluna (formatos mistos)
    add_gab(None, "NASCIMENTO/FUNDAÇÃO", "formato_data_misto", "Formatos de data mistos (AAAA-MM-DD e DD/MM/AAAA)", "DD/MM/AAAA")
    add_gab(None, "LIMITE DE CRÉDITO MENSAL", "formato_numerico_misto", "Formatos numéricos mistos (BR e US)", "BR/US")

    TEST_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_FILE_PATH.write_text("\n".join(linhas_saida) + "\n", encoding="utf-8")
    GABARITO_PATH.write_text(json.dumps(gabarito, ensure_ascii=False, indent=2), encoding="utf-8")
    return total_linhas, gabarito, resumo_tipos


def main() -> None:
    setup_logging(level="WARNING")
    total_linhas, gabarito_raw, resumo_tipos = preparar_base_e_gabarito()
    total_validacoes = total_linhas * TOTAL_COLUNAS
    ground_truth = [Inconsistency.from_dict(item) for item in gabarito_raw]

    cfg = load_pipeline_config_for_file(None, str(TEST_FILE_PATH))
    cfg.schema_config["pk_column"] = "PESSOA"
    for spec in cfg.planilha_specs or []:
        spec.schema_config["pk_column"] = "PESSOA"

    layout_registros = None
    if cfg.layout_catalog and cfg.layout_catalog.exists():
        with open(cfg.layout_catalog, encoding="utf-8") as f:
            layout_registros = json.load(f).get("registros", {})

    print("=" * 74)
    print(f"  AVALIAÇÃO EXPERIMENTAL — BASE REAL COMPILADA ({total_linhas} LINHAS x 32 COLUNAS)")
    print(f"  TOTAL DE CAMPOS VALIDADOS: {total_validacoes:,}")
    print("=" * 74)
    print(f"Base origem:      {BASE_REAL_PATH.name}")
    print(f"Gabarito total:   {len(ground_truth)} inconsistências (432 reais nativas + 39 controladas)")
    print(f"Modelo Gemini:    {config.GEMINI_MODEL}")
    print(f"Data da execução: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print("Distribuição no gabarito:", json.dumps(resumo_tipos, ensure_ascii=False))
    print("-" * 74)

    # 1) Estrutural puro (sem RAG / sem LLM)
    config.OFFLINE_MODE = True
    pipe_est = MigrationPipeline(cfg.schema, cfg.schema_config, use_llm=False)
    res_est = pipe_est.run(
        data_paths=cfg.planilhas,
        doc_paths=None,
        export_prefix="relatorio_base_compilada_estrutural",
        planilha_specs=cfg.planilha_specs,
        layout_registros=layout_registros,
    )
    met_est = evaluate(
        predicted=res_est.inconsistencias,
        ground_truth=ground_truth,
        total_possible_checks=total_validacoes,
        timings=res_est.timings,
    )

    print("\n[1] MODO ESTRUTURAL PURO (SEM RAG / SEM LLM):")
    print(f"  Detectadas: {len(res_est.inconsistencias)} | Tempo: {res_est.timings.get('total', 0):.3f}s")
    print(f"  VP={met_est.vp} | FP={met_est.fp} | FN={met_est.fn} | VN={met_est.vn}")
    print(
        f"  Acurácia={met_est.acuracia*100:.4f}% | Precisão={met_est.precisao*100:.2f}% | "
        f"Sensibilidade={met_est.recall*100:.2f}% | F1-Score={met_est.f1_score*100:.2f}%"
    )

    # 2) Híbrido proposto (Estrutural + RAG + Google Gemini)
    config.OFFLINE_MODE = False
    config.SEMANTIC_BACKEND = "gemini"
    config.FREE_MODE = True
    pipe_hib = MigrationPipeline(cfg.schema, cfg.schema_config, use_llm=True)
    res_hib = pipe_hib.run(
        data_paths=cfg.planilhas,
        doc_paths=cfg.documentos_requisitos or None,
        export_prefix="relatorio_base_compilada_hibrido",
        planilha_specs=cfg.planilha_specs,
        layout_registros=layout_registros,
    )
    met_hib = evaluate(
        predicted=res_hib.inconsistencias,
        ground_truth=ground_truth,
        total_possible_checks=total_validacoes,
        timings=res_hib.timings,
    )

    print(f"\n[2] MODO HÍBRIDO PROPOSTO (ESTRUTURAL + RAG + {config.GEMINI_MODEL}):")
    print(f"  Detectadas: {len(res_hib.inconsistencias)} | Tempo: {res_hib.timings.get('total', 0):.3f}s")
    print(f"  VP={met_hib.vp} | FP={met_hib.fp} | FN={met_hib.fn} | VN={met_hib.vn}")
    print(
        f"  Acurácia={met_hib.acuracia*100:.4f}% | Precisão={met_hib.precisao*100:.2f}% | "
        f"Sensibilidade={met_hib.recall*100:.2f}% | F1-Score={met_hib.f1_score*100:.2f}%"
    )

    semantic_found = [i.to_dict() for i in res_hib.inconsistencias if i.fonte.startswith("semantico")]
    output_data = {
        "data_execucao": datetime.now().isoformat(),
        "modelo_llm": config.GEMINI_MODEL,
        "arquivo_base": BASE_REAL_PATH.name,
        "linhas": total_linhas,
        "colunas": TOTAL_COLUNAS,
        "total_validacoes": total_validacoes,
        "gabarito_total": len(ground_truth),
        "gabarito_por_tipo": resumo_tipos,
        "estrutural_puro": met_est.to_dict(),
        "hibrido_rag_llm": met_hib.to_dict(),
        "deteccoes_semanticas": semantic_found,
    }
    METRICAS_OUT.write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetecções semânticas ({len(semantic_found)}):")
    for s in semantic_found:
        print(f"  - Linha {s.get('linha')} | {s.get('coluna')}: {s.get('descricao')}")
    print(f"\nMétricas salvas em: {METRICAS_OUT}")
    print("=" * 74)


if __name__ == "__main__":
    main()
