#!/usr/bin/env python3
"""
Ponto de entrada simplificado para o pipeline de validação de migração ERP.

Exemplos de uso:
    python run_pipeline.py --demo                      # Demonstração completa com relatório visual
    python run_pipeline.py data/exemplo_smart_pessoa.txt  # Valida arquivo diretamente
    python run_pipeline.py --backend gemini            # Usa API do Google Gemini / Antigravity
    python run_pipeline.py --backend local             # Usa regras + RAG léxico local (offline)
    python run_pipeline.py --open                      # Abre o relatório HTML ao concluir
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import webbrowser
import warnings
from pathlib import Path

# Suprime warnings desnecessários de SSL no terminal
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.config_loader import load_pipeline_config, load_pipeline_config_for_file
from src.metrics.evaluator import evaluate
from src.models import Inconsistency
from src.pipeline import MigrationPipeline, setup_logging
from src.reporting.summary import format_console_summary


def load_gabarito(path: Path | None) -> list[Inconsistency]:
    """
    Carrega o gabarito (ground truth) de inconsistências conhecidas a partir de um JSON.
    
    Utilizado na avaliação experimental do TCC para calcular métricas de qualidade
    (Precisão, Recall, F1-Score e Acurácia) comparando o que o pipeline detectou
    com as inconsistências reais esperadas.
    """
    if not path or not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Inconsistency.from_dict(item) for item in data]


def main() -> None:
    """
    Ponto de entrada principal da aplicação via linha de comando (CLI).
    
    Responsável por:
    1. Interpretar os argumentos da linha de comando (--semantica, --backend, --open, etc.);
    2. Configurar o ambiente (modo offline, chaves de API, logging);
    3. Carregar as especificações do arquivo e documentos de requisitos (RAG);
    4. Instanciar e executar o MigrationPipeline;
    5. Exibir o resumo categorizado no terminal e gerar relatórios visuais (HTML/CSV).
    """
    parser = argparse.ArgumentParser(
        description="Pipeline TCC II — Identificação de Inconsistências em Migração ERP"
    )
    parser.add_argument(
        "arquivo_posicional",
        nargs="?",
        default=None,
        help="Arquivo a ser validado (ex: data/exemplo_smart_pessoa.txt)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Executa demonstração padrão e abre o relatório visual no navegador",
    )
    parser.add_argument(
        "--arquivo",
        default=None,
        help="Caminho do arquivo (alternativa ao argumento posicional)",
    )
    parser.add_argument(
        "--backend",
        choices=["local", "gemini", "openai"],
        default=None,
        help="Backend para análise semântica: 'local' (offline), 'gemini' (Google AI Studio) ou 'openai' (pago)",
    )
    parser.add_argument(
        "--semantica",
        action="store_true",
        help="Ativa a análise semântica (se não especificado, roda no modo estrutural básico)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Caminho do JSON de configuração (padrão: data/pipeline_config.json)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Abre o relatório HTML automaticamente no navegador após a execução",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Prefixo dos arquivos exportados em output/",
    )
    args = parser.parse_args()

    # Modo demonstração ativa automaticamente semântica e abertura do relatório
    if args.demo:
        args.semantica = True
        args.open = True

    # Define o backend semântico
    if args.backend:
        args.semantica = True
        config.SEMANTIC_BACKEND = args.backend
        if args.backend == "openai":
            config.FREE_MODE = False
        else:
            config.FREE_MODE = True
    elif args.semantica:
        # Se ativou semântica sem especificar backend, usa o que estiver no .env ou local por padrão
        if not config.SEMANTIC_BACKEND:
            config.SEMANTIC_BACKEND = "local"
        config.FREE_MODE = config.SEMANTIC_BACKEND != "openai"

    config.OFFLINE_MODE = not args.semantica

    setup_logging(level="WARNING")  # Mantém terminal limpo, logs detalhados se necessário

    target_file = args.arquivo_posicional or args.arquivo
    if target_file:
        cfg = load_pipeline_config_for_file(args.config, target_file)
    else:
        cfg = load_pipeline_config(args.config)

    layout_registros = None
    if cfg.layout_catalog and cfg.layout_catalog.exists():
        with open(cfg.layout_catalog, encoding="utf-8") as f:
            layout_registros = json.load(f).get("registros", {})

    print("\n" + "=" * 70)
    print("  PIPELINE DE VALIDAÇÃO DE DADOS ERP — TCC II (UFFS)")
    print("=" * 70)
    backend_display = (
        f"Semântica ativa via {config.SEMANTIC_BACKEND.upper()}"
        if args.semantica
        else "Validações estruturais (1 a 9)"
    )
    print(f"Modo: {backend_display}")
    print("Arquivos avaliados:")
    for p in cfg.planilhas:
        print(f"  • {p.name}")
    if cfg.documentos_requisitos:
        print("Documentação de requisitos (RAG):")
        for p in cfg.documentos_requisitos:
            print(f"  • {p.name}")
    print("-" * 70)

    pipeline = MigrationPipeline(cfg.schema, cfg.schema_config, use_llm=args.semantica)
    prefix = args.prefix or cfg.export_prefix

    result = pipeline.run(
        data_paths=cfg.planilhas,
        doc_paths=cfg.documentos_requisitos or None,
        export_prefix=prefix,
        planilha_specs=cfg.planilha_specs,
        layout_registros=layout_registros,
    )

    print(
        "\n"
        + format_console_summary(
            result.inconsistencias,
            semantic_active=args.semantica,
            backend_name=config.SEMANTIC_BACKEND,
        )
    )

    ground_truth = load_gabarito(cfg.gabarito)
    if ground_truth:
        metrics = evaluate(
            result.inconsistencias,
            ground_truth,
            total_possible_checks=cfg.total_possible_checks,
            timings=result.timings,
        )
        print("-" * 70)
        print(f"Métricas (Gabarito): F1={metrics.f1_score:.2%} | Acurácia={metrics.acuracia:.2%}")

    report_html = config.OUTPUT_DIR / f"{prefix}.html"
    report_csv = config.OUTPUT_DIR / f"{prefix}.csv"

    print("-" * 70)
    print("Tempo de execução:")
    t_load = result.timings.get("carregar", 0.0)
    t_struct = result.timings.get("validar_estrutural", 0.0)
    t_sem = result.timings.get("consultar_llm", 0.0)
    t_index = result.timings.get("indexar_rag", 0.0)
    t_total = result.timings.get("total", 0.0)
    t_identificacao = t_struct + t_sem

    print(f"  • Leitura e ingestão do arquivo:     {t_load:.4f}s ({t_load * 1000:.1f} ms)")
    if t_index > 0:
        print(f"  • Indexação RAG (requisitos):        {t_index:.4f}s ({t_index * 1000:.1f} ms)")
    print(f"  • Identificação de inconsistências: {t_identificacao:.4f}s (estrutural: {t_struct:.4f}s | semântica: {t_sem:.4f}s)")
    print(f"  • Tempo total do pipeline:           {t_total:.4f}s")
    print("-" * 70)
    from datetime import datetime
    data_exec = result.metadata.get("data_execucao") or datetime.now().strftime("%d/%m/%Y às %H:%M:%S")
    agente = result.metadata.get("agente") or (
        f"Google Gemini ({config.GEMINI_MODEL or 'gemini-3.5-flash-lite'})"
        if args.semantica and config.SEMANTIC_BACKEND == "gemini"
        else (
            "Motor Semântico Local (Offline)"
            if args.semantica and config.SEMANTIC_BACKEND == "local"
            else (
                "OpenAI GPT"
                if args.semantica and config.SEMANTIC_BACKEND == "openai"
                else "Validador Estrutural Determinístico (Regras 1 a 9)"
            )
        )
    )
    print(f"Agente utilizado: {agente}")
    print(f"Data de execução: {data_exec}")
    print(f"Relatório visual: file://{report_html.resolve()}")
    print(f"Relatório CSV:    {report_csv.name}")
    print("=" * 70 + "\n")

    if args.open and report_html.exists():
        try:
            webbrowser.open(f"file://{report_html.resolve()}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
