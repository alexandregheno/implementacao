#!/usr/bin/env python3
"""
Script de comparação: executa pipeline estrutural vs. semântico local (sem custo).

Usa planilhas e requisitos definidos em data/pipeline_config.json.

Uso:
    python run_comparison.py
    python run_comparison.py --config data/pipeline_config.json
    python run_comparison.py --arquivo cristal_Clientes_Fornecedors.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.config_loader import load_pipeline_config, load_pipeline_config_for_file
from src.metrics.evaluator import evaluate
from src.pipeline import MigrationPipeline, setup_logging, uses_paid_semantic
from src.models import Inconsistency


def load_ground_truth(path: Path | None) -> list[Inconsistency]:
    """
    Carrega a lista de inconsistências gabarito (ground truth) de um arquivo JSON.
    
    Permite comparar os resultados experimentais entre as diferentes abordagens
    de validação (apenas estrutural vs. com semântica).
    """
    if not path or not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Inconsistency.from_dict(item) for item in data]


def print_metrics(label: str, result, ground_truth: list[Inconsistency], total_checks: int) -> None:
    """
    Calcula e imprime as métricas formais de avaliação (Precisão, Revocação, F1 e Acurácia).
    
    Compara as inconsistências detectadas em uma execução específica ('label')
    contra o gabarito estabelecido para validação estatística no TCC.
    """
    if not ground_truth:
        return
    metrics = evaluate(
        result.inconsistencias,
        ground_truth,
        total_possible_checks=total_checks,
        timings=result.timings,
    )
    print(f"Métricas ({label}): {json.dumps(metrics.to_dict(), indent=2)}")


def main() -> None:
    """
    Executa o experimento comparativo direto entre as abordagens do projeto:
    1. Execução puramente estrutural (regras 1 a 9, offline e determinística);
    2. Execução semântica local (regras de negócio + RAG léxico offline);
    3. Execução semântica completa via LLM (Google Gemini ou OpenAI, se configurado).
    
    Compara o tempo de processamento e a taxa de detecção de cada método.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="JSON de configuração")
    parser.add_argument(
        "--arquivo",
        default=None,
        help="Valida apenas este arquivo (nome ou caminho em data/)",
    )
    args = parser.parse_args()

    setup_logging()
    if args.arquivo:
        cfg = load_pipeline_config_for_file(args.config, args.arquivo)
    else:
        cfg = load_pipeline_config(args.config)
    ground_truth = load_ground_truth(cfg.gabarito)

    layout_registros = None
    if cfg.layout_catalog and cfg.layout_catalog.exists():
        import json
        with open(cfg.layout_catalog, encoding="utf-8") as f:
            layout_registros = json.load(f).get("registros", {})

    print("Configuração:")
    print(f"  Planilhas: {[p.name for p in cfg.planilhas]}")
    print(f"  Requisitos: {[p.name for p in cfg.documentos_requisitos] or 'nenhum'}")
    print()

    doc_paths = cfg.documentos_requisitos or None

    print("=" * 60)
    print("EXECUÇÃO 1: Apenas validações estruturais")
    print("=" * 60)

    config.OFFLINE_MODE = True
    config.FREE_MODE = True
    pipeline_offline = MigrationPipeline(cfg.schema, cfg.schema_config, use_llm=False)
    result_offline = pipeline_offline.run(
        data_paths=cfg.planilhas,
        doc_paths=doc_paths,
        export_prefix=f"{cfg.export_prefix}_sem_llm",
        planilha_specs=cfg.planilha_specs,
        layout_registros=layout_registros,
    )

    print(f"Inconsistências: {len(result_offline.inconsistencias)}")
    print(f"Tempo total: {result_offline.timings.get('total', 0):.3f}s")
    for etapa, tempo in result_offline.timings.items():
        print(f"  {etapa}: {tempo:.3f}s")
    print_metrics("estrutural", result_offline, ground_truth, cfg.total_possible_checks)

    print()
    print("=" * 60)
    print("EXECUÇÃO 2: Estrutural + semântica local (RAG gratuito, sem API)")
    print("=" * 60)

    config.OFFLINE_MODE = False
    config.FREE_MODE = True
    config.SEMANTIC_BACKEND = "local"

    pipeline_local = MigrationPipeline(cfg.schema, cfg.schema_config, use_llm=True)
    result_local = pipeline_local.run(
        data_paths=cfg.planilhas,
        doc_paths=doc_paths,
        export_prefix=f"{cfg.export_prefix}_com_semantica_local",
        planilha_specs=cfg.planilha_specs,
        layout_registros=layout_registros,
    )

    semantic_count = sum(
        1 for i in result_local.inconsistencias if i.fonte.startswith("semantico")
    )
    print(f"Inconsistências: {len(result_local.inconsistencias)} (+{semantic_count} semânticas)")
    print(f"Modo: {result_local.metadata.get('modo_semantico', 'local')}")
    print(f"Tempo total: {result_local.timings.get('total', 0):.3f}s")
    for etapa, tempo in result_local.timings.items():
        print(f"  {etapa}: {tempo:.3f}s")
    print_metrics("semântica local", result_local, ground_truth, cfg.total_possible_checks)

    if uses_paid_semantic():
        print()
        print("=" * 60)
        print("EXECUÇÃO 3 (opcional): Semântica via OpenAI (API paga)")
        print("=" * 60)
        config.FREE_MODE = False
        config.SEMANTIC_BACKEND = "openai"
        pipeline_paid = MigrationPipeline(cfg.schema, cfg.schema_config, use_llm=True)
        result_paid = pipeline_paid.run(
            data_paths=cfg.planilhas,
            doc_paths=doc_paths,
            export_prefix=f"{cfg.export_prefix}_com_openai",
            planilha_specs=cfg.planilha_specs,
            layout_registros=layout_registros,
        )
        print(f"Inconsistências: {len(result_paid.inconsistencias)}")
        print_metrics("OpenAI", result_paid, ground_truth, cfg.total_possible_checks)
    else:
        print()
        print("OpenAI desabilitada (FREE_MODE=true ou SEMANTIC_BACKEND=local).")

    print()
    print("Comparação de tempo:")
    t1 = result_offline.timings.get("total", 0)
    t2 = result_local.timings.get("total", 0)
    print(f"  Estrutural: {t1:.3f}s | + Semântica local: {t2:.3f}s | Diferença: {t2 - t1:+.3f}s")
    print(f"  Custo estimado: R$ 0,00 (modo gratuito)")
    print()
    from datetime import datetime
    data_exec = datetime.now().strftime("%d/%m/%Y às %H:%M:%S")
    print("-" * 60)
    print(f"Data de execução: {data_exec}")
    print("Agentes avaliados:")
    print("  • Execução 1: Validador Estrutural Determinístico (Regras 1 a 9)")
    print("  • Execução 2: Motor Semântico Local (Offline + RAG Léxico)")
    if uses_paid_semantic():
        print(f"  • Execução 3: OpenAI GPT ({config.OPENAI_MODEL or 'gpt-4o-mini'})")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
