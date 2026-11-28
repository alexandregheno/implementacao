import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.evaluator import evaluate
from src.models import Inconsistency


def test_evaluator_metricas_completas():
    # Gabarito com 3 inconsistências reais esperadas
    ground_truth = [
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=1,
            coluna="PESSOA",
            tipo="pk_duplicada",
            descricao="Chave primária duplicada",
        ),
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=3,
            coluna="LIMITE DE CRÉDITO",
            tipo="numerico_texto",
            descricao="Valor numérico inválido",
        ),
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=2,
            coluna="INSCRIÇÃO ESTADUAL",
            tipo="regra_negocio",
            descricao="Pessoa física com IE",
        ),
    ]

    # Cenário A: Predição perfeita (100% VP, 0 FP, 0 FN)
    pred_perfeita = [
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=1,
            coluna="PESSOA",
            tipo="pk_duplicada",
            descricao="Chave primária duplicada",
        ),
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=3,
            coluna="LIMITE DE CRÉDITO",
            tipo="numerico_texto",
            descricao="Valor numérico inválido",
        ),
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=2,
            coluna="INSCRIÇÃO ESTADUAL",
            tipo="divergencia_semantica",  # Match semântico aceito
            descricao="Pessoa física não pode ter IE",
        ),
    ]

    m_perfeita = evaluate(pred_perfeita, ground_truth, total_possible_checks=20)
    assert m_perfeita.vp == 3
    assert m_perfeita.fp == 0
    assert m_perfeita.fn == 0
    assert m_perfeita.precisao == 1.0
    assert m_perfeita.recall == 1.0
    assert m_perfeita.f1_score == 1.0
    assert m_perfeita.vn == 17  # 20 - 3

    # Cenário B: Validação Tradicional / Sem RAG
    # Detecta 2 erros estruturais (VP=2), mas não enxerga a regra semântica (FN=1)
    # e gera 1 alarme falso (FP=1)
    pred_sem_rag = [
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=1,
            coluna="PESSOA",
            tipo="pk_duplicada",
            descricao="Chave primária duplicada",
        ),
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=3,
            coluna="LIMITE DE CRÉDITO",
            tipo="numerico_texto",
            descricao="Valor numérico inválido",
        ),
        Inconsistency(
            arquivo="exemplo_smart_pessoa.txt",
            linha=1,
            coluna="NOME",
            tipo="formato_invalido",
            descricao="Alarme falso de nome",
        ),
    ]

    m_sem_rag = evaluate(pred_sem_rag, ground_truth, total_possible_checks=20)
    assert m_sem_rag.vp == 2
    assert m_sem_rag.fp == 1
    assert m_sem_rag.fn == 1
    assert round(m_sem_rag.precisao, 2) == 0.67  # 2 / (2 + 1)
    assert round(m_sem_rag.recall, 2) == 0.67    # 2 / (2 + 1)
    assert round(m_sem_rag.f1_score, 2) == 0.67
