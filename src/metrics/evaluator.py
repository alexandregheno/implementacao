"""Cálculo de VP/FP/FN/VN, acurácia, precisão, recall, F1 e tempo de execução."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from src.models import Inconsistency

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Estrutura de dados com as métricas quantitativas de avaliação do pipeline.

    Armazena os contadores da matriz de confusão (VP, FP, FN, VN) e os indicadores
    estatísticos clássicos calculados por comparação com o gabarito empírico.
    """

    vp: int = 0  # Verdadeiro positivo (inconsistência real detectada corretamente)
    fp: int = 0  # Falso positivo (inconsistência apontada erroneamente)
    fn: int = 0  # Falso negativo (inconsistência real não detectada)
    vn: int = 0  # Verdadeiro negativo (dado correto validado sem alerta)
    total: int = 0
    acuracia: float = 0.0
    taxa_erro: float = 0.0
    precisao: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    timings: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Converte as métricas de avaliação em dicionário serializável (JSON/Relatórios).

        Returns:
            dict contendo contadores da matriz de confusão, percentuais arredondados
            e métricas temporais de execução.
        """
        return {
            "vp": self.vp,
            "fp": self.fp,
            "fn": self.fn,
            "vn": self.vn,
            "total": self.total,
            "acuracia": round(self.acuracia, 4),
            "taxa_erro": round(self.taxa_erro, 4),
            "precisao": round(self.precisao, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
            "timings": self.timings or {},
        }


def _issue_key(issue: Inconsistency | dict[str, Any]) -> tuple:
    """Extrai uma tupla canônica de identificação para comparação entre inconsistências.

    Normaliza os atributos essenciais (arquivo, linha, coluna e tipo de falha)
    para permitir correspondência determinística com o gabarito.

    Args:
        issue: Instância de Inconsistency ou dicionário com os campos da anomalia.

    Returns:
        Tupla (arquivo, linha, coluna, tipo) padronizada para chave de busca.
    """
    if isinstance(issue, Inconsistency):
        data = issue.to_dict()
    else:
        data = issue
    return (
        str(data.get("arquivo", "")),
        data.get("linha"),
        str(data.get("coluna", "")),
        str(data.get("tipo", "")),
    )


def _fuzzy_match(issue_a: Inconsistency | dict, issue_b: Inconsistency | dict) -> bool:
    """Determina se duas inconsistências reportadas referem-se ao mesmo problema fundamental.

    Aplica correspondência multinível:
    1. Match exato: todos os campos (arquivo, linha, coluna, tipo) idênticos.
    2. Match parcial: mesmo arquivo, coluna e tipo (tolerando pequenas variações de linha).
    3. Match semântico: equivalência entre divergências semânticas e regras de negócio.

    Args:
        issue_a: Primeira inconsistência a comparar.
        issue_b: Segunda inconsistência a comparar.

    Returns:
        True se representarem a mesma falha conceitual, False caso contrário.
    """
    key_a = _issue_key(issue_a)
    key_b = _issue_key(issue_b)

    # Match exato por chave
    if key_a == key_b:
        return True

    # Match parcial: mesmo arquivo, tipo e coluna (linha pode variar)
    if (
        key_a[0] == key_b[0]
        and key_a[2] == key_b[2]
        and key_a[3] == key_b[3]
        and key_a[2]
    ):
        return True

    # Match de equivalência para datas inválidas vs formato de data
    date_types = {"data_invalida", "formato_data"}
    if (
        key_a[0] == key_b[0]
        and key_a[2] == key_b[2]
        and key_a[3] in date_types
        and key_b[3] in date_types
    ):
        return True

    # Match semântico: local vs LLM (Gemini/OpenAI) vs gabarito
    fonte_a = str(issue_a.fonte if isinstance(issue_a, Inconsistency) else issue_a.get("fonte", ""))
    fonte_b = str(issue_b.fonte if isinstance(issue_b, Inconsistency) else issue_b.get("fonte", ""))
    tipo_a, tipo_b = key_a[3], key_b[3]
    sem_a = tipo_a in {"divergencia_semantica", "regra_negocio"} or fonte_a.startswith("semantico")
    sem_b = tipo_b in {"divergencia_semantica", "regra_negocio"} or fonte_b.startswith("semantico")
    if (
        key_a[0] == key_b[0]
        and key_a[2] == key_b[2]
        and sem_a
        and sem_b
    ):
        return True

    return False


def evaluate(
    predicted: list[Inconsistency],
    ground_truth: list[Inconsistency],
    total_possible_checks: int | None = None,
    timings: dict[str, float] | None = None,
) -> EvaluationMetrics:
    """Calcula as métricas estatísticas comparando as falhas preditas com o gabarito manual.

    Executa o matching das anomalias para quantificar Verdadeiros Positivos (VP),
    Falsos Positivos (FP), Falsos Negativos (FN) e Verdadeiros Negativos (VN),
    derivando Acurácia, Precisão, Revocação (Recall) e F1-Score do experimento.

    Args:
        predicted: Inconsistências identificadas pelo pipeline.
        ground_truth: Inconsistências reais mapeadas no gabarito de teste.
        total_possible_checks: Total teórico de verificações para cômputo de VN.
        timings: Dicionário contendo os tempos medidos por etapa do pipeline.

    Returns:
        Instância de EvaluationMetrics consolidada com todas as métricas calculadas.
    """
    matched_pred: set[int] = set()
    matched_truth: set[int] = set()

    for i, pred in enumerate(predicted):
        for j, truth in enumerate(ground_truth):
            if j in matched_truth:
                continue
            if _fuzzy_match(pred, truth):
                matched_pred.add(i)
                matched_truth.add(j)
                break

    vp = len(matched_pred)
    fp = len(predicted) - vp
    fn = len(ground_truth) - len(matched_truth)

    # VN: verificações corretas sem inconsistência reportada
    if total_possible_checks is not None:
        vn = max(0, total_possible_checks - vp - fp - fn)
        total = total_possible_checks
    else:
        vn = 0
        total = vp + fp + fn + vn
        if total == 0:
            total = max(len(predicted), len(ground_truth), 1)

    acuracia = (vp + vn) / total if total > 0 else 0.0
    taxa_erro = (fp + fn) / total if total > 0 else 0.0
    precisao = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    recall = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    f1 = 2 * precisao * recall / (precisao + recall) if (precisao + recall) > 0 else 0.0

    metrics = EvaluationMetrics(
        vp=vp,
        fp=fp,
        fn=fn,
        vn=vn,
        total=total,
        acuracia=acuracia,
        taxa_erro=taxa_erro,
        precisao=precisao,
        recall=recall,
        f1_score=f1,
        timings=timings,
    )

    logger.info(
        "Avaliação: VP=%d FP=%d FN=%d VN=%d | Acurácia=%.2f%% F1=%.2f",
        vp, fp, fn, vn, acuracia * 100, f1 * 100,
    )
    return metrics
