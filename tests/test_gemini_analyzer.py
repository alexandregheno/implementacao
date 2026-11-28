"""Testes unitários para o analisador semântico do Google Gemini (Antigravity)."""

import json
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

import config
from src.llm.gemini_analyzer import GeminiSemanticAnalyzer
from src.models import Severity


def test_gemini_analyzer_missing_key():
    with patch.object(config, "GEMINI_API_KEY", ""):
        with patch.object(config, "OFFLINE_MODE", False):
            analyzer = GeminiSemanticAnalyzer()
            df = pd.DataFrame({"NOME": ["Empresa A"], "VALOR": [100.0]})
            issues = analyzer.analyze(df, "teste.csv", {})
            assert len(issues) == 1
            assert issues[0].tipo == "configuracao_gemini"
            assert "GEMINI_API_KEY" in issues[0].descricao


def test_gemini_analyzer_offline_mode():
    with patch.object(config, "OFFLINE_MODE", True):
        analyzer = GeminiSemanticAnalyzer()
        df = pd.DataFrame({"NOME": ["Empresa A"]})
        issues = analyzer.analyze(df, "teste.csv", {})
        assert issues == []


def test_gemini_parse_response_markdown_json():
    analyzer = GeminiSemanticAnalyzer()
    raw_response = """
    Aqui está a análise:
    ```json
    [
        {
            "linha": 2,
            "coluna": "CPF_CNPJ",
            "tipo": "divergencia_semantica",
            "descricao": "CPF com máscara",
            "valor_encontrado": "123.456.789-00",
            "valor_esperado": "12345678900",
            "severidade": "MEDIA",
            "sugestao": "Remover máscara"
        }
    ]
    ```
    """
    issues = analyzer._parse_response(raw_response, "exemplo.csv")
    assert len(issues) == 1
    assert issues[0].coluna == "CPF_CNPJ"
    assert issues[0].linha == 2
    assert issues[0].tipo == "divergencia_semantica"
    assert issues[0].fonte == "semantico_gemini"


def test_gemini_parse_response_dict_wrapper():
    analyzer = GeminiSemanticAnalyzer()
    raw_response = json.dumps({
        "inconsistencias": [
            {
                "linha": 5,
                "coluna": "VALOR",
                "tipo": "regra_negocio",
                "descricao": "Valor total diverge da soma dos itens",
                "severidade": "ALTA"
            }
        ]
    })
    issues = analyzer._parse_response(raw_response, "vendas.csv")
    assert len(issues) == 1
    assert issues[0].linha == 5
    assert issues[0].coluna == "VALOR"
    assert issues[0].severidade == "ALTA"
