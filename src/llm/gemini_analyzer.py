"""Análise semântica de inconsistências via Google Gemini / Antigravity LLM (item 10)."""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

import config
from src.anonymization.anonymizer import anonymize_for_llm
from src.models import Inconsistency, Severity
from src.rag.local_retriever import LocalRetriever
from src.rag.retriever_chain import RetrieverChain

logger = logging.getLogger(__name__)

GEMINI_SYSTEM_INSTRUCTION = (
    "Você é um analista sênior de qualidade de dados especializado em migração de dados para ERPs de varejo. "
    "Sua função é analisar os dados fornecidos comparando-os com a documentação de requisitos e o schema esperado. "
    "Identifique inconsistências SEMÂNTICAS (regras de negócio violadas, significado diferente entre sistema de origem "
    "e ERP destino, campos com interpretação ambígua ou valores fora do padrão exigido pela documentação). "
    "NÃO reporte problemas puramente estruturais (encoding corrompido, delimitador irregular) que já são checados deterministamente. "
    "Responda EXCLUSIVAMENTE em formato JSON (um array de objetos). Cada objeto deve ter os campos: "
    "linha (int ou null), coluna (string ou null), tipo (string), descricao (string), "
    "valor_encontrado (string ou null), valor_esperado (string ou null), severidade ('CRITICA'|'ALTA'|'MEDIA'|'BAIXA'), "
    "sugestao (string)."
)


class GeminiSemanticAnalyzer:
    """Analisa inconsistências semânticas usando a API Google Gemini (motor do Antigravity)."""

    def __init__(self, retriever: RetrieverChain | LocalRetriever | None = None) -> None:
        """
        Inicializa o analisador semântico Gemini conectando o mecanismo RAG para busca de requisitos.
        """
        self.retriever = retriever

    def analyze(
        self,
        df: pd.DataFrame,
        arquivo: str,
        expected_schema: dict[str, dict[str, Any]],
        focus_columns: list[str] | None = None,
    ) -> list[Inconsistency]:
        """
        [Item 10 do TCC] Executa a análise semântica inteligente via Google Gemini (Google AI Studio).
        
        Fluxo executado:
        1. Consulta o retriever RAG para extrair trechos relevantes da documentação oficial do ERP;
        2. Anonimiza uma amostra representativa dos dados conforme diretrizes da LGPD (mascarando CPFs, e-mails, etc.);
        3. Envia prompt estruturado ao Gemini solicitando a identificação de regras de negócio violadas
           (ex.: campos conceituais trocados, divergências de valores com ou sem impostos);
        4. Recebe e converte a resposta estrita em JSON para instâncias de Inconsistency com severidade atribuída.
        """
        if config.OFFLINE_MODE:
            logger.info("Modo offline ativo: análise Gemini ignorada")
            return []

        if not config.GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY não configurada no .env")
            return [
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=None,
                    tipo="configuracao_gemini",
                    descricao=(
                        "GEMINI_API_KEY não foi encontrada no arquivo .env. "
                        "Obtenha uma chave gratuita em https://aistudio.google.com "
                        "ou use o modo local: python run_pipeline.py --backend local"
                    ),
                    severidade=Severity.LOW.value,
                    fonte="semantico_gemini",
                )
            ]

        columns = focus_columns or list(df.columns)
        query = f"regras de negócio campos {', '.join(columns[:5])} migração ERP valor impostos CPF CNPJ"
        context = ""
        if self.retriever:
            try:
                context = self.retriever.retrieve_context(query)
            except Exception as exc:
                logger.warning("Recuperação RAG para Gemini falhou: %s", exc)
                context = "Documentação não indexada."
        else:
            context = "Documentação de requisitos não fornecida."

        payload = anonymize_for_llm(df=df, sample_rows=15)
        schema_str = json.dumps(expected_schema, ensure_ascii=False, indent=2)
        sample_str = json.dumps(payload.get("dataframe_sample", []), ensure_ascii=False, indent=2)

        prompt = (
            f"{GEMINI_SYSTEM_INSTRUCTION}\n\n"
            f"--- DOCUMENTAÇÃO DE REQUISITOS (CONTEXTO RAG) ---\n{context}\n\n"
            f"--- SCHEMA ESPERADO ---\n{schema_str}\n\n"
            f"--- AMOSTRA DOS DADOS (ANONIMIZADA CONFORME LGPD) ---\n{sample_str}\n\n"
            f"--- COLUNAS DO ARQUIVO ANALISADO ---\n{', '.join(columns)}\n\n"
            "Retorne APENAS o JSON array com as inconsistências semânticas detectadas:"
        )

        try:
            response_text = self._call_gemini_api(prompt)
            return self._parse_response(response_text, arquivo)
        except Exception as exc:
            logger.error("Erro na chamada à API Gemini: %s", exc)
            return [
                Inconsistency(
                    arquivo=arquivo,
                    linha=None,
                    coluna=None,
                    tipo="erro_gemini",
                    descricao=f"Falha na análise semântica com Google Gemini: {exc}",
                    severidade=Severity.LOW.value,
                    fonte="semantico_gemini",
                )
            ]

    def _call_gemini_api(self, prompt: str) -> str:
        """
        Executa a chamada ao modelo Gemini via SDK oficial (google-generativeai).
        
        Se a biblioteca não estiver instalada ou houver falha de ambiente,
        aciona automaticamente o fallback HTTP REST nativo (_call_gemini_rest).
        """
        try:
            import google.generativeai as genai
            genai.configure(api_key=config.GEMINI_API_KEY)
            model_name = config.GEMINI_MODEL or "gemini-3.5-flash-lite"
            model = genai.GenerativeModel(
                model_name=model_name,
                generation_config={"temperature": 0.1, "response_mime_type": "application/json"},
            )
            response = model.generate_content(prompt)
            return response.text
        except Exception as sdk_err:
            logger.debug("Tentando fallback HTTP direto para Gemini API: %s", sdk_err)
            return self._call_gemini_rest(prompt)

    def _call_gemini_rest(self, prompt: str) -> str:
        """
        Fallback direto via requisição HTTP REST padrão (urllib) sem depender do SDK google-generativeai.
        
        Garante que o pipeline funcione mesmo em ambientes Python mínimos ou sem pacotes extras.
        """
        import urllib.request

        model_name = config.GEMINI_MODEL or "gemini-3.5-flash-lite"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            f"?key={config.GEMINI_API_KEY}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"]

    def _parse_response(self, response: str, arquivo: str) -> list[Inconsistency]:
        """
        Processa e valida a resposta em texto do Gemini, convertendo-a em instâncias de Inconsistency.
        
        Limpa eventuais delimitadores de markdown (```json ... ```) e mapeia os atributos
        (linha, coluna, tipo, severidade e sugestão de correção).
        """
        issues: list[Inconsistency] = []
        text = response.strip()

        # Limpa possíveis blocos de markdown
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()

        try:
            data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("inconsistencias", data.get("issues", [data]))
            if not isinstance(data, list):
                return issues

            for item in data:
                if not isinstance(item, dict):
                    continue
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=item.get("linha"),
                        coluna=item.get("coluna"),
                        tipo=item.get("tipo", "divergencia_semantica"),
                        descricao=item.get("descricao", "Divergência semântica detectada via Gemini"),
                        valor_encontrado=item.get("valor_encontrado"),
                        valor_esperado=item.get("valor_esperado"),
                        severidade=item.get("severidade", Severity.MEDIUM.value),
                        sugestao=item.get("sugestao"),
                        fonte="semantico_gemini",
                    )
                )
        except json.JSONDecodeError as exc:
            logger.warning("Resposta do Gemini não pôde ser convertida para JSON: %s", exc)
            if "semântic" in response.lower() or "diverg" in response.lower():
                issues.append(
                    Inconsistency(
                        arquivo=arquivo,
                        linha=None,
                        coluna=None,
                        tipo="divergencia_semantica",
                        descricao=response[:300],
                        severidade=Severity.MEDIUM.value,
                        fonte="semantico_gemini",
                    )
                )

        logger.info("Análise semântica Gemini: %d inconsistências em %s", len(issues), arquivo)
        return issues
