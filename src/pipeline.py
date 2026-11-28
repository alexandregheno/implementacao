"""Orquestrador principal do pipeline de identificação de inconsistências."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

import config
from src.ingestion.doc_loader import load_documents
from src.ingestion.file_loader import load_file
from src.ingestion.smart_pipe_loader import apply_layout_column_names, load_smart_pipe_file
from src.llm.gemini_analyzer import GeminiSemanticAnalyzer
from src.llm.inconsistency_analyzer import SemanticInconsistencyAnalyzer
from src.llm.local_semantic_analyzer import LocalSemanticAnalyzer
from src.models import Inconsistency, PipelineResult
from src.rag.indexer import KnowledgeIndexer
from src.rag.local_retriever import LocalKnowledgeBase, LocalRetriever
from src.rag.retriever_chain import RetrieverChain
from src.reporting.report_builder import export_report
from src.reporting.spinner import StatusSpinner
from src.validation.schema_matcher import match_columns_to_schema
from src.validation.structural_checks import run_all_structural_checks

logger = logging.getLogger(__name__)


def _load_all_files(
    data_paths: list[str | Path],
    planilha_specs: list[Any] | None = None,
    layout_registros: dict[str, Any] | None = None,
) -> dict[str, tuple[pd.DataFrame, dict[str, Any]]]:
    """
    Carrega múltiplos arquivos de dados (CSV, XLSX ou arquivos Smart delimitados por pipe).
    
    Aplica as especificações de cada planilha, filtrando registros específicos (ex.: '01.10')
    e mapeando os nomes reais das colunas a partir do catálogo do layout Smart.
    Retorna um dicionário mapeando o nome do arquivo para sua tupla (DataFrame, metadados).
    """
    from src.config_loader import PlanilhaSpec

    spec_map: dict[str, PlanilhaSpec] = {}
    if planilha_specs:
        for spec in planilha_specs:
            if isinstance(spec, PlanilhaSpec):
                spec_map[spec.path.name] = spec

    loaded: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
    for raw_path in data_paths:
        path = Path(raw_path)
        spec = spec_map.get(path.name)
        try:
            if spec and spec.formato == "smart_pipe":
                df, meta = load_smart_pipe_file(path, spec.registro)
                if spec.registro and layout_registros and spec.registro in layout_registros:
                    df = apply_layout_column_names(df, layout_registros[spec.registro])
                    meta["registro_layout"] = spec.registro
                loaded[path.name] = (df, meta)
            else:
                loaded[path.name] = load_file(path)
        except Exception as exc:
            logger.warning("Falha ao carregar %s: %s", path.name, exc)
    return loaded


def setup_logging(level: str | None = None) -> None:
    """
    Configura o sistema de logging do projeto com formatação padronizada.
    
    Define data, hora, nível de severidade e componente emissor do log,
    auxiliando na rastreabilidade e depuração do pipeline.
    """
    logging.basicConfig(
        level=getattr(logging, (level or config.LOG_LEVEL).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_semantic_backend(use_semantic: bool) -> str:
    """
    Determina qual mecanismo de validação semântica será utilizado.
    
    Opções:
    - 'gemini': Google Gemini via API do Google AI Studio (recomendado, rápido e gratuito);
    - 'local': Motor heurístico offline baseado em regras de negócio + RAG léxico;
    - 'openai': Modelos GPT da OpenAI (requer chave paga de API);
    - 'nenhum': Validação semântica desativada (apenas checagens estruturais 1 a 9).
    """
    if not use_semantic or config.OFFLINE_MODE:
        return "nenhum"
    backend = (config.SEMANTIC_BACKEND or "local").lower()
    if backend in {"gemini", "google"}:
        return "gemini"
    if backend in {"openai", "chatgpt"} and not config.FREE_MODE and config.OPENAI_API_KEY:
        return "openai"
    return "local"


def uses_paid_semantic() -> bool:
    """
    Verifica se a execução atual consumirá créditos de API paga (OpenAI).
    
    Útil para travas de segurança orçamentária e avisos no terminal.
    """
    return get_semantic_backend(True) == "openai"


def uses_local_semantic(use_semantic: bool) -> bool:
    """
    Verifica se a validação semântica executará de forma 100% local e gratuita.
    """
    return get_semantic_backend(use_semantic) == "local"


class MigrationPipeline:
    """
    Orquestrador central do pipeline de validação de dados de migração para ERP.
    
    Coordena as etapas em cascata:
    1. Indexação RAG dos documentos de requisitos e layouts;
    2. Ingestão e normalização dos dados legados;
    3. Checagens determinísticas estruturais (itens 1 a 9 do TCC);
    4. Mapeamento e aderência de colunas ao schema do ERP;
    5. Análise semântica e regras de negócio via IA / RAG (item 10 do TCC);
    6. Consolidação dos resultados e geração de relatórios visuais.
    """

    def __init__(
        self,
        expected_schema: dict[str, dict[str, Any]],
        schema_config: dict[str, Any] | None = None,
        use_llm: bool = True,
    ) -> None:
        """
        Inicializa o pipeline com o schema esperado do ERP destino.
        
        Args:
            expected_schema: Dicionário com os campos, tipos e obrigatoriedade esperados.
            schema_config: Configurações de chave primária, chaves de negócio e formatos.
            use_llm: Indica se a camada de inteligência artificial semântica deve ser habilitada.
        """
        self.expected_schema = expected_schema
        self.schema_config = schema_config or {}
        self.use_semantic = use_llm and not config.OFFLINE_MODE
        self._indexer: KnowledgeIndexer | None = None
        self._retriever: RetrieverChain | None = None
        self._local_kb: LocalKnowledgeBase | None = None
        self._local_retriever: LocalRetriever | None = None
        self._semantic_mode = "nenhum"

    def index_knowledge_base(self, doc_paths: list[str | Path]) -> int:
        """
        Indexa documentos de requisitos (manuais, PDFs e markdown) na base RAG.
        
        Permite que a IA consulte trechos específicos da documentação oficial
        do ERP para embasar a validação de regras de negócio.
        """
        if not doc_paths:
            return 0

        docs = load_documents(doc_paths)
        backend = get_semantic_backend(self.use_semantic)

        if backend in {"local", "gemini"}:
            self._local_kb = LocalKnowledgeBase(
                chunk_size=config.RAG_CHUNK_SIZE,
                chunk_overlap=config.RAG_CHUNK_OVERLAP,
            )
            count = self._local_kb.index_documents(docs)
            self._local_retriever = LocalRetriever(self._local_kb)
            self._semantic_mode = backend
            return count

        if backend == "openai":
            self._indexer = KnowledgeIndexer()
            count = self._indexer.index_documents(docs)
            self._retriever = RetrieverChain(self._indexer.get_vector_store())
            self._semantic_mode = "openai"
            return count

        return 0

    def run(
        self,
        data_paths: list[str | Path],
        doc_paths: list[str | Path] | None = None,
        reference_tables: dict[str, pd.DataFrame] | None = None,
        export_prefix: str = "relatorio",
        planilha_specs: list[Any] | None = None,
        layout_registros: dict[str, Any] | None = None,
    ) -> PipelineResult:
        """
        Executa o pipeline completo de identificação de inconsistências.

        Etapas do fluxo:
        1. Indexação RAG: segmenta e indexa manuais/documentações de requisitos;
        2. Ingestão de Dados: lê os arquivos legados (.csv, .xlsx, smart pipe) e metadados;
        3. Validação Estrutural: executa as 9 checagens determinísticas (encoding, delimitador,
           datas, números, aspas, quebras de linha, PKs, integridade referencial, duplicidades);
        4. Schema Matching: compara nomes de colunas com o padrão esperado do ERP destino;
        5. Validação Semântica (IA / RAG): avalia regras de negócio, conversão de impostos e
           formatos conceituais usando Google Gemini ou motor local;
        6. Consolidação e Relatórios: consolida inconsistências, calcula tempos e exporta
           relatórios em HTML, CSV e JSON.
        """
        timings: dict[str, float] = {}
        all_issues: list[Inconsistency] = []
        metadata: dict[str, Any] = {"arquivos_processados": []}

        t0 = time.perf_counter()

        # Indexar documentação (RAG local ou OpenAI)
        if self.use_semantic and doc_paths:
            t_index = time.perf_counter()
            try:
                chunks = self.index_knowledge_base(doc_paths)
                metadata["chunks_indexados"] = chunks
                metadata["modo_semantico"] = self._semantic_mode
            except Exception as exc:
                logger.warning("Indexação RAG falhou (continuando): %s", exc)
                metadata["modo_semantico"] = "falha"
            timings["indexar_rag"] = time.perf_counter() - t_index

        # Carregar arquivos
        t_load = time.perf_counter()
        loaded = _load_all_files(data_paths, planilha_specs, layout_registros)
        timings["carregar"] = time.perf_counter() - t_load

        spec_map = {}
        if planilha_specs:
            from src.config_loader import PlanilhaSpec
            for spec in planilha_specs:
                if isinstance(spec, PlanilhaSpec):
                    spec_map[spec.path.name] = spec

        t_validate = time.perf_counter()
        for file_name, (df, file_meta) in loaded.items():
            metadata["arquivos_processados"].append(file_name)
            file_path = next((str(p) for p in data_paths if Path(p).name == file_name), None)
            spec = spec_map.get(file_name)
            file_schema = (spec.schema if spec and spec.schema else self.expected_schema)
            file_schema_config = (spec.schema_config if spec and spec.schema_config else self.schema_config)

            pk = None
            for col, defs in file_schema.items():
                if defs.get("chave") or col in {"PESSOA", "CÓDIGO", "IDENTIFICADOR"} and defs.get("obrigatorio"):
                    if defs.get("tipo") == "integer" or col.endswith("*"):
                        pk = col
                        break
            if not pk:
                pk = file_schema_config.get("pk_column")

            merged_config = {**file_schema_config}
            if pk:
                merged_config["pk_column"] = pk
            merged_config["line_offset"] = 1 if file_meta.get("formato") == "smart_pipe" else 2

            date_cols = [c for c, d in file_schema.items() if d.get("tipo") == "date"]
            num_cols = [c for c, d in file_schema.items() if d.get("tipo") in {"numeric", "integer"}]
            if date_cols:
                merged_config["date_columns"] = date_cols
            if num_cols:
                merged_config["numeric_columns"] = num_cols

            structural = run_all_structural_checks(
                df=df,
                arquivo=file_name,
                file_path=file_path,
                encoding=file_meta.get("encoding"),
                delimiter=file_meta.get("delimiter", "|"),
                schema_config=merged_config,
                reference_tables=reference_tables,
            )
            all_issues.extend(structural)

            _, schema_issues = match_columns_to_schema(
                received_columns=list(df.columns),
                expected_schema=file_schema,
                threshold=config.FUZZY_MATCH_THRESHOLD,
                arquivo=file_name,
            )
            all_issues.extend(schema_issues)

        timings["validar_estrutural"] = time.perf_counter() - t_validate

        # Análise semântica (local gratuita, Gemini ou OpenAI)
        t_llm = time.perf_counter()
        active_backend = get_semantic_backend(self.use_semantic)
        if active_backend == "gemini":
            analyzer = GeminiSemanticAnalyzer(self._local_retriever)
            for file_name, (df, _) in loaded.items():
                spec = spec_map.get(file_name)
                file_schema = spec.schema if spec and spec.schema else self.expected_schema
                with StatusSpinner(f"Analisando regras de negócio e semântica via Google Gemini ({file_name})..."):
                    semantic = analyzer.analyze(df, file_name, file_schema)
                all_issues.extend(semantic)
            metadata["modo_semantico"] = "gemini"
        elif active_backend == "local" and self._local_retriever:
            analyzer = LocalSemanticAnalyzer(self._local_retriever)
            for file_name, (df, _) in loaded.items():
                spec = spec_map.get(file_name)
                file_schema = spec.schema if spec and spec.schema else self.expected_schema
                with StatusSpinner(f"Analisando regras de negócio via motor semântico local ({file_name})..."):
                    semantic = analyzer.analyze(df, file_name, file_schema)
                all_issues.extend(semantic)
            metadata["modo_semantico"] = "local"
        elif active_backend == "openai" and self._retriever:
            analyzer = SemanticInconsistencyAnalyzer(self._retriever)
            for file_name, (df, _) in loaded.items():
                try:
                    with StatusSpinner(f"Analisando regras de negócio via OpenAI ({file_name})..."):
                        semantic = analyzer.analyze(df, file_name, self.expected_schema)
                    all_issues.extend(semantic)
                except Exception as exc:
                    logger.warning("Análise semântica OpenAI falhou para %s: %s", file_name, exc)
            metadata["modo_semantico"] = "openai"
        timings["consultar_llm"] = time.perf_counter() - t_llm

        # Metadados de auditoria e execução
        from datetime import datetime
        data_exec = datetime.now().strftime("%d/%m/%Y às %H:%M:%S")
        metadata["data_execucao"] = data_exec

        if active_backend == "gemini":
            metadata["agente"] = f"Google Gemini ({config.GEMINI_MODEL or 'gemini-3.5-flash-lite'})"
        elif active_backend == "local":
            metadata["agente"] = "Motor Semântico Local (Offline)"
        elif active_backend == "openai":
            metadata["agente"] = f"OpenAI GPT ({config.OPENAI_MODEL or 'gpt-4o-mini'})"
        else:
            metadata["agente"] = "Validador Estrutural Determinístico (Regras 1 a 9)"

        # Relatório
        t_report = time.perf_counter()
        result = PipelineResult(
            inconsistencias=all_issues,
            timings=timings,
            metadata=metadata,
        )
        export_report(result, prefix=export_prefix)
        timings["gerar_relatorio"] = time.perf_counter() - t_report
        timings["total"] = time.perf_counter() - t0

        result.timings = timings
        logger.info(
            "Pipeline concluído [%s | Agente: %s | Data: %s]: %d inconsistências em %.2fs",
            metadata.get("modo_semantico", "estrutural"),
            metadata.get("agente"),
            metadata.get("data_execucao"),
            len(all_issues),
            timings["total"],
        )
        return result
