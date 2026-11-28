"""Carrega configuração de planilhas, requisitos e schema a partir de JSON."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import config

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = config.DATA_DIR / "pipeline_config.json"


@dataclass
class PlanilhaSpec:
    """Especificação de um arquivo de dados a validar."""

    path: Path
    formato: str = "auto"  # auto | csv | xlsx | smart_pipe
    registro: str | None = None  # ex.: 01.10 (layout Smart)
    schema: dict[str, dict[str, Any]] | None = None
    schema_config: dict[str, Any] | None = None

    @property
    def nome(self) -> str:
        return self.path.name


@dataclass
class PipelineConfig:
    """Configuração de entrada do pipeline."""

    planilhas: list[Path]
    planilha_specs: list[PlanilhaSpec]
    documentos_requisitos: list[Path]
    schema: dict[str, dict[str, Any]]
    schema_config: dict[str, Any] = field(default_factory=dict)
    layout_catalog: Path | None = None
    layout_pdf: Path | None = None
    gabarito: Path | None = None
    export_prefix: str = "relatorio"
    total_possible_checks: int = 50
    config_path: Path | None = None

    def validate(self) -> None:
        """
        Valida a consistência dos caminhos configurados.
        
        Garante que os arquivos de dados e documentos de requisitos indicados
        existam em disco antes de iniciar o processamento do pipeline.
        """
        missing = [s.path for s in self.planilha_specs if not s.path.exists()]
        if missing:
            raise FileNotFoundError(
                "Planilha(s) não encontrada(s):\n" + "\n".join(f"  - {p}" for p in missing)
            )
        missing_docs = [p for p in self.documentos_requisitos if not p.exists()]
        if missing_docs:
            logger.warning(
                "Documento(s) de requisitos não encontrado(s):\n%s",
                "\n".join(f"  - {p}" for p in missing_docs),
            )


def _resolve_path(path_str: str, base: Path) -> Path:
    """
    Resolve um caminho de arquivo de forma segura.
    
    Se o caminho for relativo, resolve-o a partir do diretório base do projeto.
    """
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _parse_planilha_entry(
    entry: str | dict[str, Any],
    base: Path,
    default_schema: dict[str, dict[str, Any]],
    layout_registros: dict[str, Any] | None,
) -> PlanilhaSpec:
    """
    Processa uma entrada de planilha definida no JSON de configuração.
    
    Identifica o formato do arquivo, associa o schema esperado correspondente
    (seja via layout catalog Smart ou schema JSON dedicado) e retorna a especificação PlanilhaSpec.
    """
    if isinstance(entry, str):
        return PlanilhaSpec(path=_resolve_path(entry, base))

    path = _resolve_path(entry["arquivo"], base)
    formato = entry.get("formato", "auto")
    registro = entry.get("registro")
    schema = default_schema
    schema_config = entry.get("schema_config")

    if registro and layout_registros:
        reg = layout_registros.get(registro)
        if reg:
            from src.ingestion.smart_layout_parser import registro_to_schema
            schema = registro_to_schema(reg)
        else:
            logger.warning("Registro '%s' não encontrado no layout_catalog", registro)

    if entry.get("schema"):
        schema_path = _resolve_path(entry["schema"], base)
        if schema_path.exists():
            with open(schema_path, encoding="utf-8") as f:
                schema = json.load(f)
        else:
            if path.exists():
                logger.warning("Schema não encontrado: %s — inferindo do CSV", schema_path)
                schema, _ = infer_schema_from_csv(path)
            else:
                logger.warning("Schema não encontrado e planilha ausente: %s", schema_path)

    return PlanilhaSpec(
        path=path,
        formato=formato,
        registro=registro,
        schema=schema,
        schema_config=schema_config,
    )


def infer_schema_from_csv(csv_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Infere automaticamente o schema esperado e tipos a partir das colunas de um arquivo CSV.
    
    Utiliza heurísticas de nomenclatura (ex.: colunas contendo 'data', 'valor', 'código')
    para deduzir tipos de dados (date, numeric, texto) e chaves primárias quando não
    houver um schema formal pré-configurado.
    """
    from src.ingestion.file_loader import load_file

    df, _meta = load_file(csv_path)
    date_hints = ("data", "vencimento", "emissão", "emissao", "recebimento", "pagamento", "registro", "previsão", "previsao")
    num_hints = ("valor", "preço", "preco", "desconto", "juros", "imposto", "liquido", "líquido", "saldo")

    schema: dict[str, dict[str, Any]] = {}
    date_cols: list[str] = []
    num_cols: list[str] = []

    for col in df.columns:
        lower = col.lower()
        if any(h in lower for h in date_hints):
            tipo = "date"
            date_cols.append(col)
        elif any(h in lower for h in num_hints):
            tipo = "numeric"
            num_cols.append(col)
        else:
            tipo = "texto"
        schema[col] = {
            "tipo": tipo,
            "obrigatorio": False,
            "descricao": f"Coluna: {col}",
            "chave": False,
        }

    pk = None
    for candidate in ("CNPJ ou CPF", "Código", "Código*", "PESSOA", "Descrição", "Parcela"):
        if candidate in schema:
            pk = candidate
            schema[candidate]["obrigatorio"] = True
            schema[candidate]["chave"] = True
            break

    business_key = [pk] if pk else []
    if "CNPJ ou CPF" in schema:
        business_key = ["CNPJ ou CPF"]

    schema_config = {
        "business_key": business_key,
        "date_columns": date_cols,
        "numeric_columns": num_cols,
        "pk_column": pk,
    }
    return schema, schema_config


def build_planilha_spec_from_path(path: Path, formato: str = "auto") -> PlanilhaSpec:
    """
    Constrói dinamicamente a especificação PlanilhaSpec para um arquivo informado via terminal.
    
    Identifica automaticamente se o arquivo é um Smart Pipe (analisando o token inicial como '01.10'),
    associa as colunas oficiais do layout Smart ou infere tipos e chaves se for um CSV convencional.
    """
    # Detectar se o arquivo é no padrão Smart Pipe
    detected_formato = formato
    registro_detectado = None
    if formato == "auto" or formato == "csv":
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
                first_line = f.readline().strip()
                if "|" in first_line:
                    token = first_line.split("|")[0].strip('"\r\n ')
                    catalog_path = config.DATA_DIR / "layouts_smart.json"
                    if catalog_path.exists():
                        with open(catalog_path, encoding="utf-8") as cat_f:
                            catalog = json.load(cat_f).get("registros", {})
                            if token in catalog:
                                detected_formato = "smart_pipe"
                                registro_detectado = token
        except Exception:
            pass

    if detected_formato == "auto":
        detected_formato = "csv"

    schema_path = config.DATA_DIR / "schemas" / f"{path.stem}_schema.json"
    schema_config: dict[str, Any] | None = None

    if schema_path.exists():
        with open(schema_path, encoding="utf-8") as f:
            schema = json.load(f)
    elif detected_formato == "smart_pipe" and registro_detectado:
        # Gerar schema a partir do registro do layout Smart
        catalog_path = config.DATA_DIR / "layouts_smart.json"
        with open(catalog_path, encoding="utf-8") as cat_f:
            campos = json.load(cat_f).get("registros", {}).get(registro_detectado, {}).get("campos", [])
        schema = {}
        date_cols = []
        num_cols = []
        for c in campos:
            nome = c["nome"]
            tipo = c.get("tipo", "character").lower()
            if tipo == "date":
                stipo = "date"
                date_cols.append(nome)
            elif tipo in {"numeric", "integer"}:
                stipo = "numeric"
                num_cols.append(nome)
            else:
                stipo = "texto"
            schema[nome] = {"tipo": stipo, "obrigatorio": c.get("obrigatorio", False), "chave": c.get("chave", False)}
        schema_config = {
            "date_columns": date_cols,
            "numeric_columns": num_cols,
            "business_key": ["PESSOA", "CPF/CNPJ"] if "PESSOA" in schema else [],
        }
    else:
        schema, schema_config = infer_schema_from_csv(path)

    return PlanilhaSpec(
        path=path.resolve(),
        formato=detected_formato,
        registro=registro_detectado,
        schema=schema,
        schema_config=schema_config,
    )


def load_pipeline_config(config_path: str | Path | None = None) -> PipelineConfig:
    """
    Carrega o arquivo JSON central de configuração do pipeline (ex.: data/pipeline_config.json).
    
    Lê a lista de planilhas a validar, schemas associados, documentos de requisitos para o RAG,
    catálogo de layouts Smart e gabarito de avaliação experimental.
    """
    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {cfg_path}")

    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)

    base = config.PROJECT_ROOT

    default_schema: dict[str, dict[str, Any]] = {}
    if raw.get("schema"):
        schema_path = _resolve_path(raw["schema"], base)
        if schema_path.exists():
            with open(schema_path, encoding="utf-8") as f:
                default_schema = json.load(f)
        else:
            logger.warning("Schema não encontrado: %s", schema_path)

    layout_catalog_path = raw.get("layout_catalog")
    layout_catalog: Path | None = None
    layout_registros: dict[str, Any] | None = None
    if layout_catalog_path:
        layout_catalog = _resolve_path(layout_catalog_path, base)
        if layout_catalog.exists():
            with open(layout_catalog, encoding="utf-8") as f:
                layout_registros = json.load(f).get("registros", {})
        else:
            logger.warning("layout_catalog não encontrado: %s", layout_catalog)

    layout_pdf_raw = raw.get("layout_pdf")
    layout_pdf = _resolve_path(layout_pdf_raw, base) if layout_pdf_raw else None

    entries = raw.get("planilhas", [])
    if not entries:
        raise ValueError("Configure ao menos uma planilha em 'planilhas'")

    filtered_entries: list[str | dict[str, Any]] = []
    for entry in entries:
        path = _resolve_path(entry, base) if isinstance(entry, str) else _resolve_path(entry["arquivo"], base)
        if path.exists():
            filtered_entries.append(entry)
        else:
            name = path.name
            logger.warning("Planilha não encontrada (ignorada): %s", name)
    if not filtered_entries:
        raise ValueError("Nenhuma planilha encontrada em 'planilhas'")
    entries = filtered_entries

    specs = [_parse_planilha_entry(e, base, default_schema, layout_registros) for e in entries]

    if not default_schema:
        for spec in specs:
            if spec.schema:
                default_schema = spec.schema
                break

    documentos = [_resolve_path(p, base) for p in raw.get("documentos_requisitos", [])]

    gabarito_raw = raw.get("gabarito")
    gabarito = _resolve_path(gabarito_raw, base) if gabarito_raw else None

    pipeline_cfg = PipelineConfig(
        planilhas=[s.path for s in specs],
        planilha_specs=specs,
        documentos_requisitos=documentos,
        schema=default_schema,
        schema_config=raw.get("schema_config", {}),
        layout_catalog=layout_catalog,
        layout_pdf=layout_pdf,
        gabarito=gabarito if gabarito and gabarito.exists() else None,
        export_prefix=raw.get("export_prefix", "relatorio"),
        total_possible_checks=int(raw.get("total_possible_checks", 50)),
        config_path=cfg_path.resolve(),
    )
    pipeline_cfg.validate()
    logger.info(
        "Config: %d planilha(s), %d doc(s), layout=%s",
        len(specs),
        len(documentos),
        layout_pdf.name if layout_pdf else "não",
    )
    return pipeline_cfg


def resolve_data_path(path_str: str) -> Path:
    """
    Localiza o arquivo de dados em múltiplos caminhos possíveis do projeto.
    
    Busca o caminho absoluto fornecido, na raiz do projeto ou na pasta data/,
    evitando erros de 'arquivo não encontrado' quando o usuário digita apenas o nome do arquivo.
    """
    raw = Path(path_str)
    if raw.is_absolute() and raw.exists():
        return raw.resolve()

    base = config.PROJECT_ROOT
    candidates = [
        base / raw,
        config.DATA_DIR / raw.name,
        config.DATA_DIR / raw,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Arquivo não encontrado: {path_str}\n"
        f"Tente: data/{raw.name}"
    )


def filter_pipeline_config(cfg: PipelineConfig, arquivo: str) -> PipelineConfig:
    """
    Filtra a configuração global do pipeline para executar a validação sobre um único arquivo.
    
    Isola a planilha especificada, ajusta o prefixo do relatório de saída e mantém
    os requisitos RAG e layouts pertinentes.
    """
    path = resolve_data_path(arquivo)
    name_lower = path.name.lower()

    def _matches(spec: PlanilhaSpec) -> bool:
        if spec.path.resolve() == path:
            return True
        return spec.path.name.lower() == name_lower

    matching = [s for s in cfg.planilha_specs if _matches(s)]
    if not matching:
        compact = name_lower.replace("_", "").replace("-", "")
        matching = [
            s for s in cfg.planilha_specs
            if compact in s.path.name.lower().replace("_", "").replace("-", "")
        ]

    if not matching:
        raise ValueError(
            f"'{path.name}' não está listado em {cfg.config_path.name}. "
            f"Use --config data/pipeline_config_cristal.json ou inclua o arquivo no JSON."
        )

    spec = matching[0]
    if len(matching) > 1:
        logger.warning(
            "Vários arquivos correspondem a '%s'; usando %s",
            arquivo,
            spec.path.name,
        )

    file_schema = spec.schema or cfg.schema
    file_schema_config = spec.schema_config or cfg.schema_config

    filtered = PipelineConfig(
        planilhas=[spec.path],
        planilha_specs=[spec],
        documentos_requisitos=cfg.documentos_requisitos,
        schema=file_schema,
        schema_config=file_schema_config,
        layout_catalog=cfg.layout_catalog,
        layout_pdf=cfg.layout_pdf,
        gabarito=cfg.gabarito,
        export_prefix=f"relatorio_{path.stem}",
        total_possible_checks=cfg.total_possible_checks,
        config_path=cfg.config_path,
    )
    filtered.validate()
    return filtered


def load_pipeline_config_for_file(
    config_path: str | Path | None,
    arquivo: str,
) -> PipelineConfig:
    """
    Carrega ou infere sob demanda a configuração do pipeline para um arquivo arbitrário.
    
    Tenta localizar o arquivo nos JSONs de configuração existentes; se não encontrar,
    cria uma configuração dinâmica com auto-detecção de layout e schema inferido.
    """
    path = resolve_data_path(arquivo)

    try:
        cfg = load_pipeline_config(config_path)
        return filter_pipeline_config(cfg, str(path))
    except ValueError:
        pass

    cristal_path = config.DATA_DIR / "pipeline_config_cristal.json"
    if cristal_path.exists():
        try:
            cristal_cfg = load_pipeline_config(cristal_path)
            return filter_pipeline_config(cristal_cfg, str(path))
        except ValueError:
            pass

    base_cfg = load_pipeline_config(config_path) if config_path else load_pipeline_config()
    spec = build_planilha_spec_from_path(path)
    docs = base_cfg.documentos_requisitos
    if not docs and (config.DATA_DIR / "layout_importacao_smart_2.2.5.md").exists():
        docs = [config.DATA_DIR / "layout_importacao_smart_2.2.5.md"]

    return PipelineConfig(
        planilhas=[spec.path],
        planilha_specs=[spec],
        documentos_requisitos=docs,
        schema=spec.schema or {},
        schema_config=spec.schema_config or {},
        layout_catalog=base_cfg.layout_catalog,
        layout_pdf=base_cfg.layout_pdf,
        gabarito=base_cfg.gabarito,
        export_prefix=f"relatorio_{path.stem}",
        total_possible_checks=base_cfg.total_possible_checks,
        config_path=base_cfg.config_path,
    )
