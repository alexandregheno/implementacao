"""Parser do layout de importação SGI Smart (PDF → JSON estruturado)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.ingestion.doc_loader import load_document

logger = logging.getLogger(__name__)

REGISTRO_HEADER = re.compile(
    r'Registro\s+tipo\s+["""\u201c]([\d.]+)["""\u201d]\s*[–-]\s*([^\n]+)',
    re.IGNORECASE,
)
ARQUIVO_PATTERN = re.compile(
    r'Arquivo\s+(\d+)\s*[-–]\s*Importação\s+de\s+(.+?)(?=Registro\s+tipo|Arquivo\s+\d|\Z)',
    re.IGNORECASE | re.DOTALL,
)
TIPOS = ("Character", "Integer", "Numeric", "Date", "Timestamp", "Boolean", "Integerr")
TIPO_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in TIPOS) + r")\b",
    re.IGNORECASE,
)
PAGE_INLINE_PATTERN = re.compile(
    r"^.*?Release\s+[\d.]+\s*[-–]?\s*(?:Fevereiro|Janeiro|Março|Abril|Maio|Junho|Julho|"
    r"Agosto|Setembro|Outubro|Novembro|Dezembro)?\s*(?:de\s+\d{4})?\s*",
    re.IGNORECASE,
)


def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_field_name(name: str) -> str:
    return _normalize_spaces(name.replace("*", "").upper())


def _map_tipo(tipo: str) -> str:
    t = tipo.strip().lower()
    return "integer" if t == "integerr" else t


def _find_type_in_line(line: str) -> tuple[str | None, int, int]:
    match = TIPO_PATTERN.search(line)
    if not match:
        return None, -1, -1
    return match.group(1), match.start(), match.end()


def _strip_page_artifacts(text: str) -> str:
    cleaned = re.sub(r"\bP A G E\s*\d*\b", "", text, flags=re.IGNORECASE)
    return _normalize_spaces(cleaned)


def _is_page_footer_line(line: str) -> bool:
    token = line.strip()
    if token in {"P", "A", "G", "E"}:
        return True
    if re.fullmatch(r"\d{1,2}", token):
        return True
    if re.match(r"^Release\s+[\d.]", token, re.IGNORECASE) and not _find_type_in_line(token)[0]:
        return True
    return False


def _strip_release_prefix(line: str) -> str:
    if not re.search(r"Release\s+[\d.]", line, re.IGNORECASE):
        return line
    return _normalize_spaces(PAGE_INLINE_PATTERN.sub("", line))


def _is_enum_continuation(line: str) -> bool:
    token = line.strip()
    if re.match(r"^[a-z][a-z0-9_]*$", token):
        return True
    patterns = (
        r"^\d+\s*[–-]\s*",
        r"^[SN]\s*[–-]\s*",
        r"^\d+\s*=\s*",
        r"^[A-Z]\s*[–-]\s*\S",
    )
    return any(re.match(pattern, token, re.IGNORECASE) for pattern in patterns)


def _is_description_continuation(line: str) -> bool:
    token = line.strip()
    if not token or _find_type_in_line(token)[0]:
        return False
    if _is_enum_continuation(token) or _is_page_footer_line(token):
        return False
    if token[0].islower():
        return True
    if re.match(
        r"^(caso|nota|diferente|brancos\.|desconsiderar|referentes|inclus|"
        r"automaticamente|obrigatoriamente|relacionado|enviar|somente|"
        r"preços|de desconto|de cadastro|atual\.|valor|data|se não|"
        r"deve existir|para todas|para o|em registro|do tipo|"
        r"obs\.:|obs\.|será|sera)",
        token,
        re.IGNORECASE,
    ):
        return True
    words = token.split()
    if words:
        lower_ratio = sum(1 for word in words if word and word[0].islower()) / len(words)
        if lower_ratio >= 0.5:
            return True
    return False


def _is_field_name_line(line: str) -> bool:
    token = line.strip()
    if not token or _is_page_footer_line(token):
        return False
    if _find_type_in_line(token)[0] or _is_enum_continuation(token):
        return False
    if _is_description_continuation(token):
        return False
    words = token.split()
    if not words:
        return False

    def _looks_like_field_word(word: str) -> bool:
        core = word.rstrip("*")
        if not core:
            return True
        upper_chars = sum(1 for char in core if char.isupper() or char in "./")
        return upper_chars >= len(core) * 0.5

    return sum(1 for word in words if _looks_like_field_word(word)) / len(words) >= 0.7


def _extract_campos(bloco: str) -> list[dict[str, Any]]:
    """Extrai campos linha a linha após cabeçalho CAMPO TIPO DESCRIÇÃO."""
    marker = re.search(r"(?:CAMPO\s+)?TIPO\s+DESCRIÇÃO\s*", bloco, re.IGNORECASE)
    if not marker:
        return []

    linhas = bloco[marker.end():].split("\n")
    campos: list[dict[str, Any]] = []
    buffer_nome = ""
    i = 0

    while i < len(linhas):
        linha = _normalize_spaces(linhas[i])
        if not linha:
            i += 1
            continue
        if linha.upper().startswith("RELEASE") and not _find_type_in_line(linha)[0]:
            i += 1
            continue
        if re.match(r"^P\s+A\s+G\s+E", linha, re.IGNORECASE):
            buffer_nome = ""
            i += 1
            continue
        if _is_page_footer_line(linha):
            buffer_nome = _strip_page_artifacts(buffer_nome)
            i += 1
            continue
        if linha.startswith("Registro tipo") or linha.startswith("Arquivo "):
            break

        linha = _strip_release_prefix(linha)
        if not linha:
            i += 1
            continue

        if campos and _is_enum_continuation(linha):
            campos[-1]["descricao"] = _normalize_spaces(f"{campos[-1]['descricao']} {linha}")
            i += 1
            continue

        if campos and _is_description_continuation(linha):
            campos[-1]["descricao"] = _normalize_spaces(f"{campos[-1]['descricao']} {linha}")
            i += 1
            continue

        tipo, start, end = _find_type_in_line(linha)
        if tipo:
            if start == 0:
                nome_part = buffer_nome
                desc_part = linha[end:].strip()
            else:
                nome_part = _normalize_spaces(f"{buffer_nome} {linha[:start]}".strip())
                desc_part = linha[end:].strip()
            buffer_nome = ""

            if nome_part and nome_part.upper() != "CAMPO":
                nome_final = _normalize_field_name(nome_part)
                if nome_final.endswith("IDENTIFICAÇÃO") or nome_final == "ÇÃO IDENTIFICAÇÃO":
                    nome_final = "IDENTIFICAÇÃO"
                campos.append({
                    "nome": nome_final,
                    "tipo": _map_tipo(tipo),
                    "chave": "*" in nome_part,
                    "obrigatorio": "*" in nome_part,
                    "descricao": desc_part,
                })
            i += 1
            continue

        if _is_field_name_line(linha):
            buffer_nome = _strip_page_artifacts(_normalize_spaces(f"{buffer_nome} {linha}".strip()))
        i += 1

    return campos


def validate_layout_catalog(catalog: dict[str, Any]) -> list[dict[str, str]]:
    """
    Realiza testes de sanidade no catálogo parseado do layout Smart.
    
    Identifica potenciais fusões indevidas de linhas (ex.: texto de rodapé de página ou
    itens de enumeração misturados ao nome do campo), assegurando que o catálogo JSON esteja consistente.
    """
    issues: list[dict[str, str]] = []
    enum_markers = ("DINHEIRO", "CHEQUE", "VALE ALIMENT", "CARTÃO DE CRÉDITO")
    abbrev_with_dot = re.compile(r"\b(?:REG|NR|VL|CÓD|UN|OBS)\.", re.IGNORECASE)

    for code, registro in catalog.get("registros", {}).items():
        for campo in registro.get("campos", []):
            name = campo.get("nome", "")
            if re.search(r"P\s*A\s*G\s*E", name, re.IGNORECASE):
                issues.append({"registro": code, "campo": name, "motivo": "page_footer"})
            normalized = abbrev_with_dot.sub(lambda m: m.group(0).replace(".", ""), name)
            for match in re.finditer(r"([^.]+)\.\s+([A-ZÁÉÍÓÚÃÕ])", normalized):
                before = match.group(1).strip()
                words = before.split()
                if len(words) >= 3 or any(word and word[0].islower() for word in words):
                    issues.append({"registro": code, "campo": name, "motivo": "sentence_fragment"})
                    break
            if len(name.split()) > 8:
                issues.append({"registro": code, "campo": name, "motivo": "long_name"})
            if any(marker in name.upper() for marker in enum_markers):
                issues.append({"registro": code, "campo": name, "motivo": "enum_in_name"})
    return issues


def parse_layout_text(text: str) -> dict[str, Any]:
    """
    Analisa o texto do manual oficial do SGI Smart e extrai o catálogo estruturado de arquivos e registros.
    
    Identifica seções, códigos de registro (ex.: '01.10', '02.15'), campos, tipos de dados primitivos,
    obrigatoriedade e regras de preenchimento.
    """
    text = text.replace("\r\n", "\n").replace("\u201c", '"').replace("\u201d", '"').replace("–", "-")

    catalog: dict[str, Any] = {
        "fonte": "layout_importacao_smart_2.2.5",
        "sistema": "SGI Smart / Sólidus",
        "versao": "2.2.5",
        "formato_arquivo": {
            "delimitador": "|",
            "fim_linha": "CR+LF",
            "character_entre_aspas": True,
            "descricao": "Arquivo texto pipe-delimited; IDENTIFICAÇÃO = código do registro",
        },
        "tipos_dados": {
            "Character": "Alfanumérico entre aspas",
            "Integer": "Número inteiro",
            "Numeric": "Decimal com ponto (.)",
            "Date": "AAAA-MM-DD entre aspas",
            "Timestamp": "AAAA-MM-DD HH:mm:SS entre aspas",
        },
        "arquivos": {},
        "registros": {},
    }

    for match in ARQUIVO_PATTERN.finditer(text):
        num = match.group(1).zfill(2)
        nome = _normalize_spaces(match.group(2))
        if "(NÃO IMPLEMENTADO" in nome.upper():
            nome = nome.split("(")[0].strip()
        catalog["arquivos"][num] = {"nome": nome, "registros": []}

    headers = list(REGISTRO_HEADER.finditer(text))
    for idx, match in enumerate(headers):
        codigo = match.group(1).strip()
        titulo = _normalize_spaces(match.group(2))
        start = match.end()
        end = headers[idx + 1].start() if idx + 1 < len(headers) else len(text)
        bloco = text[start:end]
        campos = _extract_campos(bloco)
        arquivo_num = codigo.split(".")[0]

        catalog["registros"][codigo] = {
            "codigo": codigo,
            "titulo": titulo,
            "arquivo": arquivo_num,
            "campos": campos,
        }
        if arquivo_num in catalog["arquivos"]:
            if codigo not in catalog["arquivos"][arquivo_num]["registros"]:
                catalog["arquivos"][arquivo_num]["registros"].append(codigo)

    logger.info("Layout parseado: %d registros", len(catalog["registros"]))
    return catalog


def parse_layout_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """
    Lê o PDF oficial da especificação do ERP Smart e o converte em catálogo estruturado JSON.
    """
    text = load_document(pdf_path)
    result = parse_layout_text(text)
    result["pdf_origem"] = str(Path(pdf_path).name)
    return result


def registro_to_schema(registro: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Converte as definições de um registro específico do layout Smart no formato de schema esperado pelo pipeline.
    
    Gera o dicionário de regras por coluna (tipo, obrigatoriedade, chave primária e descrição).
    """
    schema: dict[str, dict[str, Any]] = {}
    for campo in registro.get("campos", []):
        schema[campo["nome"]] = {
            "tipo": campo["tipo"],
            "obrigatorio": campo.get("chave", False),
            "descricao": campo.get("descricao", ""),
            "chave": campo.get("chave", False),
        }
    return schema


def load_layout_catalog(path: str | Path) -> dict[str, Any]:
    """
    Carrega o catálogo de layouts Smart a partir de um arquivo JSON salvo previamente.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_layout_catalog(catalog: dict[str, Any], output_path: str | Path) -> Path:
    """
    Persiste o catálogo estruturado de layouts em formato JSON para uso determinístico e rápido pelo pipeline.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    return path
