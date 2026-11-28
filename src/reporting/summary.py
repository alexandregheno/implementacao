"""Agrupa inconsistências em um resumo objetivo (linha + coluna)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from src.models import Inconsistency

TIPO_FRASE = {
    "encoding": "possui caractere corrompido",
    "delimitador": "possui número de colunas divergente",
    "data_invalida": "possui data inválida",
    "formato_data": "possui data em formato não reconhecido",
    "formato_data_misto": "possui formatos de data mistos",
    "numerico_texto": "possui valor numérico inválido",
    "formato_numerico_misto": "possui formatos numéricos mistos",
    "aspas_nao_escapadas": "possui aspas internas não escapadas",
    "quebra_linha_campo": "possui quebra de linha dentro do campo",
    "pk_nula": "possui chave primária vazia",
    "pk_duplicada": "possui chave primária duplicada",
    "fk_orfa": "possui chave estrangeira sem correspondência",
    "duplicidade": "possui registro duplicado",
    "orfao": "possui registro órfão",
    "nomenclatura_divergente": "possui nome de coluna divergente do padrão",
    "nomenclatura_nao_mapeada": "possui coluna sem correspondência no padrão",
    "campo_obrigatorio_ausente": "está ausente no arquivo (campo obrigatório)",
    "divergencia_semantica": "possui divergência semântica",
    "regra_negocio": "infringe regra de negócio",
}

SEVERITY_ORDER = {"critica": 0, "alta": 1, "media": 2, "baixa": 3}


@dataclass
class IssueGroup:
    arquivo: str
    coluna: str | None
    tipo: str
    severidade: str
    fonte: str
    linhas: list[int]
    valores: list[str]
    sugestao: str | None
    ocorrencias: int

    def descricao(self) -> str:
        """Gera a frase descritiva completa do grupo de erro (ex.: 'Nas linhas 1 e 3 e na coluna X possui...')."""
        return describe_group(self.linhas, self.coluna, self.tipo, self.valores)

    def linhas_texto(self) -> str:
        """Formata a lista de linhas afetadas de forma compacta (ex.: '1, 2, 3 ... (+10)')."""
        return format_linhas(self.linhas)

    def valores_texto(self, limit: int = 3) -> str:
        """Exibe uma amostra resumida dos valores incorretos encontrados nas linhas afetadas."""
        if not self.valores:
            return ""
        shown = self.valores[:limit]
        extra = len(self.valores) - limit
        text = "; ".join(shown)
        if extra > 0:
            text += f" … (+{extra})"
        return text

    def to_dict(self) -> dict[str, Any]:
        """Serializa o grupo de inconsistências para apresentação em tabelas e relatórios HTML/JSON."""
        return {
            "arquivo": self.arquivo,
            "linhas": self.linhas_texto(),
            "coluna": self.coluna or "",
            "tipo": self.tipo,
            "descricao": self.descricao(),
            "valores": self.valores_texto(),
            "ocorrencias": self.ocorrencias,
            "severidade": self.severidade,
            "sugestao": self.sugestao or "",
            "fonte": self.fonte,
        }


def format_linhas(linhas: list[int]) -> str:
    """
    Formata uma lista de números de linha de maneira resumida e visualmente limpa para o relatório.
    """
    nums = sorted(set(linhas))
    if not nums:
        return ""
    if len(nums) == 1:
        return str(nums[0])
    if len(nums) <= 8:
        return ", ".join(str(n) for n in nums)
    head = ", ".join(str(n) for n in nums[:6])
    return f"{head} … (+{len(nums) - 6})"


def _frase_linhas(linhas: list[int]) -> str | None:
    """
    Monta a cláusula textual natural de localização das linhas (ex.: 'Na linha 3' ou 'Nas linhas 1, 2 e outras 40').
    """
    nums = sorted(set(linhas))
    if not nums:
        return None
    if len(nums) == 1:
        return f"Na linha {nums[0]}"
    if len(nums) <= 8:
        listed = ", ".join(str(n) for n in nums[:-1]) + f" e {nums[-1]}"
        return f"Nas linhas {listed}"
    head = ", ".join(str(n) for n in nums[:5])
    return f"Nas linhas {head} e outras {len(nums) - 5}"


def describe_group(
    linhas: list[int],
    coluna: str | None,
    tipo: str,
    valores: list[str] | None = None,
) -> str:
    """
    Constrói a mensagem em linguagem natural unindo localização, tipo de problema e amostra de valores.
    
    Exemplo: 'Nas linhas 1 e 3 e na coluna 'PESSOA' possui chave primária duplicada: 1'.
    """
    problema = TIPO_FRASE.get(tipo, "possui dado inválido")
    loc_parts: list[str] = []
    frase_linha = _frase_linhas(linhas)
    if frase_linha:
        loc_parts.append(frase_linha)
    if coluna:
        prefix = "na" if loc_parts else "Na"
        loc_parts.append(f"{prefix} coluna '{coluna}'")
    loc = " e ".join(loc_parts) if loc_parts else "No arquivo"
    if valores:
        amostra = valores[0]
        extra = f" (e mais {len(valores) - 1})" if len(valores) > 1 else ""
        return f"{loc} {problema}: {amostra}{extra}"
    return f"{loc} {problema}"


def group_inconsistencies(issues: list[Inconsistency]) -> list[IssueGroup]:
    """
    Agrupa múltiplas ocorrências individuais de inconsistências pela causa-raiz: (arquivo, coluna, tipo).
    
    Reúne todas as linhas e valores afetados em um único IssueGroup ordenado por severidade
    (Crítica > Alta > Média > Baixa), evitando a poluição visual do relatório com milhares de linhas redundantes.
    """
    buckets: dict[tuple[str, str, str], list[Inconsistency]] = defaultdict(list)
    for issue in issues:
        key = (issue.arquivo, issue.coluna or "", issue.tipo)
        buckets[key].append(issue)

    groups: list[IssueGroup] = []
    for (arquivo, coluna, tipo), items in buckets.items():
        linhas = [int(i.linha) for i in items if i.linha is not None]
        valores: list[str] = []
        seen_vals: set[str] = set()
        for item in items:
            val = (item.valor_encontrado or "").strip()
            if val and val not in seen_vals:
                seen_vals.add(val)
                valores.append(val[:80])
        first = items[0]
        groups.append(
            IssueGroup(
                arquivo=arquivo,
                coluna=coluna or None,
                tipo=tipo,
                severidade=first.severidade,
                fonte=first.fonte,
                linhas=sorted(set(linhas)),
                valores=valores,
                sugestao=first.sugestao,
                ocorrencias=len(items),
            )
        )

    groups.sort(
        key=lambda g: (
            SEVERITY_ORDER.get(g.severidade, 99),
            g.arquivo,
            g.coluna or "",
            g.tipo,
        )
    )
    return groups


def is_semantic_issue(issue: Inconsistency) -> bool:
    """Verifica se a inconsistência tem origem em validação semântica / regras de negócio / IA."""
    fonte = str(issue.fonte).lower()
    if fonte.startswith("semantico"):
        return True
    if issue.tipo in {"divergencia_semantica", "regra_negocio", "configuracao_gemini", "erro_gemini"}:
        return True
    return False


def format_console_summary(
    issues: list[Inconsistency],
    semantic_active: bool = False,
    backend_name: str | None = None,
) -> str:
    """Texto resumido e categorizado para o terminal."""
    semantic_issues = [i for i in issues if is_semantic_issue(i)]
    structural_issues = [i for i in issues if not is_semantic_issue(i)]

    has_semantic_context = semantic_active or bool(semantic_issues)

    if not has_semantic_context:
        # Modo puramente estrutural (mantém formato conciso e compatibilidade)
        if not issues:
            return "Nenhuma inconsistência encontrada."
        groups = group_inconsistencies(issues)
        lines = [
            f"{len(issues)} ocorrência(s) em {len(groups)} problema(s):",
            "",
        ]
        for group in groups:
            sev = group.severidade.upper()
            lines.append(f"  [{sev}] {group.descricao()}")
        return "\n".join(lines)

    # Modo com validação semântica ativa ou identificada
    lines: list[str] = []

    # 1. Bloco de Validações Estruturais
    lines.append("[VALIDAÇÕES ESTRUTURAIS — Regras 1 a 9]")
    if structural_issues:
        struct_groups = group_inconsistencies(structural_issues)
        lines.append(f"  {len(structural_issues)} ocorrência(s) em {len(struct_groups)} problema(s):")
        lines.append("")
        for group in struct_groups:
            sev = group.severidade.upper()
            lines.append(f"    [{sev}] {group.descricao()}")
    else:
        lines.append("  Nenhuma inconsistência estrutural encontrada. Arquivo com formato íntegro.")

    lines.append("")

    # 2. Bloco de Validação Semântica (IA / Regras de Negócio)
    backend_tag = f" ({backend_name.upper()})" if backend_name else ""
    lines.append(f"[VALIDAÇÃO SEMÂNTICA — IA / Regras de Negócio{backend_tag}]")
    if semantic_issues:
        sem_groups = group_inconsistencies(semantic_issues)
        lines.append(f"  {len(semantic_issues)} ocorrência(s) em {len(sem_groups)} problema(s):")
        lines.append("")
        for group in sem_groups:
            sev = group.severidade.upper()
            lines.append(f"    [{sev}] {group.descricao()}")
    else:
        lines.append("  Nenhuma divergência semântica ou quebra de regra de negócio encontrada pela IA.")
        lines.append("  Arquivo em conformidade com as regras de negócio e layout de requisitos.")

    return "\n".join(lines)
