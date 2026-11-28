"""Modelos de dados compartilhados pelo pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Nível de severidade de uma inconsistência."""

    LOW = "baixa"
    MEDIUM = "media"
    HIGH = "alta"
    CRITICAL = "critica"


@dataclass
class Inconsistency:
    """Representa uma inconsistência identificada no arquivo de dados."""

    arquivo: str
    linha: int | None
    coluna: str | None
    tipo: str
    descricao: str
    valor_encontrado: str | None = None
    valor_esperado: str | None = None
    severidade: str = Severity.MEDIUM.value
    sugestao: str | None = None
    fonte: str = "estrutural"  # estrutural | semantico | schema

    def to_dict(self) -> dict[str, Any]:
        """
        Converte a inconsistência em um dicionário Python serializável.
        
        Facilita a exportação estruturada para relatórios JSON, CSV e DataFrames do pandas.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Inconsistency:
        """
        Reconstrói uma instância de Inconsistency a partir de um dicionário.
        
        Utilizado no carregamento do gabarito (ground truth) e na desserialização de relatórios.
        """
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class PipelineResult:
    """Resultado consolidado da execução do pipeline."""

    inconsistencias: list[Inconsistency] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """
        Serializa o resultado completo da execução do pipeline.
        
        Gera uma estrutura unificada contendo a lista de inconsistências, tempos por etapa
        (ingestão, validação estrutural, LLM) e metadados da execução.
        """
        return {
            "inconsistencias": [i.to_dict() for i in self.inconsistencias],
            "timings": self.timings,
            "metadata": self.metadata,
        }
