# Identificação de Inconsistências em Migração de Dados ERP

Sistema automatizado desenvolvido no contexto do TCC II (Ciência da Computação — UFFS, Campus Chapecó) para verificação de conformidade e identificação de inconsistências sintáticas e semânticas durante a migração de dados entre sistemas ERP.

> **Nota sobre privacidade e confidencialidade (LGPD):** Este repositório disponibiliza exclusivamente o código-fonte e a suíte de testes automatizados. As bases reais de clientes e os manuais proprietários da empresa estudada não são incluídos por questões de confidencialidade e conformidade com a Lei Geral de Proteção de Dados (Lei nº 13.709/2018).

---

## 1. Visão Geral

O sistema avalia arquivos de dados brutos (CSV, XLSX ou arquivos com delimitador pipe `|`) confrontando-os com as especificações de requisitos e catálogos de layouts.

O pipeline combina duas abordagens complementares:
1. **Validação Estrutural Determinística:** Regras programáticas executadas localmente (encoding, delimitadores, tipos, chaves, duplicatas e integridade referencial).
2. **Análise Semântica e Regras de Negócio (RAG + LLM):** Recuperação de contexto textual dos documentos de requisitos particionados (chunks de 500 caracteres com sobreposição de 50) e validação através de modelos de linguagem (Google Gemini, OpenAI GPT ou base de regras locais offline).

---

## 2. Instruções de Instalação e Execução

### 2.1 Preparação do Ambiente

```bash
# Criar e ativar o ambiente virtual Python
python3 -m venv .venv
source .venv/bin/activate       # Linux / macOS
# .venv\Scripts\activate        # Windows

# Instalar dependências
pip install -r requirements.txt

# Configurar variáveis de ambiente
cp .env.example .env
```

Edite o arquivo `.env` para informar as chaves de API desejadas (por exemplo, `GEMINI_API_KEY` para o Google Gemini gratuito).

### 2.2 Comandos de Execução

```bash
# Demonstração completa (validação + inicialização automática do relatório HTML)
python run_pipeline.py --demo

# Validação estrutural básica (sem chamada semântica)
python run_pipeline.py

# Validação com inferência semântica local (100% offline e sem custo de API)
python run_pipeline.py --semantica --backend local

# Validação com inferência via Google Gemini (Google AI Studio)
python run_pipeline.py --semantica --backend gemini

# Validação com inferência via OpenAI GPT-4o-mini
python run_pipeline.py --semantica --backend openai

# Validação direta de um arquivo específico
python run_pipeline.py data/exemplo_smart_pessoa.txt --semantica

# Comparativo de desempenho entre validação estrutural e semântica
python run_comparison.py

# Execução da suíte de 36 testes automatizados
pytest tests/ -v
```

---

## 3. Cobertura de Inconsistências (10 Regras do Sistema)

| # | Inconsistência | Método de Detecção | Módulo Responsável |
|---|---|---|---|
| **1** | Codificação de Caracteres (Encoding) | Detecção estatística via chardet e inspeção de mojibake | `src/validation/structural_checks.py` |
| **2** | Inconsistência de Delimitadores | Contagem estrita de colunas por linha contra o schema | `src/validation/structural_checks.py` |
| **3** | Formato de Data Inválido ou Misto | Análise sintática (ISO-8601 `AAAA-MM-DD`, `DD/MM/AAAA`, etc.) | `src/validation/structural_checks.py` |
| **4** | Formato Numérico e Ponto Flutuante | Validação de notação brasileira (`5.000,00`) vs. padrão internacional (`5000.00`) | `src/validation/structural_checks.py` |
| **5** | Aspas não Escapadas | Análise sintática de delimitadores de texto em formato tabular | `src/validation/structural_checks.py` |
| **6** | Quebras de Linha em Campos de Texto | Identificação de quebras não tratadas em campos de texto | `src/validation/structural_checks.py` |
| **7** | Integridade de Chaves Primárias/Estrangeiras | Validação de nulidade, unicidade de PK e integridade referencial de FK | `src/validation/structural_checks.py` |
| **8** | Nomenclatura Divergente de Atributos | Similaridade de cadeias (Fuzzy Matching via RapidFuzz, limiar 80) | `src/validation/schema_matcher.py` |
| **9** | Duplicidade por Chave de Negócio | Validação de unicidade para chaves compostas (CPF, CNPJ, código de pessoa) | `src/validation/structural_checks.py` |
| **10** | Divergência Semântica e Regras de Negócio | Recuperação aumentada por contexto (RAG) + Inferência LLM / Regras | `src/llm/gemini_analyzer.py` e `src/llm/local_semantic_analyzer.py` |

---

## 4. Arquitetura do Sistema e Estrutura de Diretórios

```
implementacao/
├── README.md                      # Documentação central e unificada do projeto
├── run_pipeline.py                # Ponto de entrada CLI para validação
├── run_comparison.py              # Script para benchmark entre estrutural e semântico
├── config.py                      # Gerenciamento de configurações e variáveis de ambiente
├── requirements.txt               # Especificação de dependências Python
├── .env.example                   # Modelo de configuração de ambiente
├── .env                           # Configurações locais e chaves de API
│
├── src/                           # Código-fonte modular
│   ├── ingestion/                 # Leitura de CSV, XLSX, PDF e parser de layout Smart
│   │   ├── file_loader.py         # Leitor genérico tabular com detecção de encoding
│   │   ├── doc_loader.py          # Leitor de documentação de requisitos (PDF, MD, TXT)
│   │   ├── smart_pipe_loader.py   # Leitor para arquivos delimitados por pipe do padrão Smart
│   │   └── smart_layout_parser.py # Extrator do catálogo de 52 layouts do PDF oficial
│   ├── validation/                # Validações determinísticas
│   │   ├── structural_checks.py   # Verificações 1 a 7 e 9
│   │   └── schema_matcher.py      # Verificação 8 (fuzzy matching de atributos)
│   ├── rag/                       # Recuperação Aumentada por Geração (RAG)
│   │   ├── local_retriever.py     # RAG local léxico (500 chars / 50 overlap, top-k=4)
│   │   ├── retriever_chain.py     # Construção da cadeia de prompts e contexto recuperado
│   │   ├── indexer.py             # Indexação vetorial para embeddings OpenAI
│   │   └── vector_store.py        # Integrações com FAISS e Pinecone
│   ├── llm/                       # Módulos de inferência semântica (Regra 10)
│   │   ├── gemini_analyzer.py     # Integração com Google Gemini 3.5 Flash Lite
│   │   ├── local_semantic_analyzer.py # Analisador offline baseado em regras de layout
│   │   └── inconsistency_analyzer.py  # Integração com modelos OpenAI
│   ├── anonymization/             # Proteção de dados (LGPD)
│   │   └── anonymizer.py          # Anonimização de CPF, CNPJ, e-mail e nomes antes de APIs
│   ├── reporting/                 # Consolidação e exportação de resultados
│   │   ├── report_builder.py      # Agrupador e construtor dos relatórios
│   │   ├── html_report.py         # Renderizador do relatório interativo em HTML
│   │   └── summary.py             # Sumarizador de ocorrências em texto
│   ├── metrics/                   # Avaliação estatística contra gabaritos
│   │   └── evaluator.py           # Cálculo de VP, FP, FN, Acurácia e F1-score
│   ├── models.py                  # Definições de entidades de dados (Inconsistency, Severity)
│   ├── config_loader.py           # Leitura e parsing de pipeline_config.json
│   └── pipeline.py                # Orquestrador central MigrationPipeline
│
├── data/                          # Diretório local de entrada (não versionado por LGPD/confidencialidade)
│   └── ...                        # Bases de clientes e manuais do ERP destino (inseridos localmente)
│
├── scripts/                       # Script de avaliação experimental
│   └── avaliar_base_compilada_real.py
│
├── output/                        # Artefatos gerados pelo pipeline (não versionado)
│   ├── relatorio.html             # Relatório visual consolidado
│   ├── relatorio.csv              # Resumo de inconsistências agregadas
│   ├── relatorio_detalhado.csv    # Lista analítica de todas as inconsistências
│   ├── relatorio.json             # Estrutura completa em JSON
│   └── relatorio.xlsx             # Planilha com abas Resumo e Detalhado
│
└── tests/                         # Suíte de 39 testes automatizados
    ├── test_structural_checks.py
    ├── test_local_semantic.py
    ├── test_gemini_analyzer.py
    ├── test_config_loader.py
    ├── test_evaluator.py
    ├── test_smart_layout_parser.py
    ├── test_html_report.py
    └── test_summary.py
```

---

## 5. Guia de Configuração e Formato de Importação (ERP)

O sistema suporta arquivos CSV, XLSX e arquivos texto delimitados por *pipe* (`|`) no padrão de importação do ERP destino:

### 5.1 Características do Formato Delimitado por Pipe
- **Delimitador:** caractere pipe (`|`).
- **Campos alfanuméricos:** delimitados por aspas duplas (`"`).
- **Identificador de registro:** o primeiro campo de cada linha indica o layout correspondente (exemplo: `"01.10"` para Cadastro de Pessoas, `"03.50"` para Produtos, `"02.50"` para Títulos Financeiros).
- **Padrão de datas:** formato ISO-8601 estrito (`AAAA-MM-DD`).
- **Padrão numérico:** separador decimal via ponto (`5000.00`).

### 5.2 Configuração no `pipeline_config.json`

Para validar arquivos delimitados por *pipe*, crie localmente o arquivo `data/pipeline_config.json` indicando o catálogo de layouts, a documentação de requisitos e os arquivos de entrada:

```json
{
  "layout_catalog": "data/layouts_erp.json",
  "documentos_requisitos": [
    "data/manual_layout_erp.md"
  ],
  "planilhas": [
    {
      "arquivo": "data/exemplo_pessoas.txt",
      "formato": "smart_pipe",
      "registro": "01.10"
    }
  ],
  "schema_config": {
    "business_key": ["PESSOA", "CPF/CNPJ"]
  },
  "export_prefix": "relatorio"
}
```

Para validar planilhas CSV ou Excel genéricas, defina o formato como `"csv"` ou `"xlsx"` e aponte o respectivo schema na pasta `data/schemas/` (ou deixe sem schema para que o sistema infira automaticamente as colunas).

---

## 6. Parâmetros de Configuração de Ambiente (`.env`)

| Variável | Padrão | Descrição |
|---|---|---|
| `FREE_MODE` | `true` | Quando `true`, executa sem dependência de serviços pagos |
| `SEMANTIC_BACKEND` | `gemini` | Opções: `local` (regras locais), `gemini` (Google AI Studio) ou `openai` |
| `GEMINI_API_KEY` | - | Chave de acesso à API do Google Gemini (camada gratuita) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Identificador do modelo fundacional Gemini |
| `OPENAI_API_KEY` | - | Chave de acesso da OpenAI (necessária apenas com backend `openai`) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Modelo de chat da OpenAI |
| `RAG_CHUNK_SIZE` | `500` | Extensão máxima de cada fragmento textual para RAG (caracteres) |
| `RAG_CHUNK_OVERLAP` | `50` | Sobreposição entre fragmentos sequenciais (caracteres) |
| `VECTOR_STORE_BACKEND` | `faiss` | Mecanismo de persistência vetorial (`faiss` ou `pinecone`) |
| `FUZZY_MATCH_THRESHOLD`| `80` | Limiar mínimo de similaridade para mapeamento de colunas |
