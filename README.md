# Renda anual e Teorema de Bayes — Census Income (UCI Adult)

Projeto de análise exploratória, probabilidade bayesiana e classificação sobre dados **reais** do Censo dos EUA de 1994.

**Pergunta investigada:** dadas as características de uma pessoa (idade, escolaridade, estado civil, ocupação, jornada etc.), qual a probabilidade de a renda anual dela ser **maior que US$ 50 mil**?

| | |
|---|---|
| **Dataset** | Adult / Census Income — UCI Machine Learning Repository |
| **Link** | https://archive.ics.uci.edu/dataset/2/adult |
| **Instâncias** | 48.842 brutas (adult.data + adult.test) → 48.786 após limpeza |
| **Atributos** | 14 + alvo (6 quantitativos, 8 qualitativos) |
| **Variável alvo** | `renda` — categórica binária: `<=50K` / `>50K` |

## Integrante

- João Pedro Lopes Maués Batista (projeto individual)

## Como executar

Requer Python 3.10+.

1. Crie o ambiente virtual e ative-o. No Windows (cmd) use `.venv\Scripts\activate`; no Linux/Mac, `source .venv/bin/activate`.

```bash
python -m venv .venv
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Rode o pipeline, que faz a limpeza, o treino e avaliação dos modelos e as figuras (cerca de 1 minuto):

```bash
python run_pipeline.py
```

4. Abra o dashboard, que fica em http://localhost:8501:

```bash
streamlit run app.py
```

Os dados brutos já estão em `data/raw/`. Os arquivos gerados (`data/processed/`, `models/`) não vão para o repositório; se não existirem, o próprio dashboard executa o pipeline na primeira abertura. Atalho para abrir o dashboard direto numa seção: `http://localhost:8501/?aba=2`.

## Estrutura

```
├── app.py                    Dashboard interativo (Streamlit + Plotly)
├── run_pipeline.py           Executa o pipeline completo
├── src/
│   ├── config.py             Caminhos, mapeamentos de categorias, preditores, paleta
│   ├── limpeza.py            Tratamento e limpeza + engenharia de atributos (com log justificado)
│   ├── bayes.py              Teorema de Bayes implementado à mão (sem bibliotecas)
│   ├── modelos.py            Regressão Logística, Random Forest, métricas e validação cruzada
│   ├── analise.py            Funções da EDA (taxas, V de Cramér, correlação, calibração)
│   └── figuras.py            Figuras estáticas do relatório
├── tests/test_bayes.py       Testes do Bayes manual (contagens, normalização, consistência)
├── data/raw/                 adult.data, adult.test, adult.names (originais da UCI)
├── data/processed/           adult_limpo.csv, predicoes_teste.csv (gerados, fora do git)
├── models/modelos.pkl        Modelos treinados (gerado, fora do git)
├── reports/                  relatorio_limpeza.json, metricas.json, figuras/ (gerados)
└── docs/RELATORIO_TECNICO.md Relatório técnico
```

## Etapas do projeto

1. **Tratamento e limpeza** (`src/limpeza.py`): remoção de espaços, unificação de rótulos do alvo (`>50K.` → `>50K`), `?` → NaN, conversão de tipos, remoção de 52 duplicatas e 4 registros contraditórios, ausentes tratados conforme o mecanismo de ausência (categoria "Desconhecido" para trabalho e ocupação; país de origem mantido vazio e ignorado), winsorização de horas, log de capital, remoção de colunas redundantes, engenharia de 9 atributos e padronização z-score (no pipeline de ML). Cada etapa grava justificativa e impacto em `reports/relatorio_limpeza.json`.
2. **Análise exploratória**: distribuições, correlação de Pearson (numéricas), V de Cramér (categóricas), taxas por categoria e interações.
3. **Teorema de Bayes** (`src/bayes.py`): priori P(C), verossimilhanças P(xᵢ|C) por contagem com suavização de Laplace, evidência P(X) e posteriori P(C|X) — **somente Python puro** (`math`, `collections`). Nenhuma biblioteca de ML é usada no Bayes.
4. **Classificação**: Regressão Logística e Random Forest (scikit-learn), avaliados com acurácia, precisão, recall, F1, ROC AUC, matriz de confusão, calibração e validação cruzada de 5 folds.
5. **Dashboard** (`app.py`): Seção 1 (análise dos dados, com filtros), Seção 2 (classificação de um novo registro pelos três métodos, com o cálculo bayesiano passo a passo), Seção 3 (desempenho) e aba de tratamento dos dados.

## Resultados (conjunto de teste, 9.758 registros)

| Método | Acurácia | Precisão | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Bayes (manual) | 0,838 | 0,651 | **0,698** | **0,674** | 0,896 |
| Regressão Logística | 0,842 | 0,713 | 0,572 | 0,635 | 0,893 |
| Random Forest | **0,864** | **0,803** | 0,571 | 0,668 | **0,916** |

Detalhes e interpretação em [`docs/RELATORIO_TECNICO.md`](docs/RELATORIO_TECNICO.md).
