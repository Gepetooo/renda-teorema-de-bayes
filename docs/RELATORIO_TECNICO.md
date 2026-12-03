# Relatório Técnico — Renda anual e Teorema de Bayes

**Integrante:** João Pedro Lopes Maués Batista
**Repositório:** _link do GitHub_
**Dataset:** Adult (Census Income) — UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/2/adult

---

## 1. Descrição do dataset

| Item | Descrição |
|---|---|
| **Origem** | Extração do banco do Censo dos EUA de 1994 (Barry Becker), disponibilizada por Ronny Kohavi e Barry Becker no UCI Machine Learning Repository |
| **Domínio** | Socioeconômico — características demográficas e de trabalho de adultos |
| **Arquivos** | `adult.data` (32.561 registros) e `adult.test` (16.281 registros) |
| **Instâncias** | 48.842 brutas → **48.786 após a limpeza** |
| **Atributos originais** | 14 + alvo: 6 quantitativos (`age`, `fnlwgt`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`) e 8 qualitativos (`workclass`, `education`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `native_country`) |
| **Variável alvo** | `income` → renomeada para **`renda`**: categórica binária, `<=50K` (76,1%) ou `>50K` (23,9%) |

**Problema investigado:** dadas as características de uma pessoa, qual a probabilidade de a renda anual ser maior que US$ 50 mil, ou seja, P(renda = >50K | características)?

## 2. Justificativa da escolha

- **Dados reais**: vêm do Censo dos EUA, não foram gerados artificialmente.
- **Mistura de variáveis qualitativas e quantitativas**: permite usar gráficos e medidas de associação diferentes para cada tipo (correlação de Pearson para as numéricas e V de Cramér para as categóricas).
- **Precisa de tratamento de verdade**: tem valores ausentes codificados como `?`, rótulos do alvo inconsistentes entre os arquivos (`>50K` vs. `>50K.`), espaços em branco em todas as categorias, duplicatas, registros contraditórios, colunas redundantes e distribuições muito assimétricas, com valores-teto (`capital_gain = 99999`). Sem esses tratamentos o dataset não serve para análise.
- **Variável alvo categórica natural** e tamanho adequado (~49 mil registros). Mesmo as categorias menos frequentes têm contagens suficientes para estimar P(xᵢ|C) por frequência, que é exatamente o que o Teorema de Bayes precisa.
- **Problema relevante e interpretável**: os fatores associados à renda (escolaridade, ocupação, jornada) são fáceis de explicar, o que ajuda a avaliar se os resultados probabilísticos fazem sentido.

## 3. Tratamentos aplicados

Todo o tratamento está em `src/limpeza.py`. Cada etapa grava em `reports/relatorio_limpeza.json` quantos registros afetou, a justificativa e o impacto esperado; as etapas e quantos registros cada uma afetou também aparecem no dashboard, na aba *Tratamento dos Dados*.

![Ausentes](../reports/figuras/fig01_ausentes.png)

| # | Tratamento | Afetados | Justificativa técnica | Impacto esperado |
|---|---|---|---|---|
| 1 | União de `adult.data` e `adult.test` | 48.842 | Mesmo esquema nos dois arquivos. Unidos, recebem a mesma limpeza e permitem uma divisão treino/teste estratificada própria | Base única |
| 2 | Remoção de espaços (`' Private'` → `'Private'`) | 439.578 células | Todas as categorias vêm com espaço à esquerda. Sem remover, o valor `'?'` nem é reconhecido | Categorias comparáveis |
| 3 | Unificação do alvo (`>50K.` → `>50K`) | 16.281 | No arquivo de teste os rótulos terminam com ponto, o que dava **4 classes** em vez de 2 | Alvo binário consistente |
| 4 | `?` → `NaN` | workclass 2.799, occupation 2.809, native_country 857 | `?` é o marcador de ausência usado pelo dataset | Ausentes explícitos |
| 5 | Conversão de tipos | 6 numéricas (`int64`), 9 categóricas (`category`) | Operações estatísticas corretas e menos memória | — |
| 6 | Remoção de duplicatas exatas | **52** | Registros idênticos em todas as 15 colunas, inclusive `fnlwgt`, um peso amostral quase único, são repetições de coleta. Eles inflariam as contagens do Bayes e poderiam aparecer tanto no treino quanto no teste. Antes da etapa 3 só 29 eram detectadas: unificar o alvo revelou duplicatas *entre* os dois arquivos | Contagens sem viés de repetição |
| 7 | Remoção de inconsistentes | 4 | `relationship = Husband` com `sex = Female` (ou `Wife` com `Male`) é contraditório na codificação do Censo de 1994. As faixas válidas também foram verificadas (idade 17–90, horas 1–99, escolaridade 1–16): nenhum valor fora delas | Menos ruído |
| 8 | Ausentes em `workclass`/`occupation` → categoria **"Desconhecido"** | 2.795 (+10 `Never-worked` → "Sem ocupação") | Os dois campos faltam **juntos**, e a taxa de >50K nesse grupo é **9,4%**, contra 23,9% no geral. A ausência é **informativa (MNAR)**. Imputar pela moda (`Private`) apagaria esse padrão, e excluir perderia 5,7% da base | Nenhum registro descartado; a ausência vira informação |
| 9 | Ausentes em `native_country` → **mantidos como ausentes (ignorados)** | 854 | São só 1,7% dos registros, e a taxa de >50K nesse grupo (25,7%) é praticamente igual à geral, o que indica **ausência aleatória**. Como o país não entra nos modelos, não há motivo para inventar um valor: o campo fica vazio e as análises de origem desconsideram esses registros | Nenhum registro descartado e nenhum valor inventado |
| 10 | Outliers em `hours_per_week` → **winsorização P1–P99** [8, 80] | 773 | Pela regra do IQR, **28%** dos registros seriam "outliers", porque metade das pessoas trabalha exatamente 40h e o IQR fica estreito demais. Por isso usamos percentis. Os extremos (1h, 99h) são raros e pesam muito na Regressão Logística | Menor influência dos extremos |
| 11 | `capital_gain` / `capital_loss` → **log(1 + x)** | 244 registros com 99.999 (teto) | ~92% das pessoas têm ganho zero e a cauda é extrema. O valor 99.999 é um teto de codificação, e **100%** desses registros têm renda >50K: é sinal real, não erro, por isso **não foi removido** | Distribuição menos assimétrica |
| 12 | `age` = 90 → **mantido** | 54 | O IQR marcaria idades acima de 78, mas são idades plausíveis (o Censo limita a 90). No Bayes a idade é discretizada (65+) | Preserva os idosos |
| 13 | Remoção de `fnlwgt` e `education` | 2 colunas | `fnlwgt` é um peso amostral, não uma característica da pessoa. `education` tem correspondência **1:1** com `education_num` (verificado) | Sem redundância |
| 14 | Engenharia de atributos | 9 novos | Ver abaixo | Atributos mais informativos |
| 15 | Padronização z-score | 5 numéricas | Feita no *pipeline* de ML (`StandardScaler`), ajustada **somente no treino** para não vazar informação do teste. A Regressão Logística é sensível à escala; Random Forest e Bayes não | Coeficientes comparáveis e convergência estável |

**Engenharia de atributos:**
- `faixa_etaria` (17–24 … 65+) e `faixa_horas` (até 34h, 35–40h, 41–50h, mais de 50h): o Bayes estima P(xᵢ|C) por **contagem**, por isso as variáveis contínuas precisam ser discretizadas.
- `escolaridade`: os 16 níveis viraram 8. Pré-escola até o 12º ano foram unidos porque são raros e têm taxas de >50K semelhantes (1–7%).
- `movimentacao_capital` (Nenhuma / Perda / Ganho < 5 mil / Ganho ≥ 5 mil): verificamos que **ganho e perda nunca ocorrem juntos**, então as duas colunas viram uma só.
- `estado_civil` (7 → 5), `vinculo` (8 → 6) e `ocupacao` (14 + Desconhecido): categorias raras foram agrupadas, como `Married-AF-spouse` (37), `Never-worked` (10) e `Armed-Forces` (15). Todas as categorias foram traduzidas para português.
- `origem` (EUA / Outro país) e `alvo_binario` (0/1).

Trecho do código (ausência informativa e winsorização):

```python
m_trab = df["workclass"].isna() & df["occupation"].isna()
taxa_aus = (df.loc[m_trab, "income"] == ">50K").mean()
df.loc[m_trab, ["workclass", "occupation"]] = "Desconhecido"

p01, p99 = df["hours_per_week"].quantile([0.01, 0.99])
df["horas_semana"] = df["hours_per_week"].clip(p01, p99)
df["log_ganho_capital"] = np.log1p(df["capital_gain"])
```

## 4. Insights da análise exploratória

| | |
|---|---|
| ![Alvo](../reports/figuras/fig02_alvo.png) | ![Idade](../reports/figuras/fig03_idade.png) |

1. **Classes desbalanceadas (Fig. 2).** Só 23,9% das pessoas têm renda >50K. Esse é o valor da **probabilidade a priori**. Um classificador que respondesse sempre "≤50K" acertaria 76%, por isso a acurácia sozinha não basta e também medimos precisão, recall e F1.
2. **A idade tem efeito em "U invertido" (Fig. 3 e 10).** Renda alta é rara antes dos 25 anos (1%), chega ao pico entre 45 e 54 (39%) e cai depois dos 65 (21%). A distribuição de idade da classe >50K é deslocada para a direita.

| | |
|---|---|
| ![Escolaridade](../reports/figuras/fig05_escolaridade.png) | ![Estado civil](../reports/figuras/fig06_estado_civil.png) |

3. **A escolaridade tem efeito crescente e quase monotônico (Fig. 5):** de 6% (médio incompleto) a 74% (escola profissional). Entre os atributos numéricos, é o de maior correlação com o alvo (r = 0,33, Fig. 8).
4. **O estado civil é o atributo mais associado à renda (Fig. 6 e 9; V de Cramér = 0,45):** 45% dos casados têm renda >50K, contra 5% dos solteiros. Boa parte disso é efeito de idade: a idade média dos solteiros é 28 anos, contra 43 dos casados. O estado civil funciona como um marcador de fase da vida e de estabilidade na carreira.

| | |
|---|---|
| ![Ocupação](../reports/figuras/fig07_ocupacao.png) | ![Capital](../reports/figuras/fig12_capital.png) |

5. **Ocupações de gestão e especializadas** (Executivo/Gerência 48%, Profissional especializado 45%) contrastam com serviço doméstico (1%) e outros serviços (4%) (Fig. 7).
6. **Ganho de capital ≥ 5 mil é quase sinônimo de renda alta (90%)**, mas atinge só 5% das pessoas. Curiosamente, quem declara **perda** de capital também tem taxa alta (50%), porque ter capital para perder já indica renda (Fig. 12).

| | |
|---|---|
| ![Correlação](../reports/figuras/fig08_correlacao.png) | ![Cramér](../reports/figuras/fig09_cramer.png) |

7. **As correlações entre as variáveis numéricas são fracas (|r| ≤ 0,15, Fig. 8)**, então não há multicolinearidade forte. Cada uma se relaciona com o alvo com r entre 0,14 e 0,33. O V de Cramér (Fig. 9) ordenou os atributos categóricos e orientou a escolha dos preditores. **Raça (0,10) e origem (0,04)** têm associação fraca e, por razões éticas, ficaram fora dos modelos.

| | |
|---|---|
| ![Idade x escolaridade](../reports/figuras/fig10_idade_escolaridade.png) | ![Sexo x estado civil](../reports/figuras/fig11_sexo_estado_civil.png) |

8. **Há interação entre idade e escolaridade (Fig. 10):** um doutor de 17–24 anos quase nunca ganha >50K, mas entre 45–54 a taxa chega a 84%. O efeito de um atributo depende do outro, o que **viola a hipótese de independência** do Naive Bayes (ver seção 6).
9. **Diferença entre sexos (Fig. 11):** 30% dos homens e 11% das mulheres têm renda >50K, e a diferença persiste *dentro* de cada estado civil. Isso reflete a desigualdade presente nos dados de 1994 e **não indica causalidade**. Como modelos treinados nesses dados reproduzem esse viés, discutimos essa limitação na conclusão.

## 5. Análise probabilística — Teorema de Bayes

**Variável alvo:** `renda` ∈ {≤50K, >50K}.
**Preditores (8, categóricos):** faixa etária, escolaridade, estado civil, ocupação, vínculo, faixa de horas, sexo e movimentação de capital. Foram escolhidos pela associação com o alvo (Fig. 9), deixando de fora `relationship` (redundante com estado civil + sexo), raça e origem.

A implementação está em `src/bayes.py` e usa **somente Python puro** (`math`, `collections`), sem nenhuma biblioteca de ML. O modelo é estimado no conjunto de treino (39.028 registros).

### 5.1 Fórmulas

$$P(C\mid X)=\frac{P(X\mid C)\,P(C)}{P(X)},\qquad P(X)=\sum_{c}P(X\mid c)\,P(c)$$

- **Priori P(C):** frequência relativa da classe no treino.
- **Verossimilhança P(X|C):** estimar a distribuição conjunta dos 8 atributos exigiria contar cada combinação possível, e o número de combinações passa de 300 mil, mais do que o número de registros. Por isso adotamos a hipótese **ingênua** de independência condicional:
  $P(X\mid C)\approx\prod_i P(x_i\mid C)$
- Cada **P(xᵢ|C)** é estimado por contagem com **suavização de Laplace** (α = 1), para que uma categoria nunca vista com uma classe não zere o produto inteiro:
  $P(x_i\mid C)=\dfrac{n(x_i,C)+1}{n(C)+K_i}$, em que $K_i$ é o número de categorias do atributo $i$.
- Por estabilidade numérica, o cálculo usa a **soma de logaritmos** e depois normaliza (log-sum-exp). O resultado é idêntico ao do produto direto, e os testes conferem isso.

### 5.2 Probabilidades a priori (treino)

| Classe | Contagem | P(C) |
|---|---|---|
| ≤50K | 29.684 | **0,7606** |
| >50K | 9.344 | **0,2394** |

### 5.3 Validação do teorema com um único atributo

Com um só atributo não é preciso supor independência, e a fórmula de Bayes deve reproduzir exatamente a contagem direta (função `bayes_um_atributo`):

| x | P(C=>50K) | P(x \| >50K) | P(x) | P(>50K \| x) pela fórmula | P(>50K \| x) por contagem direta |
|---|---|---|---|---|---|
| Graduação | 0,2394 | 2.626/9.344 = 0,2810 | 6.369/39.028 = 0,1632 | 0,2810 × 0,2394 / 0,1632 = **0,4123** | 2.626/6.369 = **0,4123** |
| Casado(a) | 0,2394 | 8.015/9.344 = 0,8578 | 17.971/39.028 = 0,4605 | **0,4460** | 8.015/17.971 = **0,4460** |

Os dois caminhos coincidem. O teorema apenas **inverte a condicional** usando a priori e a evidência.

### 5.4 Exemplo completo (novo registro)

Pessoa de **40 anos**, **graduada**, **casada**, **profissional especializado**, **setor privado**, **45 h/semana**, **sexo masculino**, **sem movimentação de capital**.

![Verossimilhanças](../reports/figuras/fig18_verossimilhanca.png)

| Atributo | Valor | n(x, ≤50K) | P(x\|≤50K) | n(x, >50K) | P(x\|>50K) | Razão |
|---|---|---|---|---|---|---|
| Faixa etária | 35–44 | 6.566 | 0,2212 | 3.227 | 0,3452 | 1,56 |
| Escolaridade | Graduação | 3.743 | 0,1261 | 2.626 | 0,2809 | 2,23 |
| Estado civil | Casado(a) | 9.956 | 0,3354 | 8.015 | 0,8574 | 2,56 |
| Ocupação | Prof. especializado | 2.666 | 0,0898 | 2.247 | 0,2402 | 2,67 |
| Vínculo | Setor privado | 21.124 | 0,7115 | 5.927 | 0,6340 | 0,89 |
| Horas | 41–50h | 4.326 | 0,1457 | 2.849 | 0,3049 | 2,09 |
| Sexo | Masculino | 18.251 | 0,6148 | 7.913 | 0,8468 | 1,38 |
| Capital | Nenhuma | 27.530 | 0,9273 | 6.419 | 0,6868 | 0,74 |

| | ≤50K | >50K |
|---|---|---|
| P(X\|C) = Π P(xᵢ\|C) | 4,967 × 10⁻⁵ | 2,245 × 10⁻³ |
| P(X\|C)·P(C) | 3,778 × 10⁻⁵ | 5,375 × 10⁻⁴ |
| P(X) = soma | 5,753 × 10⁻⁴ | |
| **P(C\|X)** | **6,57%** | **93,43%** |

**Interpretação.** Sem nenhuma informação, a chance de >50K é 23,9% (a priori). Cada característica multiplica as *chances* (odds) pela sua razão de verossimilhança. Ocupação (×2,67), estado civil (×2,56) e escolaridade (×2,23) puxam para >50K; não ter ganho de capital (×0,74) e o setor privado (×0,89) puxam um pouco para ≤50K. Depois de observar tudo, a probabilidade **a posteriori** sobe para **93,4%**. Em contraste, uma mulher de 22 anos, solteira, com ensino médio e em "outros serviços" tem P(>50K|X) ≈ **0,003%**: as razões 0,04 (idade), 0,15 (estado civil) e 0,13 (ocupação) derrubam a crença inicial.

**Cuidado conceitual:** os 8 atributos não são independentes. Idade, estado civil e escolaridade estão correlacionados (Fig. 10), então o Naive Bayes "conta a mesma evidência mais de uma vez" e empurra as probabilidades para os extremos. Para o exemplo acima, a Regressão Logística e o Random Forest dão 67,5% e 71,4%. A classe prevista é a mesma; a **confiança** é que é maior no Bayes. A curva de calibração (Fig. 16) confirma esse comportamento.

## 6. Resultados da classificação

**Algoritmos:** **Regressão Logística** (linear, interpretável, com numéricas padronizadas e categóricas em one-hot) e **Random Forest** (300 árvores, profundidade máxima 14, mínimo de 5 registros por folha; captura interações não lineares). Os dois recebem a **mesma informação** que o Bayes, só que com idade, anos de estudo, horas e capital na forma contínua.

**Protocolo:** divisão 80/20 estratificada (semente 42), **o mesmo conjunto de teste (9.758 registros) para os três métodos** e validação cruzada estratificada de 5 folds. Classe positiva: >50K. Regra de decisão: P(>50K) ≥ 0,5.

| Método | Acurácia | Precisão | Recall | F1 | ROC AUC | Acurácia CV (5 folds) |
|---|---|---|---|---|---|---|
| Bayes (manual) | 0,838 | 0,651 | **0,698** | **0,674** | 0,896 | 0,836 ± 0,002 |
| Regressão Logística | 0,842 | 0,713 | 0,572 | 0,635 | 0,893 | 0,844 ± 0,003 |
| Random Forest | **0,864** | **0,803** | 0,571 | 0,668 | **0,916** | 0,863 ± 0,003 |

| | |
|---|---|
| ![Métricas](../reports/figuras/fig13_metricas.png) | ![ROC](../reports/figuras/fig15_roc.png) |

![Confusão](../reports/figuras/fig14_confusao.png)

| | |
|---|---|
| ![Calibração](../reports/figuras/fig16_calibracao.png) | ![Importância](../reports/figuras/fig17_importancia_rf.png) |

**Comparação:**
- **O Random Forest tem o melhor desempenho geral** (acurácia 86,4%, AUC 0,916, precisão 80%): quando prevê >50K, acerta 4 em cada 5 vezes. Ele captura as interações (idade × escolaridade) que os outros dois métodos não modelam.
- **O Bayes manual tem o maior recall (69,8%) e o melhor F1.** Ele encontra 1.631 das 2.336 pessoas com renda >50K, quase 300 a mais que os outros, ao custo de mais falsos positivos (875). Se o objetivo for *não deixar de identificar* pessoas de renda alta (por exemplo, numa triagem), o Bayes é competitivo.
- **A Regressão Logística fica entre os dois**, com AUC praticamente igual à do Bayes (0,893 vs. 0,896).
- **Estabilidade:** na validação cruzada o desvio-padrão é ≤ 0,003 em acurácia, então a ordem RF > RL ≈ Bayes não depende da divisão escolhida.
- **Concordância:** os três métodos dão a mesma resposta em **87,4%** dos casos de teste (RL × RF 94,5%; Bayes × RL 90,6%). As divergências se concentram nos casos de fronteira.
- **Calibração (Fig. 16):** RL e RF ficam próximos da diagonal. O Bayes **superestima** a probabilidade nas faixas altas: quando prevê ~85%, a frequência real é ~64%. Isso confirma, com dados, a consequência teórica da hipótese de independência.
- **Os três métodos concordam sobre os fatores mais importantes:** estado civil (casado), capital, escolaridade e idade lideram a importância no RF e os coeficientes da RL, coerente com o V de Cramér da EDA.

## 7. Conclusões

**Aprendizados**
- O tratamento dos dados mudou os resultados de verdade. Sem unificar os rótulos haveria 4 classes; sem remover espaços, os `?` não seriam detectados. Tratar a ausência de trabalho como categoria preservou um grupo com taxa de >50K de 9,4%, bem diferente da média.
- O Teorema de Bayes, implementado só com contagens, chega a **AUC de 0,896**, muito perto de métodos mais sofisticados. Ele também é o mais **transparente**: cada probabilidade pode ser auditada até a contagem que a gerou (seção 5.4 e dashboard).
- A comparação mostra um *trade-off*: o RF é o mais preciso; o Bayes tem o melhor recall, mas suas probabilidades são superconfiantes, porque a independência condicional não vale para atributos correlacionados.

**Limitações**
- Os dados são de **1994**: o limite de US$ 50 mil e a estrutura do mercado de trabalho mudaram. As conclusões valem para aquela população, não para hoje.
- **Viés histórico:** sexo entra como preditor e os modelos reproduzem a desigualdade salarial da época. Usar esses modelos para decisões sobre pessoas seria inadequado. Raça foi deliberadamente excluída.
- **Associação não é causalidade:** casar não aumenta a renda; o estado civil é um marcador correlacionado com idade, estabilidade e composição do domicílio.
- A **discretização** do Bayes perde informação dentro de cada faixa: uma pessoa de 35 e outra de 44 anos são tratadas igual.
- As **classes desbalanceadas** com limiar de 0,5 favorecem a classe majoritária. Ajustar o limiar ou usar pesos de classe pode aumentar o recall da RL e do RF.
- A **hipótese ingênua** do Bayes é violada. Variantes como um Bayes com dependências entre pares de atributos (TAN) ou a calibração das probabilidades são extensões naturais.

## 8. Ferramentas e uso de inteligência artificial

O dashboard foi construído com **Streamlit**, com gráficos em Plotly. Declaro que utilizei uma ferramenta de inteligência artificial na busca por uma biblioteca diferente do Django para construir a interface; foi por meio dessa pesquisa que encontrei o Streamlit, escolhido por permitir montar um dashboard interativo de análise de dados diretamente em Python, sem a estrutura de views, rotas e templates que o Django exigiria.

Declaro também que utilizei inteligência artificial na redação da maior parte dos textos presentes no front end do sistema, isto é, os títulos, descrições, legendas e explicações exibidos no dashboard.

Utilizei ainda inteligência artificial para implementar a conexão entre o pipeline e o front end: o pipeline (`run_pipeline.py`) salva os resultados da limpeza e dos modelos em arquivos JSON (`reports/relatorio_limpeza.json` e `reports/metricas.json`), que o dashboard (`app.py`) lê para exibir as métricas e as etapas de tratamento sem precisar recalcular tudo a cada acesso.

Por fim, utilizei inteligência artificial em algumas funções matemáticas do sistema, seja para encontrar uma biblioteca que facilitasse o cálculo, seja para construir a própria função:

- **`cramers_v`** (`src/analise.py`): usei IA para construir a função que calcula o **V de Cramér** com NumPy e pandas: a tabela de contingência (`pd.crosstab`), as frequências esperadas por produto matricial, a estatística qui-quadrado e a normalização final.
- **`metricas`** (`src/modelos.py`): usei IA para encontrar no **scikit-learn** (`sklearn.metrics`) as funções prontas de acurácia, precisão, recall, F1, AUC-ROC e matriz de confusão, em vez de implementar cada métrica manualmente.
- **`calibracao`** (`src/analise.py`): usei IA para encontrar as funções `np.linspace` e `pd.cut`, que dividem as probabilidades previstas em faixas iguais e facilitam o cálculo da curva de calibração (Fig. 16).

---
*Para reproduzir:* `pip install -r requirements.txt`, depois `python run_pipeline.py` e `streamlit run app.py`.
