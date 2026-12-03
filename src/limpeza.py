import json

import numpy as np
import pandas as pd

from src import config as C


class LogLimpeza:
    def __init__(self):
        self.etapas = []
        self.parametros = {}

    def registrar(self, etapa, afetados, justificativa, impacto, linhas):
        self.etapas.append({
            "etapa": etapa,
            "afetados": afetados,
            "linhas_apos": int(linhas),
            "justificativa": justificativa,
            "impacto": impacto,
        })


def carregar_bruto() -> pd.DataFrame:
    treino = pd.read_csv(C.DADOS_BRUTOS / "adult.data", header=None, names=C.COLUNAS_ORIGINAIS)
    teste = pd.read_csv(C.DADOS_BRUTOS / "adult.test", header=None, names=C.COLUNAS_ORIGINAIS, skiprows=1)
    treino["arquivo_origem"] = "adult.data"
    teste["arquivo_origem"] = "adult.test"
    return pd.concat([treino, teste], ignore_index=True)


def diagnostico_ausentes(df: pd.DataFrame) -> dict:
    return {c: int((df[c].astype(str).str.strip() == "?").sum()) for c in C.COLUNAS_ORIGINAIS}


def limpar(df: pd.DataFrame, log: LogLimpeza | None = None):
    log = log or LogLimpeza()
    df = df.copy()
    log.registrar(
        "Carregamento e união dos arquivos", f"{len(df)} registros",
        "adult.data (32.561) e adult.test (16.281) têm o mesmo esquema; unimos para aplicar a mesma "
        "limpeza a todos os registros e fazer uma divisão treino/teste estratificada própria.",
        "Base única de 48.842 registros e 15 atributos.", len(df),
    )

    texto = [c for c in C.COLUNAS_ORIGINAIS if df[c].dtype != "int64"]
    com_espaco = int(sum(df[c].str.startswith(" ").sum() for c in texto))
    for c in texto:
        df[c] = df[c].str.strip()
    log.registrar(
        "Remoção de espaços em branco", f"{com_espaco} células",
        "Todas as categorias vêm com um espaço à esquerda (' Private'). Sem remover, "
        "'Private' e ' Private' seriam categorias diferentes.",
        "Categorias passam a ser comparáveis e agrupáveis corretamente.", len(df),
    )

    com_ponto = int(df["income"].str.endswith(".").sum())
    df["income"] = df["income"].str.rstrip(".")
    log.registrar(
        "Unificação dos rótulos da variável alvo", f"{com_ponto} registros",
        "No arquivo de teste a renda aparece como '>50K.' e '<=50K.' (com ponto). Eram 4 classes "
        "no total quando o correto são 2.",
        "Variável alvo binária e consistente: '<=50K' e '>50K'.", len(df),
    )

    ausentes = {c: int((df[c] == "?").sum()) for c in texto if (df[c] == "?").any()}
    df = df.replace("?", np.nan)
    log.registrar(
        "Conversão de '?' para valor ausente (NaN)", ausentes,
        "O dataset usa '?' como marcador de ausência. Convertê-lo em NaN permite que o pandas "
        "identifique e trate os ausentes explicitamente.",
        "Ausentes visíveis: workclass, occupation e native_country.", len(df),
    )

    for c in ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]:
        df[c] = pd.to_numeric(df[c], errors="raise").astype("int64")
    log.registrar(
        "Conversão de tipos", "6 colunas numéricas, 9 categóricas",
        "Garante que atributos quantitativos sejam numéricos (int64) e os qualitativos sejam texto/"
        "categoria. Ao final, as colunas categóricas são convertidas para o tipo 'category'.",
        "Operações estatísticas corretas e menor uso de memória.", len(df),
    )

    n_dup = int(df.drop(columns="arquivo_origem").duplicated().sum())
    df = df[~df.drop(columns="arquivo_origem").duplicated()].copy()
    log.registrar(
        "Remoção de duplicatas exatas", f"{n_dup} registros removidos",
        "Registros idênticos em TODAS as 15 colunas (inclusive fnlwgt, um peso amostral quase único) "
        "são quase certamente repetições de coleta. Mantê-los inflaria as contagens usadas por Bayes "
        "e poderia vazar o mesmo registro para treino e teste. Obs.: sem a coluna fnlwgt haveria "
        "~4.500 'duplicatas', mas pessoas diferentes podem ter o mesmo perfil — essas foram mantidas.",
        "Contagens e frequências sem viés de repetição.", len(df),
    )

    incons = ((df["relationship"] == "Husband") & (df["sex"] == "Female")) | \
             ((df["relationship"] == "Wife") & (df["sex"] == "Male"))
    fora_faixa = ~df["age"].between(17, 90) | ~df["hours_per_week"].between(1, 99) | \
                 ~df["education_num"].between(1, 16) | (df["capital_gain"] < 0) | (df["capital_loss"] < 0)
    n_incons, n_fora = int(incons.sum()), int(fora_faixa.sum())
    df = df[~(incons | fora_faixa)].copy()
    log.registrar(
        "Remoção de registros inconsistentes", f"{n_incons} contraditórios + {n_fora} fora de faixa",
        "Registros com relationship='Husband' e sex='Female' (ou 'Wife' e 'Male') são contraditórios "
        "segundo a codificação do Censo de 1994. Também verificamos faixas válidas (idade 17–90, horas "
        "1–99, education_num 1–16, capital ≥ 0): nenhum registro fora de faixa.",
        "Remove ruído de digitação sem perder informação relevante.", len(df),
    )

    taxa_geral = (df["income"] == ">50K").mean()
    m_trab = df["workclass"].isna() & df["occupation"].isna()
    taxa_aus = (df.loc[m_trab, "income"] == ">50K").mean()
    n_trab = int(m_trab.sum())
    df.loc[m_trab, ["workclass", "occupation"]] = "Desconhecido"
    m_nw = df["occupation"].isna() & (df["workclass"] == "Never-worked")
    n_nw = int(m_nw.sum())
    df.loc[m_nw, "occupation"] = "Sem ocupação"
    log.registrar(
        "Ausentes em workclass/occupation → categoria 'Desconhecido'",
        f"{n_trab} registros (+{n_nw} 'Never-worked' → 'Sem ocupação')",
        f"Os dois campos estão ausentes JUNTOS, e a taxa de renda >50K nesses registros é "
        f"{taxa_aus:.1%} contra {taxa_geral:.1%} no geral: a ausência é informativa (não aleatória, "
        f"MNAR). Imputar pela moda ('Private') distorceria essa categoria; excluir perderia 5,7% da base. "
        f"Para quem nunca trabalhou, a ocupação 'não se aplica', então recebe 'Sem ocupação'.",
        "Nenhum registro descartado; o padrão 'sem informação de trabalho' vira um atributo útil.", len(df),
    )

    m_pais = df["native_country"].isna()
    taxa_pais = (df.loc[m_pais, "income"] == ">50K").mean()
    n_pais = int(m_pais.sum())
    log.registrar(
        "Ausentes em native_country → mantidos como ausentes (ignorados)", f"{n_pais} registros",
        f"Apenas {n_pais / len(df):.1%} da base, e a taxa de renda >50K nesses registros ({taxa_pais:.1%}) é "
        f"praticamente igual à geral ({taxa_geral:.1%}), indicando ausência aleatória. O país não entra nos "
        f"modelos, então não há motivo para inventar um valor: o campo fica vazio e as análises de origem "
        f"simplesmente desconsideram esses registros.",
        "Nenhum registro descartado e nenhum valor inventado.", len(df),
    )

    q1, q3 = df["hours_per_week"].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_iqr_horas = int(((df["hours_per_week"] < q1 - 1.5 * iqr) | (df["hours_per_week"] > q3 + 1.5 * iqr)).sum())
    p01, p99 = df["hours_per_week"].quantile([0.01, 0.99])
    n_wins = int(((df["hours_per_week"] < p01) | (df["hours_per_week"] > p99)).sum())
    df["horas_semana"] = df["hours_per_week"].clip(p01, p99)
    log.parametros["horas_p01"], log.parametros["horas_p99"] = float(p01), float(p99)
    log.registrar(
        "Outliers em hours_per_week → winsorização (P1–P99)",
        f"{n_wins} valores limitados a [{p01:.0f}, {p99:.0f}]",
        f"Pela regra do IQR (Q1={q1:.0f}, Q3={q3:.0f}) seriam 'outliers' {n_iqr_horas} registros "
        f"({n_iqr_horas / len(df):.0%}) — o IQR é estreito porque metade das pessoas trabalha exatamente "
        f"40h, então a regra não serve aqui. Valores extremos (1h ou 99h) são possíveis, mas raros e "
        f"pesam muito em modelos sensíveis à escala (Regressão Logística). Limitamos aos percentis 1 e 99.",
        "Reduz a influência de valores extremos sem descartar pessoas.", len(df),
    )

    n_99999 = int((df["capital_gain"] == 99999).sum())
    taxa_99999 = (df.loc[df["capital_gain"] == 99999, "income"] == ">50K").mean()
    df["log_ganho_capital"] = np.log1p(df["capital_gain"])
    df["log_perda_capital"] = np.log1p(df["capital_loss"])
    log.registrar(
        "Outliers em capital_gain/capital_loss → transformação log(1+x)",
        f"{n_99999} registros com capital_gain = 99.999 (valor-teto)",
        f"~92% das pessoas têm ganho zero e poucos têm valores altíssimos (assimetria extrema). O valor "
        f"99.999 é um teto de codificação do Censo; {taxa_99999:.0%} desses registros têm renda >50K, ou "
        f"seja, é um sinal real e não erro, por isso NÃO foi removido. A transformação log(1+x) comprime "
        f"a cauda e mantém zero como zero.",
        "Distribuição menos assimétrica e menor alavancagem dos extremos.", len(df),
    )

    n_idade = int((df["age"] == 90).sum())
    log.registrar(
        "Outliers em age → mantidos", f"{n_idade} registros com idade = 90 (teto)",
        "Pelo IQR, idades acima de 78 seriam outliers, mas são idades plausíveis (o Censo limita a 90). "
        "Removê-las excluiria idosos da análise. Na abordagem bayesiana a idade é discretizada em faixas "
        "(65+), o que já neutraliza o efeito dos extremos.",
        "Preserva um grupo real da população.", len(df),
    )

    df = df.drop(columns=["fnlwgt", "education"])
    log.registrar(
        "Remoção de colunas: fnlwgt e education", "2 colunas",
        "fnlwgt é um peso amostral do Censo (quantas pessoas o registro representa), não uma "
        "característica do indivíduo. education tem correspondência 1:1 com education_num "
        "(verificado), sendo redundante; mantemos a versão numérica e criamos uma versão agrupada.",
        "Evita redundância e atributos sem significado para a predição.", len(df),
    )

    out = pd.DataFrame(index=df.index)
    out["idade"] = df["age"]
    out["anos_estudo"] = df["education_num"]
    out["horas_semana"] = df["horas_semana"]
    out["ganho_capital"] = df["capital_gain"]
    out["perda_capital"] = df["capital_loss"]
    out["log_ganho_capital"] = df["log_ganho_capital"]
    out["log_perda_capital"] = df["log_perda_capital"]
    out["escolaridade"] = df["education_num"].map(C.nivel_escolaridade)
    out["faixa_etaria"] = pd.cut(df["age"], C.BINS_IDADE, labels=C.ROTULOS_IDADE).astype(str)
    out["faixa_horas"] = pd.cut(df["horas_semana"], C.BINS_HORAS, labels=C.ROTULOS_HORAS).astype(str)
    out["movimentacao_capital"] = movimentacao_capital(df["capital_gain"], df["capital_loss"])
    out["estado_civil"] = df["marital_status"].map(C.MAPA_ESTADO_CIVIL)
    out["ocupacao"] = df["occupation"].map(C.MAPA_OCUPACAO).fillna(df["occupation"])
    out["vinculo"] = df["workclass"].map(C.MAPA_VINCULO).fillna(df["workclass"])
    out["sexo"] = df["sex"].map(C.MAPA_SEXO)
    out["raca"] = df["race"].map(C.MAPA_RACA)
    out["origem"] = np.where(df["native_country"] == "United-States", "EUA", "Outro país")
    out.loc[df["native_country"].isna(), "origem"] = np.nan
    out[C.ALVO] = df["income"]
    out["alvo_binario"] = (df["income"] == C.CLASSE_POSITIVA).astype(int)
    out["arquivo_origem"] = df["arquivo_origem"]

    assert out.drop(columns="origem").isna().sum().sum() == 0, "Ainda há valores ausentes após a limpeza"
    for c in ["escolaridade", "faixa_etaria", "faixa_horas", "movimentacao_capital", "estado_civil",
              "ocupacao", "vinculo", "sexo", "raca", "origem", C.ALVO]:
        out[c] = out[c].astype("category")

    log.registrar(
        "Engenharia de atributos", "9 novos atributos",
        "(a) faixa_etaria e faixa_horas: discretização necessária para o Bayes categórico; "
        "(b) escolaridade: 16 níveis agrupados em 8, juntando níveis raros (pré-escola a 12º ano); "
        "(c) movimentacao_capital: ganho e perda nunca ocorrem juntos (verificado), então viram uma única "
        "variável Nenhuma/Perda/Ganho<5mil/Ganho≥5mil; (d) estado_civil agrupado (7→5) e vínculo (8→6), "
        "unindo categorias raras como Married-AF-spouse (37) e Never-worked (10); (e) origem EUA/Outro "
        "(41 países, a maioria com <1% dos registros); (f) alvo_binario 0/1 para os modelos; "
        "(g) categorias traduzidas para português.",
        "Atributos mais informativos, com categorias de frequência suficiente para estimar P(X|C).", len(out),
    )
    log.registrar(
        "Padronização (z-score) das variáveis numéricas",
        ", ".join(C.NUMERICAS_ML),
        "Feita dentro do pipeline de ML (StandardScaler) e ajustada SOMENTE no conjunto de treino, para "
        "evitar vazamento de informação do teste. A Regressão Logística é sensível à escala (idade ~40 "
        "vs. log-capital ~0–11); a padronização deixa os coeficientes comparáveis e acelera a convergência. "
        "Random Forest e Bayes categórico não dependem de escala.",
        "Coeficientes comparáveis e otimização estável na Regressão Logística.", len(out),
    )
    return out, log


def movimentacao_capital(ganho, perda):
    ganho = np.asarray(ganho)
    perda = np.asarray(perda)
    return np.select(
        [ganho >= 5000, ganho > 0, perda > 0],
        ["Ganho ≥ 5 mil", "Ganho < 5 mil", "Perda"],
        default="Nenhuma",
    )


def executar():
    C.DADOS_PROCESSADOS.mkdir(parents=True, exist_ok=True)
    C.RELATORIOS.mkdir(parents=True, exist_ok=True)
    bruto = carregar_bruto()
    ausentes_antes = diagnostico_ausentes(bruto)
    limpo, log = limpar(bruto)
    limpo.to_csv(C.DADOS_PROCESSADOS / "adult_limpo.csv", index=False)
    resumo = {
        "linhas_brutas": int(len(bruto)),
        "colunas_brutas": len(C.COLUNAS_ORIGINAIS),
        "linhas_limpas": int(len(limpo)),
        "colunas_limpas": int(limpo.shape[1]),
        "ausentes_antes": ausentes_antes,
        "parametros": log.parametros,
        "etapas": log.etapas,
    }
    with open(C.RELATORIOS / "relatorio_limpeza.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2, default=str)
    return limpo, resumo


def carregar_limpo() -> pd.DataFrame:
    df = pd.read_csv(C.DADOS_PROCESSADOS / "adult_limpo.csv")
    for c in ["escolaridade", "faixa_etaria", "faixa_horas", "movimentacao_capital", "estado_civil",
              "ocupacao", "vinculo", "sexo", "raca", "origem", C.ALVO]:
        df[c] = df[c].astype("category")
    return df


if __name__ == "__main__":
    limpo, resumo = executar()
    for e in resumo["etapas"]:
        print(f"- {e['etapa']}: {e['afetados']} (linhas: {e['linhas_apos']})")
