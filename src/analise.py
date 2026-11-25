import numpy as np
import pandas as pd

from src import config as C


def taxa_por(df, coluna, ordem=None):
    t = (df.groupby(coluna, observed=True)["alvo_binario"]
         .agg(registros="size", taxa="mean").reset_index())
    if ordem is not None:
        t[coluna] = pd.Categorical(t[coluna], categories=[o for o in ordem if o in set(t[coluna])], ordered=True)
        t = t.sort_values(coluna)
    else:
        t = t.sort_values("taxa", ascending=False)
    return t


def cramers_v(x, y):
    tab = pd.crosstab(x, y).to_numpy(dtype=float)
    n = tab.sum()
    esperado = tab.sum(axis=1, keepdims=True) @ tab.sum(axis=0, keepdims=True) / n
    chi2 = ((tab - esperado) ** 2 / esperado).sum()
    k = min(tab.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0


def associacao_com_alvo(df):
    cats = ["estado_civil", "escolaridade", "ocupacao", "faixa_etaria", "faixa_horas",
            "movimentacao_capital", "sexo", "vinculo", "raca", "origem"]
    v = [(C.NOMES_AMIGAVEIS.get(c, c.capitalize()), cramers_v(df[c], df[C.ALVO])) for c in cats]
    return pd.DataFrame(v, columns=["atributo", "v_cramer"]).sort_values("v_cramer", ascending=False)


def correlacao_numericas(df):
    cols = ["idade", "anos_estudo", "horas_semana", "log_ganho_capital", "log_perda_capital", "alvo_binario"]
    nomes = {"idade": "Idade", "anos_estudo": "Anos de estudo", "horas_semana": "Horas/semana",
             "log_ganho_capital": "log ganho capital", "log_perda_capital": "log perda capital",
             "alvo_binario": "Renda >50K (0/1)"}
    return df[cols].corr(method="pearson").rename(index=nomes, columns=nomes)


def taxa_cruzada(df, linhas, colunas, ordem_linhas=None, ordem_colunas=None):
    t = df.pivot_table(index=linhas, columns=colunas, values="alvo_binario", aggfunc="mean", observed=True)
    if ordem_linhas:
        t = t.reindex([o for o in ordem_linhas if o in t.index])
    if ordem_colunas:
        t = t.reindex(columns=[o for o in ordem_colunas if o in t.columns])
    return t


def calibracao(y, p, n_bins=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["faixa"] = pd.cut(d["p"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return d.groupby("faixa", observed=True).agg(previsto=("p", "mean"), observado=("y", "mean"),
                                                  n=("y", "size")).reset_index(drop=True)
