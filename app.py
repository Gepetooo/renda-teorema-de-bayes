import json
import math
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import analise as A
from src import config as C
from src.limpeza import carregar_limpo
from src.modelos import METODOS, carregar_modelos, registro_novo

st.set_page_config(page_title="Renda & Teorema de Bayes", page_icon="📊", layout="wide")

AZUL, LARANJA, VERDE = C.COR_CLASSE["<=50K"], C.COR_CLASSE[">50K"], "#1baf7a"
FONTE = dict(family="Inter, Segoe UI, sans-serif", size=13, color=C.TEXTO_PRIMARIO)


def garantir_artefatos():
    necessarios = [C.DADOS_PROCESSADOS / "adult_limpo.csv", C.DADOS_PROCESSADOS / "predicoes_teste.csv",
                   C.MODELOS / "modelos.pkl", C.RELATORIOS / "metricas.json", C.RELATORIOS / "relatorio_limpeza.json"]
    if all(p.exists() for p in necessarios):
        return
    from src import limpeza, modelos as mod
    with st.spinner("Primeira execução: limpando os dados e treinando os modelos (~1 min)..."):
        base, _ = limpeza.executar()
        mod.executar(base)


garantir_artefatos()


@st.cache_data
def dados():
    return carregar_limpo()


@st.cache_resource
def modelos():
    return carregar_modelos()


@st.cache_data
def json_relatorio(nome):
    with open(C.RELATORIOS / nome, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def predicoes_teste():
    return pd.read_csv(C.DADOS_PROCESSADOS / "predicoes_teste.csv")


df = dados()
M = modelos()
METR = json_relatorio("metricas.json")
LIMP = json_relatorio("relatorio_limpeza.json")


def estilo(fig, altura=380, legenda=True):
    fig.update_layout(
        template="plotly_white", height=altura, font=FONTE, margin=dict(l=10, r=10, t=30, b=10),
        showlegend=legenda, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_size=13), bargap=0.25,
    )
    fig.update_xaxes(gridcolor=C.GRADE, linecolor=C.GRADE, zeroline=False)
    fig.update_yaxes(gridcolor=C.GRADE, linecolor=C.GRADE, zeroline=False)
    return fig


def grafico(fig, titulo, objetivo, altura=380, legenda=True):
    st.markdown(f"##### {titulo}")
    st.caption(f"🎯 **Objetivo analítico:** {objetivo}")
    st.plotly_chart(estilo(fig, altura, legenda), width="stretch", config={"displayModeBar": False})


def pct(x, casas=1):
    return f"{x * 100:.{casas}f}%".replace(".", ",")


def barras_taxa(t, col, horizontal=False, ref=None):
    rot = t[col].astype(str).str.replace(r"^\d\. ", "", regex=True)
    hover = "<b>%{customdata[0]}</b><br>Renda >50K: %{customdata[1]}<br>Registros: %{customdata[2]:,}<extra></extra>"
    custom = np.stack([rot, [pct(v) for v in t["taxa"]], t["registros"]], axis=1)
    if horizontal:
        fig = go.Figure(go.Bar(y=rot, x=t["taxa"], orientation="h", marker_color=LARANJA,
                               text=[pct(v, 0) for v in t["taxa"]], textposition="outside",
                               customdata=custom, hovertemplate=hover))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickformat=".0%", title="Proporção com renda >50K", range=[0, t["taxa"].max() * 1.18])
        if ref is not None:
            fig.add_vline(x=ref, line_dash="dash", line_color=C.TEXTO_SECUNDARIO,
                          annotation_text=f"média {pct(ref, 0)}", annotation_position="top")
    else:
        fig = go.Figure(go.Bar(x=rot, y=t["taxa"], marker_color=LARANJA,
                               text=[pct(v, 0) for v in t["taxa"]], textposition="outside",
                               customdata=custom, hovertemplate=hover))
        titulo_y = "Proporção com renda >50K"
        if ref is not None:
            fig.add_hline(y=ref, line_dash="dash", line_color=C.TEXTO_SECUNDARIO)
            titulo_y += f"<br><sup>tracejado = média ({pct(ref, 0)})</sup>"
        fig.update_yaxes(tickformat=".0%", title=titulo_y, range=[0, t["taxa"].max() * 1.18])
    fig.update_traces(marker_line_width=0, textfont_color=C.TEXTO_PRIMARIO, cliponaxis=False)
    return fig


st.title("📊 Renda anual e Teorema de Bayes")
st.markdown(
    "Dataset **Adult (Census Income)** — Censo dos EUA de 1994, "
    f"[UCI Machine Learning Repository]({C.URL_DATASET}). "
    "**Pergunta:** dadas as características de uma pessoa, qual a probabilidade de a renda anual "
    "dela ser **maior que US$ 50 mil**?"
)

with st.sidebar:
    st.header("Sobre o projeto")
    st.markdown(
        f"- **Registros (após limpeza):** {len(df):,}\n"
        f"- **Variável alvo:** `renda` (≤50K / >50K)\n"
        f"- **Priori P(>50K):** {pct(METR['priori']['>50K'])}\n"
        f"- **Treino / teste:** {METR['n_treino']:,} / {METR['n_teste']:,}".replace(",", ".")
    )
    st.divider()
    st.header("Filtros da Seção 1")
    f_sexo = st.multiselect("Sexo", sorted(df["sexo"].cat.categories), default=sorted(df["sexo"].cat.categories))
    f_idade = st.slider("Idade", 17, 90, (17, 90))
    f_vinc = st.multiselect("Vínculo de trabalho", sorted(df["vinculo"].cat.categories),
                            default=sorted(df["vinculo"].cat.categories))
    st.caption("Os filtros afetam apenas os gráficos da Seção 1 (Análise dos Dados).")

NOMES_ABAS = ["1 · Análise dos Dados", "2 · Classificação Probabilística",
              "3 · Desempenho dos Modelos", "Tratamento dos Dados"]
_aba = st.query_params.get("aba", "1")
abas = st.tabs(NOMES_ABAS, default=NOMES_ABAS[int(_aba) - 1] if _aba in {"1", "2", "3", "4"} else None)

with abas[0]:
    d = df[df["sexo"].isin(f_sexo) & df["idade"].between(*f_idade) & df["vinculo"].isin(f_vinc)]
    if len(d) < 50:
        st.warning("Poucos registros com esses filtros — exibindo a base completa. Amplie a seleção.")
        d = df
    taxa = d["alvo_binario"].mean()

    k = st.columns(4)
    k[0].metric("Registros filtrados", f"{len(d):,}".replace(",", "."))
    k[1].metric("Renda >50K", pct(taxa))
    k[2].metric("Idade mediana", f"{d['idade'].median():.0f} anos")
    k[3].metric("Jornada mediana", f"{d['horas_semana'].median():.0f} h/semana")

    with st.expander("💡 Principais insights (base completa)", expanded=True):
        st.markdown(f"""
- **Desbalanceamento:** apenas {pct(df['alvo_binario'].mean())} das pessoas ganham >50K — essa é a probabilidade a priori. Um classificador que dissesse sempre "≤50K" já acertaria ~76%; por isso olhamos também precisão, recall e F1.
- **Estado civil é o atributo mais associado à renda** (V de Cramér ≈ 0,45): {pct(df.loc[df.estado_civil=='Casado(a)','alvo_binario'].mean(),0)} dos casados ganham >50K contra {pct(df.loc[df.estado_civil=='Solteiro(a)','alvo_binario'].mean(),0)} dos solteiros. Parte disso é efeito da idade: solteiros são, em média, bem mais jovens.
- **Escolaridade tem efeito crescente e quase monotônico:** de {pct(df.loc[df.anos_estudo<=8,'alvo_binario'].mean(),0)} (médio incompleto) a mais de 70% (doutorado / escola profissional).
- **Idade tem efeito em "U invertido":** a renda alta é rara antes dos 25 anos, atinge o pico entre 45–54 e cai após os 65.
- **Ganho de capital ≥ 5 mil é quase sinônimo de renda alta** ({pct(df.loc[df.movimentacao_capital=='Ganho ≥ 5 mil','alvo_binario'].mean(),0)}), mas atinge só ~5% das pessoas.
- **Diferença entre sexos:** {pct(df.loc[df.sexo=='Masculino','alvo_binario'].mean(),0)} dos homens vs. {pct(df.loc[df.sexo=='Feminino','alvo_binario'].mean(),0)} das mulheres. Mesmo entre casados, a diferença persiste — reflexo de desigualdade histórica nos dados de 1994, não uma relação causal.
""")

    st.subheader("Distribuições")
    c1, c2 = st.columns(2)
    with c1:
        cont = d[C.ALVO].value_counts().reindex(C.CLASSES)
        fig = go.Figure(go.Bar(x=cont.index, y=cont.values, marker_color=[AZUL, LARANJA],
                               text=[f"{v:,} ({v / cont.sum():.1%})".replace(",", ".") for v in cont.values],
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{x}: %{y:,} registros<extra></extra>"))
        fig.update_yaxes(title="Registros", range=[0, cont.max() * 1.18])
        grafico(fig, "Distribuição da variável alvo (renda anual)",
                "medir o desbalanceamento entre as classes, que define as probabilidades a priori P(C).", legenda=False)
    with c2:
        fig = go.Figure()
        for cl in C.CLASSES:
            fig.add_trace(go.Histogram(x=d.loc[d[C.ALVO] == cl, "idade"], name=cl, marker_color=C.COR_CLASSE[cl],
                                       opacity=0.6, xbins=dict(start=17, end=91, size=3), histnorm="probability",
                                       hovertemplate=f"{cl}<br>Idade %{{x}}<br>%{{y:.1%}} da classe<extra></extra>"))
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title="Idade (anos)")
        fig.update_yaxes(title="Proporção dentro da classe", tickformat=".0%")
        grafico(fig, "Distribuição da idade por classe de renda",
                "comparar o formato da distribuição de idade (quantitativa) entre quem ganha ≤50K e >50K.")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for cl in C.CLASSES:
            fig.add_trace(go.Box(x=d.loc[d[C.ALVO] == cl, "horas_semana"], name=cl, marker_color=C.COR_CLASSE[cl],
                                 boxpoints=False, orientation="h"))
        fig.update_xaxes(title="Horas trabalhadas por semana")
        grafico(fig, "Horas trabalhadas por semana por classe de renda",
                "verificar se a jornada (quantitativa) difere entre as classes — mediana, quartis e dispersão.",
                legenda=False)
    with c2:
        var_q = st.selectbox("Variável qualitativa", ["vinculo", "raca", "origem", "faixa_horas", "faixa_etaria"],
                             format_func=lambda c: C.NOMES_AMIGAVEIS.get(c, c.capitalize()))
        ordem = {"faixa_horas": C.ROTULOS_HORAS, "faixa_etaria": C.ROTULOS_IDADE}.get(var_q)
        tab = pd.crosstab(d[var_q], d[C.ALVO])
        tab = tab.reindex([o for o in (ordem or tab.sum(axis=1).sort_values(ascending=False).index) if o in tab.index])
        fig = go.Figure()
        for cl in C.CLASSES:
            if cl in tab.columns:
                fig.add_trace(go.Bar(x=tab.index.astype(str), y=tab[cl], name=cl, marker_color=C.COR_CLASSE[cl],
                                     hovertemplate=f"%{{x}}<br>{cl}: %{{y:,}}<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_traces(marker_line_color="white", marker_line_width=2)
        fig.update_yaxes(title="Registros")
        grafico(fig, f"Frequência de {C.NOMES_AMIGAVEIS.get(var_q, var_q).lower()} por classe de renda",
                "explorar a distribuição de uma variável qualitativa e a composição de renda em cada categoria.",
                altura=340)

    st.subheader("Relações com a renda")
    c1, c2 = st.columns(2)
    with c1:
        t = A.taxa_por(d, "escolaridade", C.ORDEM_ESCOLARIDADE)
        grafico(barras_taxa(t, "escolaridade", ref=taxa), "Proporção de renda >50K por nível de escolaridade",
                "avaliar se a escolaridade (variável ordinal) aumenta a chance de renda alta.", legenda=False)
    with c2:
        t = A.taxa_por(d, "estado_civil")
        grafico(barras_taxa(t, "estado_civil", horizontal=True, ref=taxa), "Proporção de renda >50K por estado civil",
                "identificar a variável qualitativa com maior separação entre as classes.", legenda=False)

    c1, c2 = st.columns(2)
    with c1:
        t = A.taxa_por(d, "ocupacao")
        grafico(barras_taxa(t, "ocupacao", horizontal=True, ref=taxa), "Proporção de renda >50K por ocupação",
                "ranquear as ocupações pela chance de renda alta.", altura=520, legenda=False)
    with c2:
        t = A.taxa_por(d, "movimentacao_capital", C.ORDEM_CAPITAL)
        grafico(barras_taxa(t, "movimentacao_capital", ref=taxa), "Proporção de renda >50K por movimentação de capital",
                "avaliar o atributo criado na engenharia de atributos (ganho/perda de capital).", altura=250,
                legenda=False)
        tc = A.taxa_cruzada(d, "estado_civil", "sexo")
        tc = tc.loc[tc.mean(axis=1).sort_values(ascending=False).index]
        fig = go.Figure()
        for sx, cor in [("Feminino", VERDE), ("Masculino", AZUL)]:
            if sx in tc.columns:
                fig.add_trace(go.Bar(x=tc.index, y=tc[sx], name=sx, marker_color=cor,
                                     hovertemplate=f"%{{x}} · {sx}<br>>50K: %{{y:.1%}}<extra></extra>"))
        fig.update_layout(barmode="group", bargroupgap=0.08)
        fig.update_yaxes(tickformat=".0%", title="Proporção >50K")
        grafico(fig, "Proporção de renda >50K por sexo em cada estado civil",
                "verificar se a diferença entre sexos persiste quando controlamos pelo estado civil.", altura=250)

    st.subheader("Correlações e associações")
    c1, c2 = st.columns(2)
    with c1:
        cor = A.correlacao_numericas(d)
        fig = go.Figure(go.Heatmap(z=cor.values, x=cor.columns, y=cor.index, zmin=-1, zmax=1,
                                   colorscale=[[0, C.COR_DIVERGENTE[0]], [0.5, C.COR_DIVERGENTE[1]],
                                               [1, C.COR_DIVERGENTE[2]]],
                                   text=np.round(cor.values, 2), texttemplate="%{text}",
                                   hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
                                   colorbar=dict(title="r")))
        fig.update_yaxes(autorange="reversed")
        grafico(fig, "Correlação de Pearson entre variáveis quantitativas e a renda",
                "medir relações lineares entre as variáveis numéricas e com o alvo (0/1).", altura=430, legenda=False)
    with c2:
        v = A.associacao_com_alvo(d)
        fig = go.Figure(go.Bar(y=v["atributo"], x=v["v_cramer"], orientation="h", marker_color=AZUL,
                               text=[f"{x:.2f}" for x in v["v_cramer"]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>V de Cramér = %{x:.3f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="V de Cramér (0 = nenhuma, 1 = total)", range=[0, v["v_cramer"].max() * 1.2])
        grafico(fig, "Associação de cada variável qualitativa com a renda (V de Cramér)",
                "comparar a força de associação das variáveis categóricas com o alvo e justificar os preditores.",
                altura=430, legenda=False)

    tc = A.taxa_cruzada(d, "escolaridade", "faixa_etaria", C.ORDEM_ESCOLARIDADE, C.ROTULOS_IDADE)
    n = d.pivot_table(index="escolaridade", columns="faixa_etaria", values="alvo_binario", aggfunc="size",
                      observed=True).reindex(index=tc.index, columns=tc.columns)
    fig = go.Figure(go.Heatmap(
        z=tc.values, x=tc.columns, y=[i[3:] for i in tc.index], zmin=0, zmax=0.85,
        colorscale=[[i / (len(C.COR_SEQUENCIAL) - 1), c] for i, c in enumerate(C.COR_SEQUENCIAL)],
        text=[[("—" if np.isnan(z) else f"{z:.0%}") for z in row] for row in tc.values], texttemplate="%{text}",
        customdata=n.fillna(0).values, colorbar=dict(title=">50K", tickformat=".0%"),
        hovertemplate="%{y} · %{x} anos<br>>50K: %{z:.1%}<br>Registros: %{customdata:,}<extra></extra>", xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Faixa etária")
    grafico(fig, "Proporção de renda >50K por escolaridade e faixa etária",
            "observar a interação entre duas variáveis: o efeito da escolaridade cresce com a idade até ~54 anos.",
            altura=420, legenda=False)

with abas[1]:
    st.markdown("Informe as características de uma pessoa. O **Teorema de Bayes** (implementado à mão, sem "
                "bibliotecas) calcula P(classe | características); **Regressão Logística** e **Random Forest** "
                "dão uma segunda e terceira opinião.")
    cats = {c: sorted(df[c].cat.categories) for c in ["estado_civil", "ocupacao", "vinculo", "sexo"]}
    with st.form("entrada"):
        c1, c2, c3 = st.columns(3)
        with c1:
            idade = st.number_input("Idade", 17, 90, 40)
            anos = st.selectbox("Escolaridade", list(C.EDUCACAO_NUM_LABEL), index=12,
                                format_func=lambda n: f"{C.EDUCACAO_NUM_LABEL[n]} ({n} anos)")
            horas = st.slider("Horas trabalhadas por semana", 1, 99, 45)
        with c2:
            estado = st.selectbox("Estado civil", cats["estado_civil"], index=cats["estado_civil"].index("Casado(a)"))
            ocup = st.selectbox("Ocupação", cats["ocupacao"], index=cats["ocupacao"].index("Profissional especializado"))
            vinc = st.selectbox("Vínculo de trabalho", cats["vinculo"], index=cats["vinculo"].index("Setor privado"))
        with c3:
            sexo = st.radio("Sexo", cats["sexo"], horizontal=True, index=1)
            ganho = st.number_input("Ganho de capital no ano (US$)", 0, 99999, 0, step=500)
            perda = st.number_input("Perda de capital no ano (US$)", 0, 4356, 0, step=100)
        st.form_submit_button("Calcular probabilidades", type="primary")

    x = registro_novo(idade, anos, horas, ganho, perda, estado, ocup, vinc, sexo)
    bayes = M["bayes"]
    x_bayes = x[C.PREDITORES_BAYES].iloc[0].to_dict()
    exp = bayes.explicar(x_bayes)
    X_ml = x[C.NUMERICAS_ML + C.CATEGORICAS_ML]
    p_pos = {
        "Bayes (manual)": exp["posteriori"][">50K"],
        "Regressão Logística": float(M["rl"].predict_proba(X_ml)[0, 1]),
        "Random Forest": float(M["rf"].predict_proba(X_ml)[0, 1]),
    }

    st.subheader("Resultado dos três métodos")
    cols = st.columns(3)
    for col, m in zip(cols, METODOS):
        p = p_pos[m]
        classe = ">50K" if p >= 0.5 else "≤50K"
        col.metric(m, f"Renda {classe}")
        col.caption(f"P(>50K) = **{pct(p)}** · P(≤50K) = {pct(1 - p)}")

    preds = {">50K" if p >= 0.5 else "≤50K" for p in p_pos.values()}
    if len(preds) == 1:
        st.success(f"Os três métodos concordam: **renda {preds.pop()}**.")
    else:
        st.warning("Os métodos **discordam** — caso de fronteira. Veja as probabilidades abaixo.")

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for cl, chave in [("≤50K", "<=50K"), (">50K", ">50K")]:
            vals = [1 - p_pos[m] if chave == "<=50K" else p_pos[m] for m in METODOS]
            fig.add_trace(go.Bar(y=METODOS, x=vals, name=f"P({cl})", orientation="h",
                                 marker_color=C.COR_CLASSE[chave], text=[pct(v) if v >= 0.08 else "" for v in vals],
                                 textposition="inside", insidetextanchor="middle", textfont_color="white",
                                 hovertemplate=f"%{{y}}<br>P({cl}) = %{{x:.1%}}<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_traces(marker_line_color="white", marker_line_width=2)
        fig.add_vline(x=0.5, line_dash="dash", line_color=C.TEXTO_SECUNDARIO,
                      annotation_text="limiar 50%", annotation_position="top")
        fig.update_xaxes(tickformat=".0%", range=[0, 1], title="Probabilidade")
        fig.update_yaxes(autorange="reversed")
        grafico(fig, "Comparação das probabilidades entre os três métodos",
                "comparar visualmente quanto cada método acredita em cada classe para o registro informado.",
                altura=300)
    with c2:
        razoes = []
        for passo in exp["passos"]:
            lr = math.log(passo["P(x|>50K)"] / passo["P(x|<=50K)"])
            razoes.append((C.NOMES_AMIGAVEIS[passo["atributo"]] + f" = {re.sub(r'^[0-9][.] ', '', passo['valor'])}", lr))
        razoes.sort(key=lambda r: r[1])
        fig = go.Figure(go.Bar(y=[r[0] for r in razoes], x=[r[1] for r in razoes], orientation="h",
                               marker_color=[LARANJA if r[1] > 0 else AZUL for r in razoes],
                               hovertemplate="%{y}<br>log[P(x|>50K)/P(x|≤50K)] = %{x:.2f}<extra></extra>"))
        fig.add_vline(x=0, line_color=C.TEXTO_SECUNDARIO, line_width=1)
        fig.update_xaxes(title="log[P(x|>50K) / P(x|≤50K)]  (+ favorece >50K)")
        grafico(fig, "Quanto cada atributo pesa no Bayes",
                "mostrar, para cada característica informada, para qual classe ela 'puxa' a probabilidade.",
                altura=300, legenda=False)

    st.subheader("Teorema de Bayes passo a passo")
    st.latex(r"P(C \mid X) = \frac{P(X \mid C)\,P(C)}{P(X)} \qquad "
             r"P(X \mid C) \approx \prod_{i=1}^{8} P(x_i \mid C) \qquad "
             r"P(X) = \sum_{c} P(X \mid c)\,P(c)")
    st.markdown(
        f"**1. Probabilidades a priori** (frequência de cada classe no treino, n = {bayes.n_total:,}):  \n".replace(",", ".")
        + "  \n".join(f"P({c}) = {exp['contagem_classe'][c]:,} / {bayes.n_total:,} = **{exp['priori'][c]:.4f}**".replace(",", ".")
                      for c in bayes.classes))
    st.markdown("**2. Verossimilhanças** de cada atributo, com suavização de Laplace "
                "P(xᵢ|C) = (contagem(xᵢ, C) + 1) / (contagem(C) + Kᵢ):")
    passos = pd.DataFrame(exp["passos"])
    passos["atributo"] = passos["atributo"].map(C.NOMES_AMIGAVEIS)
    passos["razão P(x|>50K)/P(x|≤50K)"] = passos["P(x|>50K)"] / passos["P(x|<=50K)"]
    st.dataframe(passos.style.format({"P(x|<=50K)": "{:.4f}", "P(x|>50K)": "{:.4f}",
                                      "razão P(x|>50K)/P(x|≤50K)": "{:.2f}"}),
                 hide_index=True, width="stretch")
    st.caption("Idade, horas e capital entram no Bayes já discretizados (faixas), pois a verossimilhança "
               "é estimada por contagem de categorias.")

    tabela = pd.DataFrame({
        "Classe": bayes.classes,
        "P(C) priori": [exp["priori"][c] for c in bayes.classes],
        "P(X|C) = Π P(xᵢ|C)": [exp["verossimilhanca"][c] for c in bayes.classes],
        "P(X|C)·P(C)": [exp["conjunta"][c] for c in bayes.classes],
        "P(C|X) posteriori": [exp["posteriori"][c] for c in bayes.classes],
    })
    st.markdown("**3. Produto, evidência e posteriori:**")
    st.dataframe(tabela.style.format({"P(C) priori": "{:.4f}", "P(X|C) = Π P(xᵢ|C)": "{:.3e}",
                                      "P(X|C)·P(C)": "{:.3e}", "P(C|X) posteriori": "{:.2%}"}),
                 hide_index=True, width="stretch")
    st.markdown(
        f"Evidência P(X) = Σ P(X|c)·P(c) = {exp['conjunta']['<=50K']:.3e} + {exp['conjunta']['>50K']:.3e} "
        f"= **{exp['evidencia']:.3e}**.  \n"
        f"Logo, P(>50K | X) = {exp['conjunta']['>50K']:.3e} / {exp['evidencia']:.3e} = "
        f"**{pct(exp['posteriori']['>50K'], 2)}**. "
        f"(Conferência pelo cálculo em logaritmos, que evita underflow: {pct(exp['posteriori_log']['>50K'], 2)}.)"
    )
    st.info(
        "**Interpretação:** a priori, sem saber nada sobre a pessoa, a chance de renda >50K é "
        f"{pct(exp['priori']['>50K'])}. Cada característica multiplica essa crença pela razão de verossimilhança "
        "(valores > 1 favorecem >50K). A posteriori é a crença **atualizada** depois de observar as características. "
        "Atenção: o Bayes ingênuo supõe atributos independentes dada a classe; como idade, estado civil e "
        "escolaridade são correlacionados, ele tende a 'contar a mesma evidência duas vezes' e produzir "
        "probabilidades extremas (veja a calibração na Seção 3)."
    )

with abas[2]:
    st.markdown(f"Os três métodos foram treinados com os **mesmos {METR['n_treino']:,} registros** e avaliados nos "
                f"**mesmos {METR['n_teste']:,} registros de teste** (divisão 80/20 estratificada, semente 42). "
                "Classe positiva: **>50K**.".replace(",", "."))
    nomes_met = {"acuracia": "Acurácia", "precisao": "Precisão", "recall": "Recall", "f1": "F1-score",
                 "roc_auc": "ROC AUC"}
    tm = pd.DataFrame({m: {nomes_met[k]: v for k, v in METR["teste"][m].items() if k in nomes_met} for m in METODOS}).T
    st.dataframe(tm.style.format("{:.3f}").highlight_max(axis=0, props="font-weight:bold; background-color:#e6f0fb"),
                 width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for m in METODOS:
            fig.add_trace(go.Bar(x=list(nomes_met.values()), y=[METR["teste"][m][k] for k in nomes_met], name=m,
                                 marker_color=C.COR_METODO[m],
                                 hovertemplate=f"{m}<br>%{{x}}: %{{y:.3f}}<extra></extra>"))
        fig.update_layout(barmode="group", bargroupgap=0.08)
        fig.update_yaxes(range=[0, 1], title="Valor")
        grafico(fig, "Métricas de classificação no conjunto de teste",
                "comparar os três métodos em acurácia, precisão, recall, F1 e AUC.")
    with c2:
        fig = go.Figure()
        for m in METODOS:
            r = METR["roc"][m]
            fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], name=f"{m} (AUC {METR['teste'][m]['roc_auc']:.3f})",
                                     line=dict(color=C.COR_METODO[m], width=2),
                                     hovertemplate=f"{m}<br>FPR %{{x:.2f}} · TPR %{{y:.2f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Aleatório", line=dict(color=C.TEXTO_SECUNDARIO, dash="dash",
                                                                                 width=1), hoverinfo="skip"))
        fig.update_xaxes(title="Taxa de falsos positivos", range=[0, 1])
        fig.update_yaxes(title="Taxa de verdadeiros positivos", range=[0, 1.02])
        grafico(fig, "Curvas ROC", "comparar a qualidade da ordenação das probabilidades em todos os limiares.")

    st.markdown("##### Matrizes de confusão (conjunto de teste)")
    st.caption("🎯 **Objetivo analítico:** ver o tipo de erro de cada método — falsos positivos (previu >50K, era ≤50K) "
               "e falsos negativos (previu ≤50K, era >50K).")
    cols = st.columns(3)
    for col, m in zip(cols, METODOS):
        mc = np.array(METR["teste"][m]["matriz_confusao"])
        rot = [["VN", "FP"], ["FN", "VP"]]
        fig = go.Figure(go.Heatmap(
            z=mc, x=["Previsto ≤50K", "Previsto >50K"], y=["Real ≤50K", "Real >50K"], showscale=False,
            colorscale=[[0, C.COR_SEQUENCIAL[0]], [1, C.COR_SEQUENCIAL[-1]]], xgap=2, ygap=2,
            text=[[f"{rot[i][j]}<br>{mc[i, j]:,}".replace(",", ".") for j in range(2)] for i in range(2)],
            texttemplate="%{text}", textfont=dict(size=15),
            hovertemplate="%{y} · %{x}<br>%{z:,} registros<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        with col:
            st.markdown(f"**{m}**")
            st.plotly_chart(estilo(fig, 280, False), width="stretch", config={"displayModeBar": False})

    c1, c2 = st.columns(2)
    with c1:
        pred = predicoes_teste()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Calibração perfeita",
                                 line=dict(color=C.TEXTO_SECUNDARIO, dash="dash", width=1), hoverinfo="skip"))
        for m in METODOS:
            cal = A.calibracao(pred["alvo_binario"], pred[f"p_{m}"])
            fig.add_trace(go.Scatter(x=cal["previsto"], y=cal["observado"], name=m, mode="lines+markers",
                                     marker=dict(size=8, line=dict(color="white", width=2)),
                                     line=dict(color=C.COR_METODO[m], width=2), customdata=cal["n"],
                                     hovertemplate=f"{m}<br>Previsto %{{x:.0%}} · Real %{{y:.0%}}<br>"
                                                   f"n = %{{customdata:,}}<extra></extra>"))
        fig.update_xaxes(title="Probabilidade prevista de >50K", tickformat=".0%", range=[0, 1])
        fig.update_yaxes(title="Proporção real de >50K", tickformat=".0%", range=[0, 1.02])
        grafico(fig, "Calibração: a probabilidade prevista corresponde à frequência real?",
                "avaliar a confiabilidade das probabilidades (não só das classes) de cada método.", altura=420)
    with c2:
        cv = pd.DataFrame({m: {nomes_met[k]: f"{v['media']:.3f} ± {v['desvio']:.3f}"
                               for k, v in METR["cv"][m].items()} for m in METODOS}).T
        st.markdown("##### Validação cruzada estratificada (5 folds)")
        st.caption("🎯 **Objetivo analítico:** confirmar que as diferenças não são fruto de uma divisão treino/teste "
                   "específica. Valores: média ± desvio-padrão nos 5 folds.")
        st.dataframe(cv, width="stretch")
        st.markdown("##### Concordância entre as predições (teste)")
        st.dataframe(pd.DataFrame({"Par": list(METR["concordancia"]),
                                   "Concordância": [pct(v) for v in METR["concordancia"].values()]}),
                     hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        imp = pd.Series(METR["importancia_rf"])
        imp.index = [i.split("__", 1)[1] for i in imp.index]
        imp = imp.sort_values(ascending=False).head(12)
        fig = go.Figure(go.Bar(y=imp.index, x=imp.values, orientation="h", marker_color=VERDE,
                               hovertemplate="%{y}<br>Importância: %{x:.3f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Redução média de impureza (Gini)")
        grafico(fig, "Random Forest: 12 atributos mais importantes",
                "entender em quais atributos a floresta se apoia para decidir.", altura=420, legenda=False)
    with c2:
        coef = pd.Series(METR["coef_rl"])
        coef.index = [i.split("__", 1)[1] for i in coef.index]
        coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(12).sort_values()
        fig = go.Figure(go.Bar(y=coef.index, x=coef.values, orientation="h",
                               marker_color=[LARANJA if v > 0 else AZUL for v in coef.values],
                               hovertemplate="%{y}<br>Coeficiente: %{x:.3f}<extra></extra>"))
        fig.add_vline(x=0, line_color=C.TEXTO_SECUNDARIO, line_width=1)
        fig.update_xaxes(title="Coeficiente (log-odds; numéricas padronizadas)")
        grafico(fig, "Regressão Logística: 12 maiores coeficientes",
                "ver a direção (+ favorece >50K) e a força de cada atributo no modelo linear.", altura=420,
                legenda=False)

    st.info(
        "**Leitura:** o Random Forest tem a maior acurácia, precisão e AUC; o Bayes manual tem o **maior recall** "
        "(encontra ~70% das pessoas com renda >50K, contra ~57% dos outros) e F1 equivalente ao RF, ao custo de mais "
        "falsos positivos. A curva de calibração mostra que o Bayes é **excessivamente confiante** nas faixas altas — "
        "consequência direta da hipótese de independência entre atributos correlacionados. Os três métodos concordam "
        f"em {pct(METR['concordancia']['os três'], 0)} dos casos de teste."
    )

with abas[3]:
    c = st.columns(4)
    c[0].metric("Registros brutos", f"{LIMP['linhas_brutas']:,}".replace(",", "."))
    c[1].metric("Registros após limpeza", f"{LIMP['linhas_limpas']:,}".replace(",", "."),
                f"{LIMP['linhas_limpas'] - LIMP['linhas_brutas']}", delta_color="off")
    c[2].metric("Colunas brutas", LIMP["colunas_brutas"])
    c[3].metric("Colunas após engenharia", LIMP["colunas_limpas"])

    aus = {k: v for k, v in LIMP["ausentes_antes"].items() if v > 0}
    fig = go.Figure(go.Bar(y=list(aus), x=list(aus.values()), orientation="h", marker_color=AZUL,
                           text=[f"{v:,} ({v / LIMP['linhas_brutas']:.1%})".replace(",", ".") for v in aus.values()],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} ausentes<extra></extra>"))
    fig.update_xaxes(title="Registros com '?'", range=[0, max(aus.values()) * 1.3])
    grafico(fig, "Valores ausentes por coluna no dataset bruto",
            "dimensionar o problema de dados faltantes antes do tratamento.", altura=220, legenda=False)

    st.subheader("Etapas de tratamento (em ordem de execução)")
    for i, e in enumerate(LIMP["etapas"], 1):
        with st.expander(f"{i}. {e['etapa']} — {e['afetados'] if isinstance(e['afetados'], str) else e['afetados']}"):
            st.markdown(f"**Por quê:** {e['justificativa']}\n\n**Impacto esperado:** {e['impacto']}\n\n"
                        f"Registros após a etapa: {e['linhas_apos']:,}".replace(",", "."))

    st.subheader("Amostra dos dados tratados")
    st.dataframe(df.sample(15, random_state=1).drop(columns=["arquivo_origem"]), hide_index=True, width="stretch")
