import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import analise as A
from src import config as C

AZUL, LARANJA, VERDE = C.COR_CLASSE["<=50K"], C.COR_CLASSE[">50K"], "#1baf7a"
CMAP_SEQ = LinearSegmentedColormap.from_list("seq", C.COR_SEQUENCIAL)
CMAP_DIV = LinearSegmentedColormap.from_list("div", C.COR_DIVERGENTE)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": C.GRADE, "axes.labelcolor": C.TEXTO_SECUNDARIO,
    "xtick.color": C.TEXTO_SECUNDARIO, "ytick.color": C.TEXTO_SECUNDARIO,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C.GRADE, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "text.color": C.TEXTO_PRIMARIO,
})


def _salvar(fig, nome, objetivo):
    texto = f"Objetivo: {objetivo}"
    if fig._suptitle is not None:
        titulo = fig._suptitle.get_text()
        fig._suptitle.set_text("")
        fig.text(0.0, 1.10, titulo, fontsize=12, fontweight="bold", ha="left", va="bottom")
        fig.text(0.0, 1.04, texto, fontsize=8.5, color=C.TEXTO_SECUNDARIO, ha="left", va="bottom")
    else:
        ax = fig.axes[0]
        ax.set_title(ax.get_title(loc="left"), loc="left", pad=20)
        ax.text(0.0, 1.015, texto, transform=ax.transAxes, fontsize=8.5,
                color=C.TEXTO_SECUNDARIO, ha="left", va="bottom")
    fig.savefig(C.FIGURAS / nome)
    plt.close(fig)


def _barras_taxa(ax, t, col, horizontal=False):
    rot = t[col].astype(str).tolist()
    vals = t["taxa"].to_numpy()
    if horizontal:
        ax.barh(rot, vals, color=LARANJA, height=0.7)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8.5, color=C.TEXTO_PRIMARIO)
        ax.set_xlabel("Proporção com renda >50K")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    else:
        ax.bar(rot, vals, color=LARANJA, width=0.7)
        ax.grid(axis="x", visible=False)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=8.5, color=C.TEXTO_PRIMARIO)
        ax.set_ylabel("Proporção com renda >50K")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def executar(df, res):
    C.FIGURAS.mkdir(parents=True, exist_ok=True)
    with open(C.RELATORIOS / "relatorio_limpeza.json", encoding="utf-8") as f:
        limp = json.load(f)
    taxa_geral = df["alvo_binario"].mean()

    aus = {k: v for k, v in limp["ausentes_antes"].items() if v > 0}
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(list(aus), list(aus.values()), color=AZUL, height=0.55)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    for i, v in enumerate(aus.values()):
        ax.text(v + 30, i, f"{v:,} ({v / limp['linhas_brutas']:.1%})".replace(",", "."), va="center", fontsize=9)
    ax.set_xlim(0, max(aus.values()) * 1.3)
    ax.set_title("Valores ausentes ('?') por coluna no dataset bruto")
    ax.set_xlabel("Registros")
    _salvar(fig, "fig01_ausentes.png", "identificar quais colunas precisam de tratamento de ausentes e em que escala.")

    cont = df[C.ALVO].value_counts().reindex(C.CLASSES)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar(cont.index, cont.values, color=[AZUL, LARANJA], width=0.55)
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(cont.values):
        ax.text(i, v + 400, f"{v:,}".replace(",", ".") + f"  ({v / cont.sum():.1%})", ha="center", fontsize=9)
    ax.set_ylim(0, cont.max() * 1.15)
    ax.set_title("Distribuição da variável alvo (renda anual)")
    ax.set_ylabel("Registros")
    _salvar(fig, "fig02_alvo.png", "medir o desbalanceamento entre as classes (define as probabilidades a priori).")

    fig, ax = plt.subplots(figsize=(7, 3.3))
    bins = np.arange(17, 92, 3)
    for cl, cor in C.COR_CLASSE.items():
        ax.hist(df.loc[df[C.ALVO] == cl, "idade"], bins=bins, density=True, histtype="step",
                linewidth=2, color=cor, label=cl)
    ax.legend(title="Renda", frameon=False)
    ax.set_title("Distribuição da idade por classe de renda")
    ax.set_xlabel("Idade (anos)"); ax.set_ylabel("Densidade")
    _salvar(fig, "fig03_idade.png", "comparar o formato da distribuição de idade entre as duas classes de renda.")

    fig, ax = plt.subplots(figsize=(6, 3))
    dados = [df.loc[df[C.ALVO] == cl, "horas_semana"] for cl in C.CLASSES]
    bp = ax.boxplot(dados, vert=False, tick_labels=C.CLASSES, patch_artist=True, widths=0.5,
                    flierprops=dict(marker="o", markersize=2, alpha=0.3, markeredgecolor=C.TEXTO_SECUNDARIO),
                    medianprops=dict(color=C.TEXTO_PRIMARIO, linewidth=1.5))
    for patch, cor in zip(bp["boxes"], [AZUL, LARANJA]):
        patch.set_facecolor(cor); patch.set_alpha(0.75); patch.set_edgecolor(cor)
    ax.set_title("Horas trabalhadas por semana por classe de renda")
    ax.set_xlabel("Horas por semana (após winsorização P1–P99)")
    _salvar(fig, "fig04_horas.png", "verificar se a jornada de trabalho difere entre as classes (mediana e dispersão).")

    t = A.taxa_por(df, "escolaridade", C.ORDEM_ESCOLARIDADE)
    t["escolaridade"] = t["escolaridade"].astype(str).str[3:]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _barras_taxa(ax, t, "escolaridade")
    ax.axhline(taxa_geral, color=C.TEXTO_SECUNDARIO, linestyle="--", linewidth=1)
    ax.text(len(t) - 0.5, taxa_geral + 0.015, f"média geral {taxa_geral:.0%}", ha="right", fontsize=8,
            color=C.TEXTO_SECUNDARIO)
    ax.tick_params(axis="x", labelrotation=25)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.set_title("Proporção de renda >50K por nível de escolaridade")
    _salvar(fig, "fig05_escolaridade.png", "avaliar a relação entre escolaridade (ordinal) e a probabilidade de renda alta.")

    t = A.taxa_por(df, "estado_civil")
    fig, ax = plt.subplots(figsize=(6.5, 3))
    _barras_taxa(ax, t, "estado_civil", horizontal=True)
    ax.set_xlim(0, 0.55)
    ax.set_title("Proporção de renda >50K por estado civil")
    _salvar(fig, "fig06_estado_civil.png", "identificar o atributo qualitativo com maior separação entre as classes.")

    t = A.taxa_por(df, "ocupacao")
    fig, ax = plt.subplots(figsize=(7, 5))
    _barras_taxa(ax, t, "ocupacao", horizontal=True)
    ax.set_xlim(0, 0.58)
    ax.set_title("Proporção de renda >50K por ocupação")
    _salvar(fig, "fig07_ocupacao.png", "ranquear as ocupações pela chance de renda alta.")

    cor = A.correlacao_numericas(df)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(cor.values, cmap=CMAP_DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cor)), cor.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(cor)), cor.index)
    ax.grid(False)
    for i in range(len(cor)):
        for j in range(len(cor)):
            ax.text(j, i, f"{cor.values[i, j]:.2f}", ha="center", va="center", fontsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlação de Pearson")
    ax.set_title("Correlação entre variáveis quantitativas e o alvo")
    _salvar(fig, "fig08_correlacao.png", "medir relações lineares entre as variáveis numéricas e com a renda (0/1).")

    v = A.associacao_com_alvo(df)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(v["atributo"], v["v_cramer"], color=AZUL, height=0.65)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    for i, val in enumerate(v["v_cramer"]):
        ax.text(val + 0.005, i, f"{val:.2f}", va="center", fontsize=8.5)
    ax.set_xlabel("V de Cramér (0 = sem associação, 1 = associação total)")
    ax.set_title("Força de associação de cada atributo categórico com a renda")
    _salvar(fig, "fig09_cramer.png", "escolher os preditores do modelo bayesiano pela força de associação com o alvo.")

    tc = A.taxa_cruzada(df, "escolaridade", "faixa_etaria", C.ORDEM_ESCOLARIDADE, C.ROTULOS_IDADE)
    tc.index = [i[3:] for i in tc.index]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    im = ax.imshow(tc.values, cmap=CMAP_SEQ, vmin=0, vmax=0.85, aspect="auto")
    ax.set_xticks(range(tc.shape[1]), tc.columns); ax.set_yticks(range(tc.shape[0]), tc.index)
    ax.grid(False)
    for i in range(tc.shape[0]):
        for j in range(tc.shape[1]):
            val = tc.values[i, j]
            ax.text(j, i, "sem dados" if np.isnan(val) else f"{val:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if val > 0.45 else C.TEXTO_PRIMARIO)
    fig.colorbar(im, ax=ax, shrink=0.85, label="Proporção >50K",
                 format=matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Faixa etária")
    ax.set_title("Proporção de renda >50K por escolaridade e faixa etária")
    _salvar(fig, "fig10_idade_escolaridade.png", "observar a interação entre idade e escolaridade (efeito combinado).")

    tc = A.taxa_cruzada(df, "estado_civil", "sexo")
    tc = tc.loc[tc.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(tc)); w = 0.38
    for k, (sx, cor) in enumerate([("Feminino", VERDE), ("Masculino", AZUL)]):
        ax.bar(x + (k - 0.5) * w, tc[sx], width=w - 0.03, color=cor, label=sx)
    ax.set_xticks(x, tc.index); ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.legend(frameon=False); ax.set_ylabel("Proporção >50K")
    ax.set_title("Proporção de renda >50K por sexo dentro de cada estado civil")
    _salvar(fig, "fig11_sexo_estado_civil.png", "verificar se a diferença entre sexos persiste controlando pelo estado civil.")

    t = A.taxa_por(df, "movimentacao_capital", C.ORDEM_CAPITAL)
    t["movimentacao_capital"] = [(c + "\n" + f"(n={n:,})").replace(",", ".")
                                 for c, n in zip(t["movimentacao_capital"].astype(str), t["registros"])]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    _barras_taxa(ax, t, "movimentacao_capital")
    ax.set_ylim(0, 1.05)
    ax.set_title("Proporção de renda >50K por movimentação de capital")
    _salvar(fig, "fig12_capital.png", "avaliar o atributo criado por engenharia (ganho/perda de capital).")

    met = ["acuracia", "precisao", "recall", "f1", "roc_auc"]
    nomes_met = ["Acurácia", "Precisão", "Recall", "F1", "ROC AUC"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(met)); w = 0.27
    for k, (m, cor) in enumerate(C.COR_METODO.items()):
        vals = [res["teste"][m][k_] for k_ in met]
        ax.bar(x + (k - 1) * w, vals, width=w - 0.03, color=cor, label=m)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 1) * w, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, nomes_met); ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Métricas no conjunto de teste (classe positiva: >50K)")
    _salvar(fig, "fig13_metricas.png", "comparar o desempenho dos três métodos em várias métricas.")

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"wspace": 0.35})
    for ax, m in zip(axs, C.COR_METODO):
        mc = np.array(res["teste"][m]["matriz_confusao"])
        ax.imshow(mc, cmap=CMAP_SEQ, vmin=0, vmax=mc.max())
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mc[i, j]:,}".replace(",", "."), ha="center", va="center",
                        color="white" if mc[i, j] > mc.max() * 0.5 else C.TEXTO_PRIMARIO, fontsize=11)
        ax.set_xticks([0, 1], C.CLASSES); ax.set_yticks([0, 1], C.CLASSES)
        ax.set_xlabel("Previsto")
        if m == "Bayes (manual)":
            ax.set_ylabel("Real")
        ax.set_title(m, fontsize=11)
    fig.suptitle("Matrizes de confusão no conjunto de teste", x=0.0, ha="left", fontweight="bold")
    _salvar(fig, "fig14_confusao.png", "ver onde cada método erra (falsos positivos vs. falsos negativos).")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for m, cor in C.COR_METODO.items():
        ax.plot(res["roc"][m]["fpr"], res["roc"][m]["tpr"], color=cor, linewidth=2,
                label=f"{m} (AUC={res['teste'][m]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=C.TEXTO_SECUNDARIO, linewidth=1)
    ax.set_xlabel("Taxa de falsos positivos"); ax.set_ylabel("Taxa de verdadeiros positivos (recall)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.set_title("Curvas ROC no conjunto de teste")
    _salvar(fig, "fig15_roc.png", "comparar a capacidade de ordenação das probabilidades independentemente do limiar.")

    pred = pd.read_csv(C.DADOS_PROCESSADOS / "predicoes_teste.csv")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=C.TEXTO_SECUNDARIO, linewidth=1, label="Calibração perfeita")
    for m, cor in C.COR_METODO.items():
        cal = A.calibracao(pred["alvo_binario"], pred[f"p_{m}"])
        ax.plot(cal["previsto"], cal["observado"], marker="o", markersize=5, color=cor, linewidth=2, label=m)
    ax.set_xlabel("Probabilidade prevista de >50K"); ax.set_ylabel("Proporção real de >50K")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Calibração das probabilidades")
    _salvar(fig, "fig16_calibracao.png", "verificar se uma probabilidade prevista de 70% corresponde a ~70% de acertos.")

    imp = pd.Series(res["importancia_rf"])
    imp.index = [i.split("__", 1)[1] for i in imp.index]
    imp = imp.sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=VERDE, height=0.65)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Importância (redução média de impureza)")
    ax.set_title("Random Forest: 12 atributos mais importantes")
    _salvar(fig, "fig17_importancia_rf.png", "identificar em quais atributos a floresta mais se apoia.")

    from src.modelos import carregar_modelos
    bayes = carregar_modelos()["bayes"]
    tab = pd.DataFrame(bayes.tabela_verossimilhanca("escolaridade"))
    tab["valor"] = tab["valor"].str[3:]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(tab)); w = 0.38
    for k, cl in enumerate(C.CLASSES):
        ax.bar(x + (k - 0.5) * w, tab[f"P(x|{cl})"], width=w - 0.03, color=C.COR_CLASSE[cl], label=f"P(escolaridade | {cl})")
    ax.set_xticks(x, tab["valor"], rotation=25, ha="right", rotation_mode="anchor")
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.legend(frameon=False)
    ax.set_title("Verossimilhanças P(escolaridade | classe) estimadas no treino")
    _salvar(fig, "fig18_verossimilhanca.png", "mostrar como cada classe 'gera' os níveis de escolaridade (base do Bayes).")
