import warnings

warnings.filterwarnings("ignore")

from src import limpeza, modelos, figuras

if __name__ == "__main__":
    print("1/3 Limpeza e engenharia de atributos...")
    df, resumo = limpeza.executar()
    print(f"    {resumo['linhas_brutas']} -> {resumo['linhas_limpas']} registros")
    print("2/3 Treinando Bayes manual, Regressão Logística e Random Forest...")
    res = modelos.executar(df)
    for m, r in res["teste"].items():
        print(f"    {m:22s} acc={r['acuracia']:.3f} prec={r['precisao']:.3f} rec={r['recall']:.3f} "
              f"f1={r['f1']:.3f} auc={r['roc_auc']:.3f}")
    print("3/3 Gerando figuras do relatório...")
    figuras.executar(df, res)
    print("Pronto. Rode:  streamlit run app.py")
