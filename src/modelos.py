import json
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C
from src.bayes import BayesManual, bayes_um_atributo

METODOS = ["Bayes (manual)", "Regressão Logística", "Random Forest"]


def criar_regressao_logistica():
    pre = ColumnTransformer([
        ("num", StandardScaler(), C.NUMERICAS_ML),
        ("cat", OneHotEncoder(handle_unknown="ignore"), C.CATEGORICAS_ML),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def criar_random_forest():
    pre = ColumnTransformer([
        ("num", "passthrough", C.NUMERICAS_ML),
        ("cat", OneHotEncoder(handle_unknown="ignore"), C.CATEGORICAS_ML),
    ])
    rf = RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=5,
                                n_jobs=-1, random_state=C.SEED)
    return Pipeline([("pre", pre), ("clf", rf)])


def metricas(y_true, y_pred, p_pos):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "acuracia": accuracy_score(y_true, y_pred),
        "precisao": precision_score(y_true, y_pred, pos_label=1),
        "recall": recall_score(y_true, y_pred, pos_label=1),
        "f1": f1_score(y_true, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_true, p_pos),
        "matriz_confusao": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def treinar_tres(treino):
    bayes = BayesManual(alfa=1.0).fit(treino[C.PREDITORES_BAYES], treino[C.ALVO])
    rl = criar_regressao_logistica().fit(treino[C.NUMERICAS_ML + C.CATEGORICAS_ML], treino["alvo_binario"])
    rf = criar_random_forest().fit(treino[C.NUMERICAS_ML + C.CATEGORICAS_ML], treino["alvo_binario"])
    return bayes, rl, rf


def prever_tres(bayes, rl, rf, dados):
    idx_pos = bayes.classes.index(C.CLASSE_POSITIVA)
    p_bayes = np.array([p[idx_pos] for p in bayes.predict_proba(dados[C.PREDITORES_BAYES])])
    X_ml = dados[C.NUMERICAS_ML + C.CATEGORICAS_ML]
    return {
        "Bayes (manual)": p_bayes,
        "Regressão Logística": rl.predict_proba(X_ml)[:, 1],
        "Random Forest": rf.predict_proba(X_ml)[:, 1],
    }


def executar(df):
    C.MODELOS.mkdir(parents=True, exist_ok=True)
    treino, teste = train_test_split(df, test_size=0.2, stratify=df["alvo_binario"], random_state=C.SEED)
    bayes, rl, rf = treinar_tres(treino)
    probs = prever_tres(bayes, rl, rf, teste)

    resultado = {"n_treino": int(len(treino)), "n_teste": int(len(teste)), "teste": {}, "roc": {}, "cv": {}}
    for m, p in probs.items():
        y_pred = (p >= 0.5).astype(int)
        resultado["teste"][m] = metricas(teste["alvo_binario"], y_pred, p)
        fpr, tpr, _ = roc_curve(teste["alvo_binario"], p)
        passo = max(1, len(fpr) // 200)
        resultado["roc"][m] = {"fpr": fpr[::passo].tolist() + [1.0], "tpr": tpr[::passo].tolist() + [1.0]}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    cv = {m: {"acuracia": [], "f1": [], "roc_auc": []} for m in METODOS}
    for i_tr, i_te in skf.split(df, df["alvo_binario"]):
        tr, te = df.iloc[i_tr], df.iloc[i_te]
        b, l, r = treinar_tres(tr)
        for m, p in prever_tres(b, l, r, te).items():
            y_pred = (p >= 0.5).astype(int)
            cv[m]["acuracia"].append(accuracy_score(te["alvo_binario"], y_pred))
            cv[m]["f1"].append(f1_score(te["alvo_binario"], y_pred))
            cv[m]["roc_auc"].append(roc_auc_score(te["alvo_binario"], p))
    resultado["cv"] = {m: {k: {"media": float(np.mean(v)), "desvio": float(np.std(v))} for k, v in d.items()}
                       for m, d in cv.items()}

    preds = {m: (p >= 0.5).astype(int) for m, p in probs.items()}
    resultado["concordancia"] = {
        "Bayes x RL": float((preds["Bayes (manual)"] == preds["Regressão Logística"]).mean()),
        "Bayes x RF": float((preds["Bayes (manual)"] == preds["Random Forest"]).mean()),
        "RL x RF": float((preds["Regressão Logística"] == preds["Random Forest"]).mean()),
        "os três": float(((preds["Bayes (manual)"] == preds["Regressão Logística"]) &
                          (preds["Regressão Logística"] == preds["Random Forest"])).mean()),
    }

    nomes = list(rl.named_steps["pre"].get_feature_names_out())
    resultado["coef_rl"] = dict(zip(nomes, rl.named_steps["clf"].coef_[0].tolist()))
    nomes_rf = list(rf.named_steps["pre"].get_feature_names_out())
    resultado["importancia_rf"] = dict(zip(nomes_rf, rf.named_steps["clf"].feature_importances_.tolist()))

    resultado["bayes_um_atributo"] = {
        "Graduação": bayes_um_atributo(treino["escolaridade"], treino[C.ALVO], "5. Graduação", ">50K"),
        "Casado(a)": bayes_um_atributo(treino["estado_civil"], treino[C.ALVO], "Casado(a)", ">50K"),
    }
    resultado["priori"] = bayes.priori
    resultado["contagem_classe"] = bayes.contagem_classe

    with open(C.MODELOS / "modelos.pkl", "wb") as f:
        pickle.dump({"bayes": bayes, "rl": rl, "rf": rf}, f)
    with open(C.RELATORIOS / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    teste.assign(**{f"p_{m}": p for m, p in probs.items()}).to_csv(
        C.DADOS_PROCESSADOS / "predicoes_teste.csv", index=False)
    return resultado


def carregar_modelos():
    with open(C.MODELOS / "modelos.pkl", "rb") as f:
        return pickle.load(f)


def registro_novo(idade, anos_estudo, horas, ganho, perda, estado_civil, ocupacao, vinculo, sexo):
    from src.limpeza import movimentacao_capital
    with open(C.RELATORIOS / "relatorio_limpeza.json", encoding="utf-8") as f:
        par = json.load(f)["parametros"]
    horas_w = float(np.clip(horas, par["horas_p01"], par["horas_p99"]))
    linha = {
        "idade": idade, "anos_estudo": anos_estudo, "horas_semana": horas_w,
        "log_ganho_capital": np.log1p(ganho), "log_perda_capital": np.log1p(perda),
        "estado_civil": estado_civil, "ocupacao": ocupacao, "vinculo": vinculo, "sexo": sexo,
        "escolaridade": C.nivel_escolaridade(anos_estudo),
        "faixa_etaria": str(pd.cut([idade], C.BINS_IDADE, labels=C.ROTULOS_IDADE)[0]),
        "faixa_horas": str(pd.cut([horas_w], C.BINS_HORAS, labels=C.ROTULOS_HORAS)[0]),
        "movimentacao_capital": str(movimentacao_capital([ganho], [perda])[0]),
    }
    return pd.DataFrame([linha])
