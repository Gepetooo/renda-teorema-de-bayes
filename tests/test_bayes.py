import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bayes import BayesManual, bayes_um_atributo

X = [
    {"tempo": "sol", "vento": "fraco"}, {"tempo": "sol", "vento": "forte"},
    {"tempo": "chuva", "vento": "fraco"}, {"tempo": "chuva", "vento": "forte"},
    {"tempo": "sol", "vento": "fraco"}, {"tempo": "nublado", "vento": "fraco"},
]
y = ["sim", "nao", "sim", "nao", "sim", "sim"]


def test_priori():
    b = BayesManual(alfa=1).fit(X, y)
    assert b.priori == {"nao": 2 / 6, "sim": 4 / 6}


def test_verossimilhanca_com_laplace():
    b = BayesManual(alfa=1).fit(X, y)
    assert math.isclose(b.verossimilhanca["tempo"]["sim"]["sol"], 3 / 7)
    assert math.isclose(b.verossimilhanca["tempo"]["nao"]["nublado"], 1 / 5)


def test_posteriori_confere_com_conta_manual():
    b = BayesManual(alfa=1).fit(X, y)
    x = {"tempo": "sol", "vento": "fraco"}
    conj_sim = (4 / 6) * (3 / 7) * ((4 + 1) / (4 + 2))
    conj_nao = (2 / 6) * (2 / 5) * ((0 + 1) / (2 + 2))
    esperado = conj_sim / (conj_sim + conj_nao)
    post = b.posteriori(x)
    assert math.isclose(post["sim"], esperado)
    assert math.isclose(sum(post.values()), 1.0)


def test_log_e_produto_dao_o_mesmo_resultado():
    b = BayesManual(alfa=1).fit(X, y)
    e = b.explicar({"tempo": "chuva", "vento": "forte"})
    for c in b.classes:
        assert math.isclose(e["posteriori"][c], e["posteriori_log"][c])


def test_valor_nunca_visto_nao_zera():
    b = BayesManual(alfa=1).fit(X, y)
    post = b.posteriori({"tempo": "neve", "vento": "fraco"})
    assert all(0 < p < 1 for p in post.values())


def test_bayes_um_atributo_igual_contagem_direta():
    r = bayes_um_atributo([d["tempo"] for d in X], y, "sol", "sim")
    assert math.isclose(r["P(C|x) via Bayes"], r["P(C|x) via contagem direta"])
    assert math.isclose(r["P(C|x) via Bayes"], 2 / 3)


if __name__ == "__main__":
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            f()
            print("ok", nome)
