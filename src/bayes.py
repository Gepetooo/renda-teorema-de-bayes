import math
from collections import Counter, defaultdict


class BayesManual:
    def __init__(self, alfa: float = 1.0):
        self.alfa = alfa
        self.classes = []
        self.atributos = []
        self.n_total = 0
        self.contagem_classe = {}
        self.contagem_cond = {}
        self.valores = {}
        self.priori = {}
        self.verossimilhanca = {}

    def fit(self, X, y):
        linhas = _para_lista_de_dicts(X)
        rotulos = [str(v) for v in y]
        self.atributos = list(linhas[0].keys())
        self.n_total = len(rotulos)

        self.contagem_classe = dict(Counter(rotulos))
        self.classes = sorted(self.contagem_classe)
        self.priori = {c: self.contagem_classe[c] / self.n_total for c in self.classes}

        self.contagem_cond = {a: {c: defaultdict(int) for c in self.classes} for a in self.atributos}
        valores = {a: set() for a in self.atributos}
        for linha, c in zip(linhas, rotulos):
            for a in self.atributos:
                v = str(linha[a])
                self.contagem_cond[a][c][v] += 1
                valores[a].add(v)
        self.valores = {a: sorted(vs) for a, vs in valores.items()}

        self.verossimilhanca = {}
        for a in self.atributos:
            k = len(self.valores[a])
            self.verossimilhanca[a] = {}
            for c in self.classes:
                n_c = self.contagem_classe[c]
                self.verossimilhanca[a][c] = {
                    v: (self.contagem_cond[a][c].get(v, 0) + self.alfa) / (n_c + self.alfa * k)
                    for v in self.valores[a]
                }
        return self

    def _p_cond(self, atributo, classe, valor):
        valor = str(valor)
        tabela = self.verossimilhanca[atributo][classe]
        if valor in tabela:
            return tabela[valor]
        k = len(self.valores[atributo]) + 1
        return self.alfa / (self.contagem_classe[classe] + self.alfa * k)

    def posteriori(self, x: dict) -> dict:
        log_conj = {}
        for c in self.classes:
            s = math.log(self.priori[c])
            for a in self.atributos:
                s += math.log(self._p_cond(a, c, x[a]))
            log_conj[c] = s
        m = max(log_conj.values())
        soma = sum(math.exp(v - m) for v in log_conj.values())
        return {c: math.exp(log_conj[c] - m) / soma for c in self.classes}

    def predict_proba(self, X):
        return [[p[c] for c in self.classes] for p in map(self.posteriori, _para_lista_de_dicts(X))]

    def predict(self, X):
        return [max(p, key=p.get) for p in map(self.posteriori, _para_lista_de_dicts(X))]

    def explicar(self, x: dict) -> dict:
        passos = []
        for a in self.atributos:
            linha = {"atributo": a, "valor": str(x[a])}
            for c in self.classes:
                linha[f"contagem | {c}"] = self.contagem_cond[a][c].get(str(x[a]), 0)
                linha[f"P(x|{c})"] = self._p_cond(a, c, x[a])
            passos.append(linha)

        verossim = {c: math.prod(self._p_cond(a, c, x[a]) for a in self.atributos) for c in self.classes}
        conjunta = {c: verossim[c] * self.priori[c] for c in self.classes}
        evidencia = sum(conjunta.values())
        post = {c: conjunta[c] / evidencia for c in self.classes}
        return {
            "priori": dict(self.priori),
            "contagem_classe": dict(self.contagem_classe),
            "passos": passos,
            "verossimilhanca": verossim,
            "conjunta": conjunta,
            "evidencia": evidencia,
            "posteriori": post,
            "posteriori_log": self.posteriori(x),
        }

    def tabela_verossimilhanca(self, atributo):
        return [
            {"valor": v,
             **{f"n | {c}": self.contagem_cond[atributo][c].get(v, 0) for c in self.classes},
             **{f"P(x|{c})": self.verossimilhanca[atributo][c][v] for c in self.classes}}
            for v in self.valores[atributo]
        ]


def bayes_um_atributo(valores, rotulos, valor, classe):
    valores = [str(v) for v in valores]
    rotulos = [str(r) for r in rotulos]
    n = len(rotulos)
    n_c = sum(r == classe for r in rotulos)
    n_x = sum(v == valor for v in valores)
    n_xc = sum(v == valor and r == classe for v, r in zip(valores, rotulos))
    p_c = n_c / n
    p_x_dado_c = n_xc / n_c
    p_x = n_x / n
    return {
        "n": n, "n_C": n_c, "n_x": n_x, "n_xC": n_xc,
        "P(C)": p_c, "P(x|C)": p_x_dado_c, "P(x)": p_x,
        "P(C|x) via Bayes": p_x_dado_c * p_c / p_x,
        "P(C|x) via contagem direta": n_xc / n_x,
    }


def _para_lista_de_dicts(X):
    if isinstance(X, dict):
        return [X]
    if isinstance(X, list):
        return X
    return X.astype(str).to_dict(orient="records")
