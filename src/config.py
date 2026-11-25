from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS_BRUTOS = RAIZ / "data" / "raw"
DADOS_PROCESSADOS = RAIZ / "data" / "processed"
MODELOS = RAIZ / "models"
RELATORIOS = RAIZ / "reports"
FIGURAS = RELATORIOS / "figuras"

URL_DATASET = "https://archive.ics.uci.edu/dataset/2/adult"
SEED = 42

COLUNAS_ORIGINAIS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]

MAPA_VINCULO = {
    "Private": "Setor privado",
    "Self-emp-not-inc": "Autônomo",
    "Self-emp-inc": "Empresário",
    "Federal-gov": "Governo",
    "State-gov": "Governo",
    "Local-gov": "Governo",
    "Without-pay": "Sem remuneração",
    "Never-worked": "Sem remuneração",
}

MAPA_OCUPACAO = {
    "Tech-support": "Suporte técnico",
    "Craft-repair": "Artesanato/Reparos",
    "Other-service": "Outros serviços",
    "Sales": "Vendas",
    "Exec-managerial": "Executivo/Gerência",
    "Prof-specialty": "Profissional especializado",
    "Handlers-cleaners": "Manuseio/Limpeza",
    "Machine-op-inspct": "Operador de máquinas",
    "Adm-clerical": "Administrativo",
    "Farming-fishing": "Agricultura/Pesca",
    "Transport-moving": "Transporte",
    "Priv-house-serv": "Serviço doméstico",
    "Protective-serv": "Segurança/Forças Armadas",
    "Armed-Forces": "Segurança/Forças Armadas",
}

MAPA_ESTADO_CIVIL = {
    "Married-civ-spouse": "Casado(a)",
    "Married-AF-spouse": "Casado(a)",
    "Never-married": "Solteiro(a)",
    "Divorced": "Divorciado(a)",
    "Separated": "Separado(a)",
    "Married-spouse-absent": "Separado(a)",
    "Widowed": "Viúvo(a)",
}

MAPA_SEXO = {"Male": "Masculino", "Female": "Feminino"}

MAPA_RACA = {
    "White": "Branca",
    "Black": "Negra",
    "Asian-Pac-Islander": "Asiática/Ilhas do Pacífico",
    "Amer-Indian-Eskimo": "Indígena",
    "Other": "Outra",
}

def nivel_escolaridade(n: int) -> str:
    if n <= 8:
        return "1. Médio incompleto ou menos"
    if n == 9:
        return "2. Ensino médio"
    if n == 10:
        return "3. Superior incompleto"
    if n in (11, 12):
        return "4. Técnico/Tecnólogo"
    if n == 13:
        return "5. Graduação"
    if n == 14:
        return "6. Mestrado"
    if n == 15:
        return "7. Escola profissional"
    return "8. Doutorado"


ORDEM_ESCOLARIDADE = [
    "1. Médio incompleto ou menos", "2. Ensino médio", "3. Superior incompleto",
    "4. Técnico/Tecnólogo", "5. Graduação", "6. Mestrado",
    "7. Escola profissional", "8. Doutorado",
]

EDUCACAO_NUM_LABEL = {
    1: "Pré-escola", 2: "1º–4º ano", 3: "5º–6º ano", 4: "7º–8º ano", 5: "9º ano",
    6: "10º ano", 7: "11º ano", 8: "12º ano (sem diploma)", 9: "Ensino médio completo",
    10: "Superior incompleto", 11: "Técnico (vocacional)", 12: "Tecnólogo (acadêmico)",
    13: "Graduação", 14: "Mestrado", 15: "Escola profissional (Direito/Medicina)",
    16: "Doutorado",
}

BINS_IDADE = [16, 24, 34, 44, 54, 64, 120]
ROTULOS_IDADE = ["17–24", "25–34", "35–44", "45–54", "55–64", "65+"]

BINS_HORAS = [0, 34, 40, 50, 200]
ROTULOS_HORAS = ["Até 34h (parcial)", "35–40h", "41–50h", "Mais de 50h"]

ORDEM_CAPITAL = ["Nenhuma", "Perda", "Ganho < 5 mil", "Ganho ≥ 5 mil"]

ALVO = "renda"
CLASSES = ["<=50K", ">50K"]
CLASSE_POSITIVA = ">50K"

PREDITORES_BAYES = [
    "faixa_etaria", "escolaridade", "estado_civil", "ocupacao",
    "vinculo", "faixa_horas", "sexo", "movimentacao_capital",
]

NUMERICAS_ML = ["idade", "anos_estudo", "horas_semana", "log_ganho_capital", "log_perda_capital"]
CATEGORICAS_ML = ["estado_civil", "ocupacao", "vinculo", "sexo"]

NOMES_AMIGAVEIS = {
    "faixa_etaria": "Faixa etária", "escolaridade": "Escolaridade",
    "estado_civil": "Estado civil", "ocupacao": "Ocupação", "vinculo": "Vínculo de trabalho",
    "faixa_horas": "Horas por semana", "sexo": "Sexo",
    "movimentacao_capital": "Movimentação de capital", "idade": "Idade",
    "anos_estudo": "Anos de estudo (education_num)", "horas_semana": "Horas por semana",
    "log_ganho_capital": "log(1 + ganho de capital)",
    "log_perda_capital": "log(1 + perda de capital)", "raca": "Raça",
    "ganho_capital": "Ganho de capital", "perda_capital": "Perda de capital",
}

COR_CLASSE = {"<=50K": "#2a78d6", ">50K": "#eb6834"}
COR_METODO = {"Bayes (manual)": "#2a78d6", "Regressão Logística": "#eb6834", "Random Forest": "#1baf7a"}
COR_SEQUENCIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
COR_DIVERGENTE = ["#2a78d6", "#f0efec", "#e34948"]
TEXTO_PRIMARIO = "#0b0b0b"
TEXTO_SECUNDARIO = "#52514e"
GRADE = "#e4e3df"
