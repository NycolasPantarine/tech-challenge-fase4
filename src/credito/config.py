"""Constantes centrais do projeto: caminhos, semente, esquema e parametros de divisao.

Qualquer valor que mais de um modulo precise (nomes de colunas, fracoes de divisao,
semente) fica aqui, para existir uma unica fonte de verdade.
"""

from __future__ import annotations

from pathlib import Path

# --- Caminhos (relativos a raiz do repositorio) -------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

RAW_ZIP_PATH = DATA_RAW_DIR / "uci_default_credit.zip"

# --- Fonte dos dados (UCI, licenca CC BY 4.0) -------------------------------------------
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
# Conferido na maquina do autor em 23/12/2026 (tamanho 5.539.494 bytes).
UCI_ZIP_SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"

# --- Esquema ------------------------------------------------------------------------------
ID_COL = "ID"
TARGET_COL = "default"
RAW_TARGET_COL = "default payment next month"

# O arquivo original nomeia PAY_0 e depois PAY_2..PAY_6 (nao existe PAY_1).
# Padronizamos para PAY_1..PAY_6 (PAY_1 = setembro, o mais recente).
RAW_RENAMES = {"PAY_0": "PAY_1", RAW_TARGET_COL: TARGET_COL}

PAY_STATUS_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_AMT_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
NUMERIC_COLS = ["LIMIT_BAL", "AGE", *PAY_STATUS_COLS, *BILL_AMT_COLS, *PAY_AMT_COLS]

EXPECTED_COLUMNS = [
    ID_COL,
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *PAY_STATUS_COLS,
    *BILL_AMT_COLS,
    *PAY_AMT_COLS,
    TARGET_COL,
]

# Atributo protegido: fica no dataset (auditoria de vies, Bloco 5) mas NAO entra no modelo.
EXCLUDED_FROM_MODEL = ["SEX"]
MODEL_FEATURES = [
    c for c in EXPECTED_COLUMNS if c not in (ID_COL, TARGET_COL, *EXCLUDED_FROM_MODEL)
]
ONE_HOT_COLS = ["EDUCATION", "MARRIAGE"]

# Categorias nao documentadas na fonte (EDUCATION 0/5/6, MARRIAGE 0) sao agrupadas em "outros".
EDUCATION_OTHERS = 4
MARRIAGE_OTHERS = 3

# --- Divisao dos dados ----------------------------------------------------------------------
RANDOM_SEED = 42
REFERENCE_FRAC = 0.70  # treino + validacao do modelo; tambem e a base de comparacao do drift
PRODUCTION_CLEAN_FRAC = 0.15  # producao sem alteracao: teste final e controle do detector
PRODUCTION_DRIFT_FRAC = 0.15  # producao que sera degradada na simulacao de drift (Bloco 3)
VALID_FRAC_OF_REFERENCE = 0.20  # parte da referencia usada para validar/escolher o modelo

REFERENCE_NAME = "reference"
PRODUCTION_CLEAN_NAME = "production_clean"
PRODUCTION_DRIFT_NAME = "production_drift_source"

# --- Contrato de dados (Bloco 2) ------------------------------------------------------------
CONTRACT_VERSION = "1.0.0"
QUARANTINE_DIR = ROOT_DIR / "data" / "quarantine"
VALIDATION_REPORTS_DIR = REPORTS_DIR / "validation"

DOMAIN_SEX = (1, 2)
DOMAIN_EDUCATION = (0, 1, 2, 3, 4, 5, 6)  # 0, 5 e 6 nao documentados, mas presentes na base
DOMAIN_MARRIAGE = (0, 1, 2, 3)  # 0 nao documentado, mas presente na base
DOMAIN_PAY_STATUS = tuple(range(-2, 9))  # -2..8 observados na base de referencia
DOMAIN_TARGET = (0, 1)

LIMIT_BAL_RANGE = (10_000, 1_000_000)  # observado na referencia: 10.000 a 1.000.000
AGE_RANGE = (18, 100)  # regra de negocio (maioridade); referencia: 21 a 75
BILL_AMT_WARN_RANGE = (-500_000, 2_000_000)  # referencia: -209.051 a 983.931 (so alerta)

# Politica em camadas
MAX_ROW_VIOLATION_RATE = 0.01  # acima disso, o lote inteiro e bloqueado
# Categorias nao documentadas: referencia tem ~1,2% (EDUCATION 0/5/6) e ~0,2% (MARRIAGE 0).
# Limite = cerca de 2,5x a taxa da referencia; acima disso o lote e bloqueado.
UNDOCUMENTED_EDUCATION = (0, 5, 6)
UNDOCUMENTED_MARRIAGE = (0,)
MAX_UNDOCUMENTED_EDUCATION_SHARE = 0.03
MAX_UNDOCUMENTED_MARRIAGE_SHARE = 0.005

# --- Drift (Bloco 3) ------------------------------------------------------------------------
DRIFT_REPORTS_DIR = REPORTS_DIR / "drift"
SIMULATED_DIR = ROOT_DIR / "data" / "simulated"  # lotes simulados (regeneraveis; nao versionados)
EVIDENTLY_REPORTS_DIR = REPORTS_DIR / "evidently"

# Colunas monitoradas: as do modelo + SEX (a populacao tambem e monitorada, mesmo
# que SEX nao entre no modelo)
MONITORED_COLS = [*MODEL_FEATURES, *EXCLUDED_FROM_MODEL]
NOMINAL_COLS = ["EDUCATION", "MARRIAGE", "SEX"]  # sem ordem: qui-quadrado em vez de KS
DISCRETE_MAX_UNIQUE = 12  # ate isso de valores distintos na referencia: faixas = categorias

# PSI (limiares das aulas D1 A02/A06/A07; a D3 A04 usa 0,20 em vez de 0,25)
PSI_MODERATE = 0.10
PSI_HIGH = 0.25
PSI_EPSILON = 1e-4  # piso das proporcoes, evita log(0) sem inflar o resultado
PSI_BINS = 10

# KS e qui-quadrado: com milhares de linhas, p-valor sozinho acusa diferencas irrelevantes.
# So marcamos como significativo com p < alfa/n_testes (Bonferroni) E tamanho de efeito minimo.
TEST_ALPHA = 0.05
MIN_EFFECT_SIZE = 0.05  # D do KS ou V de Cramer

# Classificador de dominio (drift multivariado): AUC ~0,5 = sem drift
DOMAIN_AUC_MODERATE = 0.60
DOMAIN_CV_FOLDS = 5

# Desempenho (precisa de rotulos, que em producao chegam com atraso)
AUC_DROP_ALERT = 0.03  # queda de AUC em relacao ao controle
BOOTSTRAP_ROUNDS = 500
BOOTSTRAP_ALPHA = 0.05

# Parametros da simulacao (calibrados empiricamente; ver docs/simulacao_drift.md)
SIM_SOURCE_ROWS = 2500  # linhas selecionadas na reamostragem ponderada
TILT_STRENGTH_MILD = 0.4
TILT_STRENGTH_STRONG = 1.2
CONCEPT_P_FORGIVE = 0.25
CONCEPT_P_SHOCK = 0.05
UNIT_ERROR_DIVISOR = 100

# --- Observabilidade (Bloco 4) --------------------------------------------------------------
MODEL_VERSION_FALLBACK = "modelo_base"  # usado se o JSON do modelo nao trouxer a versao
LOGGER_NAME = "credito"
# Regras de alerta (fonte unica: credito.alerts). Os nomes viram o rotulo `rule` no Prometheus.
ALERT_DRIFT_HIGH = "drift_alto"
ALERT_AUC_DROP = "queda_auc"
ALERT_CONTRACT_BLOCK = "lote_bloqueado"
ALERT_RULES = [ALERT_DRIFT_HIGH, ALERT_AUC_DROP, ALERT_CONTRACT_BLOCK]
ALERT_MIN_HIGH_PSI_FEATURES = 2  # variaveis com PSI alto para disparar `drift_alto`
ALERT_CONTRACT_WINDOW = 10  # `lote_bloqueado` fica ativo se algum dos ultimos N lotes foi bloqueado
# Janela do monitor: poucas linhas dao PSI/KS ruidosos; o minimo evita alarme falso no inicio.
MONITOR_WINDOW_ROWS = 2000
MONITOR_MIN_ROWS = 500
MONITOR_MIN_LABELED_ROWS = 500

# --- API de scoring (Bloco 4b) --------------------------------------------------------------
API_MAX_ROWS = 5000  # linhas por requisicao (/predict e /labels)
API_MAX_BODY_BYTES = 5_000_000  # recusa corpos maiores ja pelo Content-Length
ENV_LOG_LEVEL = "CREDITO_LOG_LEVEL"
ENV_EVAL_INTERVAL = "CREDITO_EVAL_INTERVAL_SECONDS"  # 0 = so avalia sob demanda
