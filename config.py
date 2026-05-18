#Пути к файлам моделей и данных
MODEL_SENT      = "sentiment_model.joblib"
MODEL_SENT_BDS  = "sentiment_twit_model.joblib"
MODEL_SENT_NB   = "sentiment_nb.joblib"
MODEL_SENT_SVC  = "sentiment_svc_calibrated.joblib"
MODEL_SENT_FT   = "sentiment_fasttext.bin"
MODEL_TOPIC     = "topic_model_bert.pt"

HISTORY_FILE     = "history.csv"
CORRECTIONS_FILE = "corrections.csv"

C_BG       = "#0f1117"
C_SURFACE  = "#1a1d27"
C_SURFACE2 = "#22263a"
C_BORDER   = "#2e3250"
C_TEXT     = "#e8eaf6"
C_MUTED    = "#6b7280"
C_ACCENT   = "#6c63ff"
C_POS      = "#22c55e"
C_NEU      = "#60a5fa"
C_NEG      = "#f87171"
C_WARN     = "#fbbf24"
C_SPAM     = "#9ca3af"

#Метки тональности
SENTIMENT_MAP   = {0: "нейтральная", 1: "позитивная", 2: "негативная"}
SENTIMENT_EMOJI = {0: ":/", 1: ":)", 2: ">:("}
SENTIMENT_COLOR = {
    "нейтральная": C_NEU,
    "позитивная":  C_POS,
    "негативная":  C_NEG,
    "спам":        C_SPAM,
}

SENT_OPTIONS = ["позитивная", "нейтральная", "негативная", "спам"]

TOPIC_OPTIONS = [
    "техническая проблема",
    "проблема с приложением",
    "сервис недоступен",
    "финансовый вопрос",
    "акция не работает",
    "вопрос по тарифу",
    "жалоба",
    "благодарность",
    "спам",
    "другое",
]

MODEL_OPTIONS = [
    "Ансамбль",
    "TF-IDF  базовая",
    "TF-IDF + POS",
    "Naive Bayes",
    "FastText",
    "LinearSVC + TF-IDF",
]
MODEL_KEYS = {
    "Ансамбль":          "ENS",
    "TF-IDF  базовая":   "BDS",
    "TF-IDF + POS":      "old",
    "Naive Bayes":       "NB",
    "FastText":          "FT",
    "LinearSVC + TF-IDF": "SVC",
}

# ---------- RuBERT ----------
RUBERT_NAME = "cointegrated/rubert-tiny2"
RUBERT_MAX_LEN = 128
