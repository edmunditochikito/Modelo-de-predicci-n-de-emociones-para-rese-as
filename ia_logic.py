import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils import resample

# ====== Rutas base ======
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
BALANCED_TRAIN_CSV = DATA_DIR / "train_balanced.csv"

VECTORIZER_FILE = MODEL_DIR / "vectorizer_balanced.joblib"
MODEL_FILE = MODEL_DIR / "model_balanced.joblib"

TEXT_COL = "text"
LABEL_COL = "label"
TARGET_PER_CLASS = 15000


# ====== Helpers generales ======
def clean_text(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s).lower().strip()
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def load_csv_safely(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, engine="python", encoding="utf-8")


def get_label_distribution(df: pd.DataFrame, col: str = LABEL_COL) -> str:
    vc = df[col].value_counts().sort_index()
    lines = [f"{int(k)}: {int(v)}" for k, v in vc.items()]
    return "\n".join(lines)


def balance_mixed(df: pd.DataFrame,
                  label_col: str = LABEL_COL,
                  target_per_class: int = TARGET_PER_CLASS) -> pd.DataFrame:
    parts = []
    labels = sorted(df[label_col].unique())
    for lbl in labels:
        subset = df[df[label_col] == lbl]
        if len(subset) > target_per_class:
            subset = resample(subset, replace=False, n_samples=target_per_class, random_state=42)
        else:
            subset = resample(subset, replace=True, n_samples=target_per_class, random_state=42)
        parts.append(subset)
    balanced = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    return balanced


# ====== Lógica de entrenamiento ======
def generate_balanced_train() -> None:
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"No existe {TRAIN_CSV}")

    df_train = load_csv_safely(TRAIN_CSV)

    if TEXT_COL not in df_train.columns or LABEL_COL not in df_train.columns:
        raise ValueError(
            f"El CSV debe tener columnas '{TEXT_COL}' y '{LABEL_COL}'. "
            f"Columnas encontradas: {df_train.columns.tolist()}"
        )

    df_train[TEXT_COL] = df_train[TEXT_COL].astype(str).apply(clean_text)
    df_train[LABEL_COL] = df_train[LABEL_COL].astype(int)

    balanced = balance_mixed(df_train, LABEL_COL, TARGET_PER_CLASS)
    balanced.to_csv(BALANCED_TRAIN_CSV, index=False)


def train_model() -> str:
    if not BALANCED_TRAIN_CSV.exists():
        raise RuntimeError("No existe train_balanced.csv. Ejecuta primero el balanceo.")
    if not TEST_CSV.exists():
        raise RuntimeError("No existe test.csv. Sube primero el dataset de test.")

    train_df = load_csv_safely(BALANCED_TRAIN_CSV)
    test_df = load_csv_safely(TEST_CSV)

    train_df[TEXT_COL] = train_df[TEXT_COL].astype(str).apply(clean_text)
    test_df[TEXT_COL] = test_df[TEXT_COL].astype(str).apply(clean_text)
    train_df[LABEL_COL] = train_df[LABEL_COL].astype(int)
    test_df[LABEL_COL] = test_df[LABEL_COL].astype(int)

    X_train = train_df[TEXT_COL].tolist()
    y_train = train_df[LABEL_COL].tolist()

    X_test = test_df[TEXT_COL].tolist()
    y_test = test_df[LABEL_COL].tolist()

    tfidf = TfidfVectorizer(
        max_features=50000,      # antes 20000
        ngram_range=(1, 2),
        min_df=2,                # capturas un poco más del vocabulario
        sublinear_tf=True,
    )


    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,        
        max_iter=200,      
        tol=1e-4,           
        class_weight="balanced",  # opcional, puedes probar con y sin
        random_state=42,
        n_jobs=-1,
    )

    clf.fit(Xtr, y_train)

    preds = clf.predict(Xte)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, digits=4)
    cm = confusion_matrix(y_test, preds)

    joblib.dump(tfidf, VECTORIZER_FILE)
    joblib.dump(clf, MODEL_FILE)

    metrics_text = (
        f"Accuracy: {acc:.4f}\n\n"
        f"Reporte de clasificación:\n{report}\n"
        f"Matriz de confusión:\n{cm}"
    )

    return metrics_text


def load_model_and_vectorizer():
    if not MODEL_FILE.exists() or not VECTORIZER_FILE.exists():
        raise RuntimeError("No se encontró modelo ni vectorizador. Entrena primero.")
    clf = joblib.load(MODEL_FILE)
    vect = joblib.load(VECTORIZER_FILE)
    return clf, vect


def predict_text(text: str) -> int:
    clf, vect = load_model_and_vectorizer()
    text_clean = clean_text(text)
    X = vect.transform([text_clean])
    pred = clf.predict(X)[0]
    return int(pred)
