from pathlib import Path
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_PATH = Path("data/telco_churn.csv")

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
TARGET_COL = "Churn"
ID_COL = "customerID"


def fetch_data(path: Path = DATA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading dataset to {path}...")
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def load_and_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    fetch_data(path)
    df = pd.read_csv(path)

    # Blank strings in TotalCharges become NaN (imputed later inside Pipeline)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    df[TARGET_COL] = (df[TARGET_COL].str.strip().str.lower() == "yes").astype(int)

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    return df


def split_data(df: pd.DataFrame, random_state: int = 42):
    """Stratified 70% train / 15% val / 15% test split before any preprocessing."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessor. Must be fitted strictly on X_train."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


if __name__ == "__main__":
    df = load_and_clean()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    print(f"Total rows: {len(df)} | Churn rate: {df[TARGET_COL].mean():.4f}")
    print(
        f"Train: {len(X_train)} ({y_train.mean():.4f}) | "
        f"Val: {len(X_val)} ({y_val.mean():.4f}) | "
        f"Test: {len(X_test)} ({y_test.mean():.4f})"
    )
