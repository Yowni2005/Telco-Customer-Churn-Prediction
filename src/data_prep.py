"""Corpus preparation: loading, cleaning, feature engineering and preprocessing."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import DATA_PATH, PROTECTED, RANDOM_STATE, TARGET, TEST_SIZE

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies"]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types, missing values and duplicates."""
    df = df.copy()
    # TotalCharges is stored as text; 11 rows are blank spaces (all tenure == 0,
    # i.e. brand-new customers who have not been billed yet) -> structurally 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df = df.drop_duplicates(subset="customerID")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # "No internet service"/"No phone service" duplicate information already held in
    # InternetService/PhoneService, so collapse them to "No" to cut redundant dummies.
    for c in ADDON_COLS:
        df[c] = df[c].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Domain-driven features derived from the EDA findings."""
    df = df.copy()
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1) + \
        (df["InternetService"] != "No").astype(int)
    df["NoProtectionAddons"] = ((df["OnlineSecurity"] == "No") & (df["TechSupport"] == "No")
                                & (df["InternetService"] != "No")).astype(int)
    df["AutoPay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    df["LogTotalCharges"] = np.log1p(df["TotalCharges"])
    return df.drop(columns=["TotalCharges"])  # replaced by its log (heavy right skew)


def charge_increase(df: pd.DataFrame) -> pd.Series:
    """Candidate feature (current bill minus average historical bill). Trialled in
    the EDA but rejected: Pearson r with churn = 0.002, so it adds only noise."""
    avg = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].replace(0, 1),
                   df["MonthlyCharges"])
    return df["MonthlyCharges"] - avg


def get_xy(df: pd.DataFrame):
    groups = df[PROTECTED].copy()
    X = df.drop(columns=[TARGET, "customerID"] + PROTECTED)
    return X, df[TARGET], groups


def split(X, y, groups):
    return train_test_split(X, y, groups, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


def column_split(X: pd.DataFrame):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return num, cat


def build_encoder(X: pd.DataFrame, scale: bool = True) -> ColumnTransformer:
    """Stage 1: z-score numerics (needed by KNN distances and LR optimisation, harmless
    for RF) and ordinal-encode categoricals. Output columns = [numerics | categoricals].
    Ordinal codes (not dummies) let SMOTENC sample valid categories in stage 2."""
    num, cat = column_split(X)
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
    ])


def build_onehot(X: pd.DataFrame) -> ColumnTransformer:
    """Stage 2 (after optional SMOTENC): expand ordinal codes into one-hot dummies."""
    num, cat = column_split(X)
    n = len(num)
    return ColumnTransformer([
        ("num", "passthrough", list(range(n))),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                              sparse_output=False), list(range(n, n + len(cat)))),
    ])


def feature_names(pipe, X: pd.DataFrame):
    """Readable names of the final model inputs of a fitted pipeline (e.g. Contract_Two year)."""
    num, cat = column_split(X)
    labels = pipe.named_steps["encode"].named_transformers_["cat"].categories_
    ohe = pipe.named_steps["onehot"].named_transformers_["cat"]
    names = list(num)
    for i, col in enumerate(cat):
        drop = None if ohe.drop_idx_ is None else ohe.drop_idx_[i]
        for j, code in enumerate(ohe.categories_[i]):
            if drop is None or j != drop:
                names.append(f"{col}_{labels[i][int(code)]}")
    return names


def prepare():
    df = engineer(clean(load_raw()))
    X, y, groups = get_xy(df)
    return df, X, y, groups
