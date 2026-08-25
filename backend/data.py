"""
Dataset loading and black-box model training.

Uses a local CSV if present at backend/data/german_credit.csv (e.g. the real
UCI "Statlog (German Credit Data)" set, columns: 20 features + a `risk`
column with values good/bad). Otherwise falls back to a synthetic dataset
generated with the same schema and a plausible good/bad signal, so the app
runs fully offline out of the box.
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
CSV_PATH = os.path.join(DATA_DIR, "german_credit.csv")
CACHE_PATH = os.path.join(CACHE_DIR, "bundle.pkl")

NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CATEGORY_LEVELS = {
    "checking_status": ["<0", "0<=X<200", ">=200", "no_checking"],
    "credit_history": [
        "no_credits",
        "all_paid",
        "existing_paid",
        "delayed_previously",
        "critical_other_existing",
    ],
    "purpose": [
        "radio_tv",
        "education",
        "furniture_equipment",
        "new_car",
        "used_car",
        "business",
        "domestic_appliance",
        "repairs",
        "retraining",
    ],
    "savings_status": ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no_savings"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
    "personal_status": [
        "male_single",
        "male_married_widowed",
        "female_div_dep_mar",
        "male_div_sep",
    ],
    "other_parties": ["none", "co_applicant", "guarantor"],
    "property_magnitude": ["real_estate", "life_insurance", "car", "no_property"],
    "other_payment_plans": ["bank", "stores", "none"],
    "housing": ["rent", "own", "for_free"],
    "job": ["unskilled", "skilled", "high_qualif_self_emp_mgmt", "unemployed_nonres"],
    "own_telephone": ["yes", "none"],
    "foreign_worker": ["yes", "no"],
}


def _synthesize(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame()

    df["duration_months"] = rng.integers(4, 73, n)
    df["credit_amount"] = rng.gamma(shape=3.0, scale=1200, size=n).round(0) + 250
    df["installment_rate"] = rng.integers(1, 5, n)
    df["residence_since"] = rng.integers(1, 5, n)
    df["age"] = rng.integers(19, 76, n)
    df["existing_credits"] = rng.integers(1, 5, n)
    df["num_dependents"] = rng.integers(1, 3, n)

    for feat in CATEGORICAL_FEATURES:
        levels = CATEGORY_LEVELS[feat]
        probs = rng.dirichlet(np.ones(len(levels)) * 3)
        df[feat] = rng.choice(levels, size=n, p=probs)

    # latent risk score: worse checking/history/savings, higher amount &
    # duration, younger age -> higher chance of "bad" credit risk.
    score = np.zeros(n)
    score += (df["checking_status"] == "<0").astype(float) * 1.4
    score += (df["checking_status"] == "no_checking").astype(float) * -0.9
    score += (df["credit_history"] == "critical_other_existing").astype(float) * -0.8
    score += (df["credit_history"] == "delayed_previously").astype(float) * 0.9
    score += (df["savings_status"] == "<100").astype(float) * 0.8
    score += (df["savings_status"] == "no_savings").astype(float) * -0.6
    score += (df["employment"] == "unemployed").astype(float) * 1.0
    score += (df["other_payment_plans"] != "none").astype(float) * 0.5
    score += (df["credit_amount"] - df["credit_amount"].mean()) / df["credit_amount"].std() * 0.55
    score += (df["duration_months"] - df["duration_months"].mean()) / df["duration_months"].std() * 0.5
    score += -(df["age"] - df["age"].mean()) / df["age"].std() * 0.35
    score += rng.normal(0, 1.0, n)

    threshold = np.quantile(score, 0.7)
    df["risk"] = np.where(score > threshold, "bad", "good")

    return df


def load_raw_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        missing = [c for c in ALL_FEATURES + ["risk"] if c not in df.columns]
        if missing:
            raise ValueError(f"german_credit.csv missing columns: {missing}")
        return df
    df = _synthesize()
    df.to_csv(CSV_PATH, index=False)
    return df


def encode(df):
    """One-hot encode categoricals; keep numeric as-is. Returns X_encoded, feature_names."""
    X = pd.get_dummies(df[ALL_FEATURES], columns=CATEGORICAL_FEATURES)
    return X


class DataBundle:
    def __init__(self):
        self.df = None
        self.X = None
        self.y = None
        self.feature_names = None
        self.model = None
        self.accuracy = None
        self.X_train_idx = None
        self.X_test_idx = None
        self.feature_ranges = None

    def to_cache(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(CACHE_PATH, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def from_cache():
        if os.path.exists(CACHE_PATH):
            with open(CACHE_PATH, "rb") as f:
                return pickle.load(f)
        return None


def build_bundle(force=False):
    if not force:
        cached = DataBundle.from_cache()
        if cached is not None:
            return cached

    df = load_raw_dataset()
    X = encode(df)
    y = (df["risk"] == "bad").astype(int).values

    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx, test_size=0.3, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    model.fit(X.iloc[idx_train], y[idx_train])
    accuracy = model.score(X.iloc[idx_test], y[idx_test])

    feature_ranges = {}
    for feat in NUMERIC_FEATURES:
        feature_ranges[feat] = {
            "min": float(df[feat].min()),
            "max": float(df[feat].max()),
            "std": float(df[feat].std()),
            "type": "numeric",
        }
    for feat in CATEGORICAL_FEATURES:
        feature_ranges[feat] = {
            "levels": sorted(df[feat].unique().tolist()),
            "type": "categorical",
        }

    bundle = DataBundle()
    bundle.df = df
    bundle.X = X
    bundle.y = y
    bundle.feature_names = list(X.columns)
    bundle.model = model
    bundle.accuracy = accuracy
    bundle.X_train_idx = idx_train
    bundle.X_test_idx = idx_test
    bundle.feature_ranges = feature_ranges
    bundle.to_cache()
    return bundle
