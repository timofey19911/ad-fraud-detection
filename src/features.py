from __future__ import annotations

import hashlib
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import load_raw_data

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "country",
]

SCAM_KEYWORDS = [
    "work from home",
    "data entry",
    "no experience",
    "earn ",
    "weekly",
    "immediate start",
    "urgent",
    "click",
    "part time",
    "cash",
    "apply now",
    "administrative assistant",
]


def make_employer_group(df: pd.DataFrame) -> np.ndarray:
    """Группируем объявления по профилю компании (или заголовку, если профиль пуст),
    чтобы одна и та же кампания не попадала одновременно в train и val/test."""
    profile = df["company_profile"].fillna("").str.strip().str.lower()
    fallback = df["title"].fillna("").str.strip().str.lower() + "_" + df["location"].fillna("").str.lower()
    raw_key = np.where(profile.str.len() > 20, profile, fallback)
    return np.array([hashlib.md5(k.encode("utf-8")).hexdigest()[:12] for k in raw_key])


def parse_salary(series: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = series.fillna("")
    parts = s.str.extract(r"^(\d+)-(\d+)$")
    sal_min = pd.to_numeric(parts[0], errors="coerce").to_numpy(dtype=np.float32)
    sal_max = pd.to_numeric(parts[1], errors="coerce").to_numpy(dtype=np.float32)
    invalid = ((sal_max < sal_min) | (sal_max > 1_000_000)).astype(np.float32)
    sal_min = np.where(invalid == 1, np.nan, sal_min)
    sal_max = np.where(invalid == 1, np.nan, sal_max)
    return sal_min, sal_max, invalid


def build_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # 1. Бинарные флаги из данных и индикаторы пропусков
    for col in ["telecommuting", "has_company_logo", "has_questions"]:
        out[col] = df[col].astype(np.float32)

    missing_cols = [
        "department",
        "salary_range",
        "company_profile",
        "requirements",
        "benefits",
        "employment_type",
        "industry",
    ]
    for col in missing_cols:
        out[f"is_missing_{col}"] = df[col].isna().astype(np.float32)

    out["completeness_score"] = 1.0 - out[[f"is_missing_{c}" for c in missing_cols]].mean(axis=1)
    out["no_logo_and_no_profile"] = (
        (out["has_company_logo"] == 0) & (out["is_missing_company_profile"] == 1)
    ).astype(np.float32)

    # 2. Зарплатная вилка
    sal_min, sal_max, sal_invalid = parse_salary(df["salary_range"])
    out["salary_min_log"] = np.log1p(np.maximum(sal_min, 0))
    out["salary_max_log"] = np.log1p(np.maximum(sal_max, 0))
    out["salary_spread_ratio"] = (sal_max - sal_min) / (sal_min + 1.0)
    out["salary_invalid"] = sal_invalid

    # 3. Структурные текстовые фичи и антифрод-паттерны
    for col in ["title", "company_profile", "description", "requirements", "benefits"]:
        txt = df[col].fillna("")
        out[f"{col}_char_len"] = txt.str.len().astype(np.float32)
        out[f"{col}_word_cnt"] = txt.str.split().str.len().astype(np.float32)

    full_text = (
        df["title"].fillna("")
        + " "
        + df["company_profile"].fillna("")
        + " "
        + df["description"].fillna("")
        + " "
        + df["requirements"].fillna("")
    )
    char_len_safe = full_text.str.len().clip(lower=1)

    out["caps_count"] = full_text.apply(lambda s: sum(1 for ch in s if ch.isupper())).astype(np.float32)
    out["caps_ratio"] = out["caps_count"] / char_len_safe
    out["excl_count"] = full_text.str.count(r"!").astype(np.float32)
    out["dollar_count"] = full_text.str.count(r"\$").astype(np.float32)
    out["digit_ratio"] = full_text.str.count(r"\d") / char_len_safe
    out["url_tag_count"] = full_text.str.count(r"#URL_|http|www\.").astype(np.float32)
    out["contact_tag_count"] = full_text.str.count(r"#EMAIL_|#PHONE_|@").astype(np.float32)

    lower_text = full_text.str.lower()
    out["scam_keyword_hits"] = sum(
        lower_text.str.contains(re.escape(kw), regex=True).astype(np.float32) for kw in SCAM_KEYWORDS
    )
    out["desc_to_profile_len_ratio"] = (out["description_char_len"] + 1.0) / (
        out["company_profile_char_len"] + 1.0
    )

    # 4. Категории и страна
    loc_parts = df["location"].fillna("MISSING").str.split(",")
    country = loc_parts.str[0].str.strip().replace("", "MISSING")
    top_countries = country.value_counts().head(15).index
    out["country"] = country.where(country.isin(top_countries), "OTHER").astype(str)

    for col in ["employment_type", "required_experience", "required_education", "industry", "function"]:
        out[col] = df[col].fillna("MISSING").astype(str)

    return out


def prepare_train_holdout_split(
    df: pd.DataFrame | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    if df is None:
        df = load_raw_data()

    X_tab = build_tabular_features(df)
    for col in TEXT_COLS:
        X_tab[f"raw_{col}"] = df[col].fillna("").astype(str)

    y = df["fraudulent"].to_numpy(dtype=np.int32)
    groups = make_employer_group(df)

    # 80% Train / 20% Holdout Test без пересечения кампаний работодателей
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X_tab, y, groups=groups))

    return (
        X_tab.iloc[train_idx].reset_index(drop=True),
        X_tab.iloc[test_idx].reset_index(drop=True),
        y[train_idx],
        y[test_idx],
        groups[train_idx],
    )


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, grp_tr = prepare_train_holdout_split()
    tab_cols = [c for c in X_tr.columns if not c.startswith("raw_")]
    print(f"Train shape: {X_tr.shape[0]} | Fraud: {y_tr.sum()} ({y_tr.mean()*100:.2f}%) | Unique groups: {len(np.unique(grp_tr))}")
    print(f"Test  shape: {X_te.shape[0]} | Fraud: {y_te.sum()} ({y_te.mean()*100:.2f}%)")
    print(f"Табличных и структурных фичей: {len(tab_cols)} + 5 сырых текстовых полей для OOF NLP")
