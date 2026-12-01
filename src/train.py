from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from catboost import CatBoostClassifier, Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion

from src.features import CAT_COLS, TEXT_COLS, prepare_train_holdout_split
from src.metrics import FALSE_BAN_COST, FRAUD_MISS_COST, compute_metrics, net_savings_at_threshold

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
RAW_TEXT_COLS = [f"raw_{c}" for c in TEXT_COLS]


def build_tfidf_union(max_word_features: int = 8000, max_char_features: int = 8000) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_word_features,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_char_features,
                    min_df=5,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def combine_text_fields(df: pd.DataFrame) -> pd.Series:
    return (
        df["raw_title"]
        + " [SEP] "
        + df["raw_company_profile"]
        + " [SEP] "
        + df["raw_description"]
        + " [SEP] "
        + df["raw_requirements"]
        + " [SEP] "
        + df["raw_benefits"]
    )


def generate_oof_nlp_features(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Генерирует Out-of-Fold вероятности фрода по каждому текстовому полю отдельно
    + объединенный Text-Only TF-IDF + LogisticRegression бейзлайн строго без утечек.
    """
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    nlp_fields = ["raw_title", "raw_company_profile", "raw_description", "raw_requirements"]

    oof_nlp = pd.DataFrame(index=X_train.index)
    test_nlp = pd.DataFrame(index=X_test.index)

    for col in nlp_fields:
        oof_col = np.zeros(len(X_train), dtype=np.float32)
        test_col = np.zeros(len(X_test), dtype=np.float32)

        for tr_idx, va_idx in cv.split(X_train, y_train, groups=groups):
            vec = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                min_df=3,
                sublinear_tf=True,
            )
            X_tr_vec = vec.fit_transform(X_train[col].iloc[tr_idx])
            X_va_vec = vec.transform(X_train[col].iloc[va_idx])
            X_te_vec = vec.transform(X_test[col])

            clf = LogisticRegression(C=2.0, max_iter=1000, random_state=RANDOM_STATE)
            clf.fit(X_tr_vec, y_train[tr_idx])

            oof_col[va_idx] = clf.predict_proba(X_va_vec)[:, 1]
            test_col += clf.predict_proba(X_te_vec)[:, 1] / N_SPLITS

        oof_nlp[f"oof_nlp_{col}"] = oof_col
        test_nlp[f"oof_nlp_{col}"] = test_col

    # Полный Text-Only TF-IDF (word + char n-grams) бейзлайн
    full_tr_text = combine_text_fields(X_train)
    full_te_text = combine_text_fields(X_test)

    text_oof = np.zeros(len(X_train), dtype=np.float64)
    text_test = np.zeros(len(X_test), dtype=np.float64)

    for tr_idx, va_idx in cv.split(X_train, y_train, groups=groups):
        union = build_tfidf_union(max_word_features=8000, max_char_features=8000)
        X_tr_u = union.fit_transform(full_tr_text.iloc[tr_idx])
        X_va_u = union.transform(full_tr_text.iloc[va_idx])
        X_te_u = union.transform(full_te_text)

        clf = LogisticRegression(C=2.0, max_iter=1000, random_state=RANDOM_STATE)
        clf.fit(X_tr_u, y_train[tr_idx])

        text_oof[va_idx] = clf.predict_proba(X_va_u)[:, 1]
        text_test += clf.predict_proba(X_te_u)[:, 1] / N_SPLITS

    oof_nlp["oof_nlp_full_text"] = text_oof.astype(np.float32)
    test_nlp["oof_nlp_full_text"] = text_test.astype(np.float32)

    return oof_nlp, test_nlp, text_oof, text_test


def train_catboost_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, CatBoostClassifier]:
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X_train), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    first_model = None

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train, groups=groups)):
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=1500,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=8.0,
            random_seed=RANDOM_STATE + fold,
            verbose=False,
        )
        model.fit(
            X_train.iloc[tr_idx],
            y_train[tr_idx],
            cat_features=cat_cols,
            eval_set=(X_train.iloc[va_idx], y_train[va_idx]),
            early_stopping_rounds=80,
            verbose=False,
        )
        oof[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / N_SPLITS
        if fold == 0:
            first_model = model

    return oof, test_preds, first_model


def train_lightgbm_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X_train), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train, groups=groups)):
        X_tr = X_train.iloc[tr_idx].copy()
        X_va = X_train.iloc[va_idx].copy()
        X_te = X_test.copy()

        for col in cat_cols:
            cats = pd.Index(X_tr[col].astype(str).unique()).union(pd.Index(["__other__"]))
            for frame in (X_tr, X_va, X_te):
                s = frame[col].astype(str)
                s = s.where(s.isin(cats), "__other__")
                frame[col] = pd.Categorical(s, categories=cats)

        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1500,
            learning_rate=0.025,
            max_depth=5,
            num_leaves=20,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=RANDOM_STATE + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_train[tr_idx],
            eval_set=[(X_va, y_train[va_idx])],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        oof[va_idx] = model.predict_proba(X_va)[:, 1]
        test_preds += model.predict_proba(X_te)[:, 1] / N_SPLITS

    return oof, test_preds


def save_pr_roc_plot(y_test: np.ndarray, test_preds_map: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    base_rate = y_test.mean()
    axes[0].axhline(base_rate, color="gray", linestyle="--", label=f"Baseline ({base_rate:.4f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random (0.50)")

    for name, preds in test_preds_map.items():
        prec, rec, _ = precision_recall_curve(y_test, preds)
        fpr, tpr, _ = roc_curve(y_test, preds)
        m = compute_metrics(y_test, preds)
        axes[0].plot(rec, prec, lw=2, label=f"{name} (PR-AUC={m['pr_auc']:.4f})")
        axes[1].plot(fpr, tpr, lw=2, label=f"{name} (ROC-AUC={m['roc_auc']:.4f})")

    axes[0].set_title("Precision-Recall Curve (Holdout Group Test)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("ROC Curve (Holdout Group Test)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "02_pr_roc_curves.png", dpi=150)
    plt.close()


def save_savings_plot(
    y_test: np.ndarray,
    best_name: str,
    best_preds: np.ndarray,
    cv_thr: float,
) -> None:
    thrs = np.linspace(0.05, 0.95, 181)
    savs = [net_savings_at_threshold(y_test, best_preds, float(t))[0] for t in thrs]
    cv_sav, cv_share = net_savings_at_threshold(y_test, best_preds, cv_thr)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thrs, savs, lw=2.2, color="#1f77b4", label="Holdout Test Net Savings")
    ax.axhline(0, color="black", linestyle=":", alpha=0.6)
    ax.axvline(
        cv_thr,
        color="#d62728",
        linestyle="--",
        lw=2,
        label=f"CV-selected thr={cv_thr:.2f} | Net Savings=+{cv_sav:,.0f} ({cv_share*100:.1f}% blocked)",
    )
    ax.set_title(f"Anti-Fraud Net Savings vs Auto-Block Threshold ({best_name})")
    ax.set_xlabel("Auto-Block Probability Threshold")
    ax.set_ylabel("Net Savings (units)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "04_fraud_savings.png", dpi=150)
    plt.close()


def save_shap_plot(model: CatBoostClassifier, X_test_multi: pd.DataFrame) -> None:
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(
        len(X_test_multi), size=min(2000, len(X_test_multi)), replace=False
    )
    X_sample = X_test_multi.iloc[sample_idx].copy()
    pool = Pool(X_sample, cat_features=CAT_COLS)
    shap_vals = model.get_feature_importance(pool, type="ShapValues")[:, :-1]

    X_disp = X_sample.copy()
    for col in CAT_COLS:
        X_disp[col] = pd.Categorical(X_disp[col].astype(str)).codes

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_disp, max_display=15, show=False)
    plt.title("Top-15 Multimodal Feature Impact on Ad Fraud (CatBoost SHAP)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "03_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


def run_error_analysis(
    X_test_raw: pd.DataFrame,
    y_test: np.ndarray,
    preds: np.ndarray,
    threshold: float,
) -> None:
    df_err = pd.DataFrame(
        {
            "y_true": y_test,
            "y_pred_prob": np.round(preds, 4),
            "title": X_test_raw["raw_title"],
            "industry": X_test_raw["industry"],
            "has_logo": X_test_raw["has_company_logo"].astype(int),
            "profile_len": X_test_raw["company_profile_char_len"].astype(int),
            "nlp_score": np.round(X_test_raw["oof_nlp_full_text"], 4),
        }
    )

    fp = df_err[(df_err["y_true"] == 0) & (df_err["y_pred_prob"] >= threshold)].sort_values(
        "y_pred_prob", ascending=False
    )
    fn = df_err[(df_err["y_true"] == 1) & (df_err["y_pred_prob"] < threshold)].sort_values(
        "y_pred_prob", ascending=True
    )

    fp.head(15).to_csv(ARTIFACTS_DIR / "error_analysis_fp.csv", index=False)
    fn.head(15).to_csv(ARTIFACTS_DIR / "error_analysis_fn.csv", index=False)

    print("\n=== Error Analysis (Holdout Test) ===")
    print(f"Всего False Positives (ошибочных банов): {len(fp)} | False Negatives (пропущено фрода): {len(fn)}")
    if len(fp) > 0:
        print("\nТоп-3 False Positives (честные объявления с высоким скором):")
        print(fp[["y_pred_prob", "title", "industry", "has_logo", "profile_len", "nlp_score"]].head(3).to_string(index=False))
    if len(fn) > 0:
        print("\nТоп-3 False Negatives (пропущенный фрод с низким скором):")
        print(fn[["y_pred_prob", "title", "industry", "has_logo", "profile_len", "nlp_score"]].head(3).to_string(index=False))


def main() -> None:
    print("1/6 Загрузка данных и групповой сплит (без пересечения работодателей)...")
    X_tr_raw, X_te_raw, y_train, y_test, groups = prepare_train_holdout_split()
    tab_cols = [c for c in X_tr_raw.columns if c not in RAW_TEXT_COLS]

    print("2/6 Генерация Out-of-Fold NLP-признаков (word + char n-grams по полям)...")
    oof_nlp, test_nlp, text_oof, text_test = generate_oof_nlp_features(
        X_tr_raw, y_train, groups, X_te_raw
    )

    X_tr_tab = X_tr_raw[tab_cols].copy()
    X_te_tab = X_te_raw[tab_cols].copy()

    X_tr_multi = pd.concat([X_tr_tab, oof_nlp], axis=1)
    X_te_multi = pd.concat([X_te_tab, test_nlp], axis=1)

    print("3/6 Обучение Tabular-Only CatBoost...")
    tab_cb_oof, tab_cb_test, _ = train_catboost_cv(X_tr_tab, y_train, groups, X_te_tab, CAT_COLS)

    print("4/6 Обучение Multimodal LightGBM (Таблицы + OOF NLP)...")
    mm_lgb_oof, mm_lgb_test = train_lightgbm_cv(X_tr_multi, y_train, groups, X_te_multi, CAT_COLS)

    print("5/6 Обучение Multimodal CatBoost (Таблицы + OOF NLP) и ансамбля...")
    mm_cb_oof, mm_cb_test, mm_cb_model = train_catboost_cv(
        X_tr_multi, y_train, groups, X_te_multi, CAT_COLS
    )

    blend_oof = 0.55 * mm_cb_oof + 0.30 * mm_lgb_oof + 0.15 * text_oof
    blend_test = 0.55 * mm_cb_test + 0.30 * mm_lgb_test + 0.15 * text_test

    results_oof = {
        "Text_TFIDF_LogReg": text_oof,
        "Tabular_CatBoost": tab_cb_oof,
        "Multimodal_LightGBM": mm_lgb_oof,
        "Multimodal_CatBoost": mm_cb_oof,
        "Multimodal_Blend": blend_oof,
    }
    results_test = {
        "Text_TFIDF_LogReg": text_test,
        "Tabular_CatBoost": tab_cb_test,
        "Multimodal_LightGBM": mm_lgb_test,
        "Multimodal_CatBoost": mm_cb_test,
        "Multimodal_Blend": blend_test,
    }

    rows = []
    cv_thresholds: dict[str, float] = {}
    for name in results_oof:
        cv_m = compute_metrics(y_train, results_oof[name])
        cv_thr = cv_m["threshold"]
        cv_thresholds[name] = cv_thr
        te_m = compute_metrics(y_test, results_test[name], threshold=cv_thr)
        rows.append(
            {
                "Model": name,
                "CV_PR_AUC": round(cv_m["pr_auc"], 4),
                "Test_PR_AUC": round(te_m["pr_auc"], 4),
                "Test_ROC_AUC": round(te_m["roc_auc"], 4),
                "Test_Brier": round(te_m["brier"], 5),
                "Rec@FPR1%": round(te_m["recall_at_fpr1"], 3),
                "Prec@5%": round(te_m["prec_at_5pct"], 3),
                "Rec@10%": round(te_m["recall_at_10pct"], 3),
                "Precision": round(te_m["precision"], 3),
                "Recall": round(te_m["recall"], 3),
                "CV_Thr": round(cv_thr, 2),
                "Net_Savings": round(te_m["net_savings"], 0),
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(ARTIFACTS_DIR / "metrics_summary.csv", index=False)

    print("\n=== Итоговое сравнение моделей (Holdout Group Test, порог выбран на CV) ===")
    print(summary_df.to_string(index=False))

    best_row = summary_df.sort_values("CV_PR_AUC", ascending=False).iloc[0]
    best_name = str(best_row["Model"])
    best_thr = cv_thresholds[best_name]

    print(f"\n6/6 Сохранение графиков и Error Analysis (лучшая модель по CV: {best_name})...")
    save_pr_roc_plot(y_test, results_test)
    save_savings_plot(y_test, best_name, results_test[best_name], best_thr)
    save_shap_plot(mm_cb_model, X_te_multi)

    X_te_with_nlp = pd.concat([X_te_raw, test_nlp], axis=1)
    run_error_analysis(X_te_with_nlp, y_test, results_test[best_name], best_thr)
    print(f"\nТеоретический порог Байеса (false_ban / (miss + ban)): {FALSE_BAN_COST / (FRAUD_MISS_COST + FALSE_BAN_COST):.3f}")
    print("Готово! Артефакты сохранены в artifacts/.")


if __name__ == "__main__":
    main()
