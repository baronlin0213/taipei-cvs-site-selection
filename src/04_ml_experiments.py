"""Step 04: Multi-model ML benchmark, OOF Market Gap Residuals, K-Means Li Clustering & MCDA."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "cleaned"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
WEB_DIR = PROJECT_ROOT / "outputs" / "web_ready"

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FEATURE_LABELS_MRT = {
    "log_daily_ridership": "日均人流(對數)",
    "avg_growth_rate_pct": "人流平均年增率(%)",
    "in_out_ratio": "進出站比",
    "exit_count": "出入口數量",
    "exit_spread_m": "出入口跨距(m)",
    "dist_to_taipei_main_m": "距台北車站(m)",
    "nearest_mrt_dist_m": "最近捷運站距(m)",
    "mrt_neighbors_1500m": "1.5km鄰近站數",
    "school_count_500m": "500m各級學校數",
    "bus_stop_count_500m": "500m公車站牌數",
    "log_est_rent_per_ping": "周邊店面租金(對數)",
    "rent_tx_count": "站點租賃交易量",
    "district_pop_density": "行政區人口密度",
    "district_core_15_64_ratio": "行政區核心人口比",
    "district_young_adult_ratio": "行政區青壯年比",
}

FEATURE_LABELS_LI = {
    "population": "里總人口數",
    "pop_density": "里人口密度",
    "area_km2": "里面積(km²)",
    "core_15_64_ratio": "核心消費比(15-64)",
    "young_adult_ratio": "青壯年比(20-39)",
    "senior_ratio": "高齡比(65+)",
    "mean_age": "平均年齡",
    "pop_500m": "500m周邊總人口",
    "core_pop_500m": "500m周邊核心人口",
    "school_count_500m": "500m各級學校數",
    "log_nearest_school_dist": "最近學校距(對數)",
    "bus_stop_count_500m": "500m公車站牌數",
    "log_nearest_bus_dist": "最近公車站距(對數)",
    "log_est_rent_per_ping": "估算店面租金(對數)",
    "rent_tx_count_800m": "800m租賃交易量",
    "log_nearest_mrt_dist": "最近捷運出口距(對數)",
    "mrt_exits_within_500m": "500m捷運出口數",
    "mrt_ridership_within_800m": "800m捷運日均人流",
    "log_mrt_idw": "捷運IDW可及性(對數)",
    "dist_to_taipei_main_m": "距台北車站(m)",
}

RENT_FEATURE_COLS = {"log_est_rent_per_ping", "rent_tx_count_800m"}
FEATURE_LABELS_LI_NO_RENT = {k: v for k, v in FEATURE_LABELS_LI.items() if k not in RENT_FEATURE_COLS}


def build_models(for_li_456: bool = False) -> dict[str, Pipeline | object]:
    if for_li_456:
        return {
            "LinearRegression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            "Ridge (α=10)": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
            "Lasso (α=0.5)": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.5, max_iter=5000))]),
            "RandomForest": RandomForestRegressor(
                n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42
            ),
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
            ),
            "HistGradientBoosting": HistGradientBoostingRegressor(
                max_iter=150, max_depth=5, min_samples_leaf=8, learning_rate=0.05, random_state=42
            ),
        }
    return {
        "LinearRegression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Ridge (α=10)": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
        "Lasso (α=0.5)": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.5, max_iter=5000))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=3, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150, max_depth=4, min_samples_leaf=5, learning_rate=0.05, random_state=42
        ),
    }


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1.0)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def run_regression_benchmark(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    label_map: dict[str, str],
    dataset_name: str,
    for_li_456: bool = False,
) -> dict:
    X = df[feature_cols].copy().fillna(df[feature_cols].median())
    y = df[target_col].values.astype(float)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models(for_li_456=for_li_456)
    results = []
    oof_preds_map = {}

    for name, est in models.items():
        scores = cross_validate(
            est,
            X,
            y,
            cv=cv,
            scoring={
                "r2": "r2",
                "neg_rmse": "neg_root_mean_squared_error",
                "neg_mae": "neg_mean_absolute_error",
            },
            return_train_score=False,
        )
        oof_pred = cross_val_predict(est, X, y, cv=cv)
        oof_preds_map[name] = oof_pred
        overall_oof_r2 = float(r2_score(y, oof_pred))
        overall_oof_rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
        overall_oof_mae = float(mean_absolute_error(y, oof_pred))
        mape = safe_mape(y, oof_pred)

        results.append(
            {
                "model": name,
                "r2_cv_mean": round(float(scores["test_r2"].mean()), 4),
                "r2_cv_std": round(float(scores["test_r2"].std()), 4),
                "rmse_cv_mean": round(float(-scores["test_neg_rmse"].mean()), 4),
                "rmse_cv_std": round(float(scores["test_neg_rmse"].std()), 4),
                "mae_cv_mean": round(float(-scores["test_neg_mae"].mean()), 4),
                "mae_cv_std": round(float(scores["test_neg_mae"].std()), 4),
                "oof_r2": round(overall_oof_r2, 4),
                "oof_rmse": round(overall_oof_rmse, 4),
                "oof_mae": round(overall_oof_mae, 4),
                "oof_mape_pct": round(mape, 2),
            }
        )

    results.sort(key=lambda r: r["rmse_cv_mean"])
    best_name = results[0]["model"]
    best_est = build_models(for_li_456=for_li_456)[best_name]
    best_oof = np.maximum(oof_preds_map[best_name], 0.0)

    # Honest out-of-fold residual: positive = predicted more stores than actual (potential market gap!)
    residuals = best_oof - y
    resid_std = float(np.std(residuals)) if np.std(residuals) > 0 else 1.0
    gap_zscore = residuals / resid_std

    # Fit best model on full dataset solely for permutation importance inspection
    best_est.fit(X, y)
    perm = permutation_importance(best_est, X, y, n_repeats=30, random_state=42, scoring="neg_root_mean_squared_error")
    imp_rows = []
    for i, col in enumerate(feature_cols):
        imp_rows.append(
            {
                "feature": col,
                "label": label_map.get(col, col),
                "importance_mean": round(float(perm.importances_mean[i]), 4),
                "importance_std": round(float(perm.importances_std[i]), 4),
            }
        )
    imp_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    return {
        "dataset": dataset_name,
        "n_samples": int(len(df)),
        "target": target_col,
        "best_model": best_name,
        "metrics": results,
        "feature_importance": imp_rows,
        "oof_predictions": best_oof.tolist(),
        "residuals": residuals.tolist(),
        "gap_zscore": gap_zscore.tolist(),
    }


def plot_07_ml_model_comparison(mrt_bench: dict) -> None:
    metrics = mrt_bench["metrics"]
    names = [m["model"] for m in metrics][::-1]
    r2_vals = [m["r2_cv_mean"] for m in metrics][::-1]
    r2_err = [m["r2_cv_std"] for m in metrics][::-1]
    rmse_vals = [m["rmse_cv_mean"] for m in metrics][::-1]
    rmse_err = [m["rmse_cv_std"] for m in metrics][::-1]

    best = mrt_bench["best_model"]
    colors = ["#d35400" if n == best else "#3498db" for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    ax = axes[0]
    ax.barh(names, rmse_vals, xerr=rmse_err, color=colors, capsize=4, edgecolor="white")
    for i, val in enumerate(rmse_vals):
        ax.text(val + rmse_err[i] + 0.15, i, f"{val:.2f}", va="center", ha="left", fontsize=9, fontweight="bold")
    ax.set_xlabel("5-Fold CV RMSE（家數誤差，越低越好）", fontsize=11)
    ax.set_title("各回歸模型 5-Fold 交叉驗證 RMSE 比較", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(v + e for v, e in zip(rmse_vals, rmse_err)) * 1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    ax2.barh(names, r2_vals, xerr=r2_err, color=colors, capsize=4, edgecolor="white")
    ax2.axvline(0, color="#2c3e50", linewidth=1)
    for i, val in enumerate(r2_vals):
        pos = val + r2_err[i] + 0.02 if val >= 0 else val - r2_err[i] - 0.02
        ha = "left" if val >= 0 else "right"
        ax2.text(pos, i, f"{val:.3f}", va="center", ha=ha, fontsize=9, fontweight="bold")
    ax2.set_xlabel("5-Fold CV R²（解釋力，越高越好）", fontsize=11)
    ax2.set_title("各回歸模型 5-Fold 交叉驗證 R² 比較", fontsize=13, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"捷運站 500m 超商數預測模型基準測試（n={mrt_bench['n_samples']}；橘色為最佳模型：{best}）",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_ml_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_08_feature_importance_and_residuals(mrt_df: pd.DataFrame, mrt_bench: dict) -> None:
    imp = mrt_bench["feature_importance"][::-1]
    labels = [r["label"] for r in imp]
    vals = [r["importance_mean"] for r in imp]
    errs = [r["importance_std"] for r in imp]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.2))

    # Left: Permutation importance
    ax = axes[0]
    ax.barh(labels, vals, xerr=errs, color="#16a085", capsize=3, edgecolor="white")
    ax.axvline(0, color="#2c3e50", linewidth=0.9)
    ax.set_xlabel("置換重要性（RMSE 增加量，越大越重要）", fontsize=10.5)
    ax.set_title(f"特徵重要性：{mrt_bench['best_model']}", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Top 10 positive (under-served) & top 5 negative (over-saturated) residuals
    tmp = mrt_df[["station_name", "cvs_count_500m"]].copy()
    tmp["pred"] = mrt_bench["oof_predictions"]
    tmp["residual"] = mrt_bench["residuals"]
    top_pos = tmp.sort_values("residual", ascending=False).head(8)
    top_neg = tmp.sort_values("residual", ascending=True).head(6)
    show = pd.concat([top_neg, top_pos]).sort_values("residual", ascending=True)

    ax2 = axes[1]
    bar_colors = ["#27ae60" if v >= 0 else "#c0392b" for v in show["residual"].values]
    ax2.barh(show["station_name"], show["residual"].values, color=bar_colors, edgecolor="white")
    ax2.axvline(0, color="#2c3e50", linewidth=1)
    min_r = float(show["residual"].min())
    max_r = float(show["residual"].max())
    span = max(max_r - min_r, 1.0)
    ax2.set_xlim(min_r - span * 0.16, max_r + span * 0.16)
    for i, val in enumerate(show["residual"].values):
        ha = "left" if val >= 0 else "right"
        offset = span * 0.015 if val >= 0 else -span * 0.015
        ax2.text(val + offset, i, f"{val:+.1f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("OOF 市場缺口殘差（模型預測 - 實際超商數）", fontsize=10.5)
    ax2.set_title("市場缺口識別：綠=潛力缺口 / 紅=相對飽和", fontsize=13, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_feature_importance_and_residuals.png", dpi=150)
    plt.close(fig)


def run_kmeans_clustering(li_demo: pd.DataFrame) -> dict:
    cluster_cols = [
        "pop_density",
        "core_15_64_ratio",
        "young_adult_ratio",
        "senior_ratio",
        "youth_ratio",
        "mean_age",
    ]
    X_raw = li_demo[cluster_cols].copy().fillna(li_demo[cluster_cols].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    sweep = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        sweep.append({"k": k, "inertia": round(float(km.inertia_), 2), "silhouette": round(sil, 4)})

    chosen_k = 4
    km_final = KMeans(n_clusters=chosen_k, n_init=30, random_state=42)
    cluster_ids = km_final.fit_predict(X_scaled)

    li_clustered = li_demo.copy()
    li_clustered["cluster"] = cluster_ids

    # Dynamically assign descriptive Traditional Chinese personas from standardized centroids
    centroid_df = pd.DataFrame(km_final.cluster_centers_, columns=cluster_cols)
    persona_names: dict[int, str] = {}
    remaining = set(range(chosen_k))

    # 1. Highest senior ratio -> mature aging community
    c_senior = max(remaining, key=lambda c: centroid_df.loc[c, "senior_ratio"])
    persona_names[c_senior] = "成熟高齡社區型"
    remaining.remove(c_senior)

    # 2. Highest youth ratio -> high-density family / school-age cluster
    c_family = max(remaining, key=lambda c: centroid_df.loc[c, "youth_ratio"])
    persona_names[c_family] = "高密家庭學區型"
    remaining.remove(c_family)

    # 3. Highest young_adult_ratio among remaining -> young adult core urban / emerging
    c_young = max(remaining, key=lambda c: centroid_df.loc[c, "young_adult_ratio"])
    persona_names[c_young] = "青壯核心都會型"
    remaining.remove(c_young)

    # 4. Remaining cluster (balanced/mature residential)
    for c in remaining:
        persona_names[c] = "均衡成熟住宅型"

    li_clustered["cluster_label"] = li_clustered["cluster"].map(persona_names)

    # Compute PCA 2D for visualization
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(X_scaled)
    li_clustered["pca_x"] = coords_2d[:, 0]
    li_clustered["pca_y"] = coords_2d[:, 1]

    # Cluster profile summary (original units)
    profile_rows = []
    for c in range(chosen_k):
        sub = li_clustered[li_clustered["cluster"] == c]
        profile_rows.append(
            {
                "cluster": int(c),
                "label": persona_names[c],
                "li_count": int(len(sub)),
                "pop_density_mean": round(float(sub["pop_density"].mean()), 1),
                "core_15_64_ratio_pct": round(float(sub["core_15_64_ratio"].mean() * 100), 2),
                "young_adult_ratio_pct": round(float(sub["young_adult_ratio"].mean() * 100), 2),
                "youth_ratio_pct": round(float(sub["youth_ratio"].mean() * 100), 2),
                "senior_ratio_pct": round(float(sub["senior_ratio"].mean() * 100), 2),
                "mean_age_avg": round(float(sub["mean_age"].mean()), 2),
                "example_lis": [
                    f"{r['行政區']}{r['里名']}"
                    for _, r in sub.sort_values("population", ascending=False).head(3).iterrows()
                ],
            }
        )

    # Plot 09: 3-panel K-Means visualization
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [0.9, 1.25, 1.25]})

    # Panel 1: Silhouette sweep
    ax0 = axes[0]
    ks = [s["k"] for s in sweep]
    sils = [s["silhouette"] for s in sweep]
    ax0.plot(ks, sils, marker="o", linewidth=2, color="#2471a3")
    ax0.scatter([chosen_k], [sils[ks.index(chosen_k)]], color="#d35400", s=110, zorder=5, label=f"選用 k={chosen_k}")
    ax0.set_xlabel("分群數 k", fontsize=11)
    ax0.set_ylabel("Silhouette Score", fontsize=11)
    ax0.set_title("K-Means 輪廓係數評估", fontsize=12.5, fontweight="bold")
    ax0.set_xticks(ks)
    ax0.legend(frameon=True, facecolor="white")
    ax0.grid(True, linestyle="--", alpha=0.4)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel 2: PCA 2D scatter
    palette = ["#e74c3c", "#2ecc71", "#3498db", "#9b59b6"]
    ax1 = axes[1]
    for c in range(chosen_k):
        sub = li_clustered[li_clustered["cluster"] == c]
        ax1.scatter(
            sub["pca_x"],
            sub["pca_y"],
            s=28,
            alpha=0.75,
            color=palette[c % len(palette)],
            label=f"{persona_names[c]} ({len(sub)})",
            edgecolor="white",
            linewidth=0.3,
        )
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% 解釋變異)", fontsize=10.5)
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% 解釋變異)", fontsize=10.5)
    ax1.set_title("456 里客群分群 PCA 投影", fontsize=12.5, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white", loc="best")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 3: Standardized centroid heatmap/bars
    ax2 = axes[2]
    col_zh = ["人口密度", "核心比(15-64)", "青壯年(20-39)", "高齡比(65+)", "幼年比(0-14)", "平均年齡"]
    x_pos = np.arange(len(col_zh))
    width = 0.2
    for c in range(chosen_k):
        offset = (c - (chosen_k - 1) / 2.0) * width
        ax2.bar(
            x_pos + offset,
            centroid_df.loc[c].values,
            width=width,
            color=palette[c % len(palette)],
            label=persona_names[c],
        )
    ax2.axhline(0, color="#2c3e50", linewidth=0.9)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(col_zh, rotation=24, ha="right", fontsize=8.5)
    ax2.set_ylabel("標準化群中心值 (Z-score)", fontsize=10.5)
    ax2.set_title("各群人口結構特徵剖面", fontsize=12.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_kmeans_li_clusters.png", dpi=150)
    plt.close(fig)

    # Save clustered li CSV
    li_clustered.to_csv(PROC_DIR / "li_clusters.csv", index=False, encoding="utf-8-sig")

    return {
        "chosen_k": chosen_k,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "k_sweep": sweep,
        "cluster_profiles": profile_rows,
        "lis": [
            {
                "li_key": str(r["li_key"]),
                "district": str(r["行政區"]),
                "li_name": str(r["里名"]),
                "cluster": int(r["cluster"]),
                "cluster_label": str(r["cluster_label"]),
                "population": int(r["population"]),
                "pop_density": round(float(r["pop_density"]), 1),
                "core_15_64_ratio": round(float(r["core_15_64_ratio"]), 4),
                "young_adult_ratio": round(float(r["young_adult_ratio"]), 4),
                "senior_ratio": round(float(r["senior_ratio"]), 4),
                "mean_age": round(float(r["mean_age"]), 2),
                "pca_x": round(float(r["pca_x"]), 4),
                "pca_y": round(float(r["pca_y"]), 4),
            }
            for _, r in li_clustered.iterrows()
        ],
    }


def minmax_100(series: pd.Series) -> pd.Series:
    s_min = float(series.min())
    s_max = float(series.max())
    if s_max == s_min:
        return pd.Series(np.full(len(series), 50.0), index=series.index)
    return (series - s_min) / (s_max - s_min) * 100.0


def run_mcda_scoring(mrt_df: pd.DataFrame, mrt_bench: dict) -> tuple[dict, list[dict]]:
    df = mrt_df.copy()
    df["predicted_cvs_500m"] = np.round(mrt_bench["oof_predictions"], 2)
    df["market_gap_residual"] = np.round(mrt_bench["residuals"], 2)
    df["market_gap_zscore"] = np.round(mrt_bench["gap_zscore"], 3)

    # Normalized [0, 100] indicators
    df["norm_ridership"] = minmax_100(df["log_daily_ridership"])
    df["norm_growth"] = minmax_100(df["avg_growth_rate_pct"])
    df["norm_demographics"] = minmax_100(df["district_pop_density"]) * 0.5 + minmax_100(df["district_core_15_64_ratio"]) * 0.5
    df["norm_competition_inverse"] = 100.0 - minmax_100(df["cvs_count_500m"])

    presets = {
        "balanced": {
            "label": "均衡發展型",
            "description": "兼顧通勤人流、成長潛力、周邊客群密度與避開過度競爭",
            "weights": {
                "ridership": 0.30,
                "growth": 0.25,
                "demographics": 0.20,
                "competition_inverse": 0.25,
            },
        },
        "commuter_hub": {
            "label": "人流樞紐型",
            "description": "優先鎖定高運量、高轉乘能見度的核心捷運商圈",
            "weights": {
                "ridership": 0.50,
                "growth": 0.15,
                "demographics": 0.20,
                "competition_inverse": 0.15,
            },
        },
        "blue_ocean": {
            "label": "藍海避爭型",
            "description": "大幅避開門市過度密集紅海區，尋找競品相對稀少點位",
            "weights": {
                "ridership": 0.20,
                "growth": 0.20,
                "demographics": 0.15,
                "competition_inverse": 0.45,
            },
        },
        "growth_potential": {
            "label": "高成長潛力型",
            "description": "聚焦人流年增率快速上升的新興開發與科技園區站點",
            "weights": {
                "ridership": 0.15,
                "growth": 0.50,
                "demographics": 0.15,
                "competition_inverse": 0.20,
            },
        },
    }

    top10_by_preset = {}
    rank_sets = {}
    for key, cfg in presets.items():
        w = cfg["weights"]
        col_name = f"mcda_{key}"
        df[col_name] = (
            df["norm_ridership"] * w["ridership"]
            + df["norm_growth"] * w["growth"]
            + df["norm_demographics"] * w["demographics"]
            + df["norm_competition_inverse"] * w["competition_inverse"]
        )
        top10 = df.sort_values(col_name, ascending=False).head(10)
        rank_sets[key] = set(top10["station_name"].tolist())
        top10_by_preset[key] = [
            {
                "rank": i + 1,
                "station_name": str(r["station_name"]),
                "district": str(r["district"]),
                "score": round(float(r[col_name]), 2),
                "cvs_count_500m": int(r["cvs_count_500m"]),
                "daily_ridership": round(float(r["daily_ridership"]), 1),
                "avg_growth_rate_pct": round(float(r["avg_growth_rate_pct"]), 2),
                "market_gap_residual": round(float(r["market_gap_residual"]), 2),
            }
            for i, (_, r) in enumerate(top10.iterrows())
        ]

    # Rank stability: overlap counts between balanced and other presets
    stability = {}
    for key in presets:
        overlap = len(rank_sets["balanced"] & rank_sets[key])
        stability[key] = {"overlap_with_balanced_top10": overlap}

    df.to_csv(PROC_DIR / "mrt_site_scores.csv", index=False, encoding="utf-8-sig")

    station_records = []
    for _, r in df.sort_values("mcda_balanced", ascending=False).iterrows():
        station_records.append(
            {
                "station_name": str(r["station_name"]),
                "district": str(r["district"]),
                "lon": float(r["lon"]),
                "lat": float(r["lat"]),
                "daily_ridership": round(float(r["daily_ridership"]), 1),
                "avg_growth_rate_pct": round(float(r["avg_growth_rate_pct"]), 2),
                "exit_count": int(r["exit_count"]),
                "school_count_500m": int(r["school_count_500m"]) if "school_count_500m" in r else 0,
                "bus_stop_count_500m": int(r["bus_stop_count_500m"]) if "bus_stop_count_500m" in r else 0,
                "rent_tx_count": int(r["rent_tx_count"]) if "rent_tx_count" in r else 0,
                "avg_rent_ping": round(float(r["avg_rent_ping"]), 1) if ("avg_rent_ping" in r and pd.notna(r["avg_rent_ping"])) else None,
                "median_rent_ping": round(float(r["median_rent_ping"]), 1) if ("median_rent_ping" in r and pd.notna(r["median_rent_ping"])) else None,
                "est_rent_per_ping": round(float(r["est_rent_per_ping"]), 1) if ("est_rent_per_ping" in r and pd.notna(r["est_rent_per_ping"])) else None,
                "cvs_count_300m": int(r["cvs_count_300m"]),
                "cvs_count_500m": int(r["cvs_count_500m"]),
                "cvs_count_800m": int(r["cvs_count_800m"]),
                "cvs_711_500m": int(r["cvs_711_500m"]),
                "cvs_family_500m": int(r["cvs_family_500m"]),
                "cvs_hilife_500m": int(r["cvs_hilife_500m"]),
                "brand_hhi_500m": round(float(r["brand_hhi_500m"]), 4),
                "suspect_coord_ratio_500m": round(float(r["suspect_coord_ratio_500m"]), 4),
                "predicted_cvs_500m": round(float(r["predicted_cvs_500m"]), 2),
                "market_gap_residual": round(float(r["market_gap_residual"]), 2),
                "market_gap_zscore": round(float(r["market_gap_zscore"]), 3),
                "norm_ridership": round(float(r["norm_ridership"]), 2),
                "norm_growth": round(float(r["norm_growth"]), 2),
                "norm_demographics": round(float(r["norm_demographics"]), 2),
                "norm_competition_inverse": round(float(r["norm_competition_inverse"]), 2),
                "mcda_balanced": round(float(r["mcda_balanced"]), 2),
                "mcda_commuter_hub": round(float(r["mcda_commuter_hub"]), 2),
                "mcda_blue_ocean": round(float(r["mcda_blue_ocean"]), 2),
                "mcda_growth_potential": round(float(r["mcda_growth_potential"]), 2),
            }
        )

    presets_out = {
        "presets": presets,
        "top_10_by_preset": top10_by_preset,
        "rank_stability": stability,
    }
    return presets_out, station_records


def plot_10_li_ml_benchmark_and_ablation(li_500_bench: dict, li_in_bench: dict) -> None:
    """Compare 6 ML models on 456-li 500m walking catchment vs single-li MAUP ablation."""
    order = [m["model"] for m in li_500_bench["metrics"]][::-1]
    map_500 = {m["model"]: m for m in li_500_bench["metrics"]}
    map_in = {m["model"]: m for m in li_in_bench["metrics"]}

    r2_500 = [map_500[n]["r2_cv_mean"] for n in order]
    r2_in = [map_in[n]["r2_cv_mean"] for n in order]
    rmse_500 = [map_500[n]["rmse_cv_mean"] for n in order]
    rmse_err = [map_500[n]["rmse_cv_std"] for n in order]

    y_pos = np.arange(len(order))
    bar_h = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8))

    # Left: MAUP ablation R² grouped bars
    ax = axes[0]
    ax.barh(y_pos + bar_h / 2, r2_500, height=bar_h, color="#d35400", label="500m 步行商圈 (主模型)", edgecolor="white")
    ax.barh(y_pos - bar_h / 2, r2_in, height=bar_h, color="#95a5a6", label="單一里界內 (對照/MAUP)", edgecolor="white")
    ax.axvline(0, color="#2c3e50", linewidth=0.9)
    for i, (v5, vi) in enumerate(zip(r2_500, r2_in)):
        ax.text(v5 + 0.012, i + bar_h / 2, f"{v5:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#9c3d00")
        pos_i = vi + 0.012 if vi >= 0 else vi - 0.012
        ha_i = "left" if vi >= 0 else "right"
        ax.text(pos_i, i - bar_h / 2, f"{vi:.3f}", va="center", ha=ha_i, fontsize=8.2, color="#4d5656")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order, fontsize=9.5)
    ax.set_xlabel("5-Fold CV R²（越高越好）", fontsize=11)
    ax.set_title("MAUP 消融實驗：500m 步行商圈 vs 單一里界內", fontsize=12.5, fontweight="bold")
    ax.set_xlim(min(min(r2_in) - 0.12, -0.15), max(r2_500) + 0.13)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Primary 500m RMSE with error bars
    ax2 = axes[1]
    best = li_500_bench["best_model"]
    c_rmse = ["#d35400" if n == best else "#2e86c1" for n in order]
    ax2.barh(order, rmse_500, xerr=rmse_err, color=c_rmse, capsize=4, edgecolor="white")
    for i, (v, e) in enumerate(zip(rmse_500, rmse_err)):
        ax2.text(v + e + 0.12, i, f"{v:.2f}", va="center", ha="left", fontsize=9, fontweight="bold")
    ax2.set_xlabel("5-Fold CV RMSE（500m 家數誤差，越低越好）", fontsize=11)
    ax2.set_title(f"456 里主模型 RMSE 比較（最佳：{best}）", fontsize=12.5, fontweight="bold")
    ax2.set_xlim(0, max(v + e for v, e in zip(rmse_500, rmse_err)) * 1.18)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "台北市 456 里機器學習基準測試與空間尺度消融實驗（5-Fold CV）",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "10_li_ml_benchmark_and_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_11_li_feature_importance_and_gaps(li_scored: pd.DataFrame, li_500_bench: dict) -> None:
    """Top 12 permutation importances + Top 10 underserved & Top 6 over-saturated lis."""
    imp = li_500_bench["feature_importance"][:12][::-1]
    labels = [r["label"] for r in imp]
    vals = [r["importance_mean"] for r in imp]
    errs = [r["importance_std"] for r in imp]

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.6))

    ax = axes[0]
    ax.barh(labels, vals, xerr=errs, color="#16a085", capsize=3, edgecolor="white")
    ax.axvline(0, color="#2c3e50", linewidth=0.9)
    ax.set_xlabel("置換重要性（RMSE 增加量，越大越重要）", fontsize=10.5)
    ax.set_title(f"456 里主模型特徵重要性：{li_500_bench['best_model']}", fontsize=12.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    tmp = li_scored[["行政區", "里名", "market_gap_residual"]].copy()
    tmp["label"] = tmp["行政區"] + tmp["里名"]
    top_pos = tmp.sort_values("market_gap_residual", ascending=False).head(10)
    top_neg = tmp.sort_values("market_gap_residual", ascending=True).head(6)
    show = pd.concat([top_neg, top_pos]).sort_values("market_gap_residual", ascending=True)

    ax2 = axes[1]
    bar_colors = ["#27ae60" if v >= 0 else "#c0392b" for v in show["market_gap_residual"].values]
    ax2.barh(show["label"], show["market_gap_residual"].values, color=bar_colors, edgecolor="white")
    ax2.axvline(0, color="#2c3e50", linewidth=1)
    min_r = float(show["market_gap_residual"].min())
    max_r = float(show["market_gap_residual"].max())
    span = max(max_r - min_r, 1.0)
    ax2.set_xlim(min_r - span * 0.18, max_r + span * 0.18)
    for i, val in enumerate(show["market_gap_residual"].values):
        ha = "left" if val >= 0 else "right"
        offset = span * 0.015 if val >= 0 else -span * 0.015
        ax2.text(val + offset, i, f"{val:+.1f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("OOF 市場缺口殘差（預測 500m 家數 - 實際 500m 家數）", fontsize=10.5)
    ax2.set_title("456 里市場缺口識別：綠=潛力缺口 / 紅=高度飽和", fontsize=12.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "11_li_feature_importance_and_gaps.png", dpi=150)
    plt.close(fig)


def plot_12_taipei_li_choropleth_maps(li_gdf_scored_3826: gpd.GeoDataFrame, mrt_df: pd.DataFrame) -> None:
    """Two-panel Taipei City 456-li choropleth heatmap in true EPSG:3826 meters."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.6))

    # Left: MCDA Balanced Score
    ax = axes[0]
    li_gdf_scored_3826.plot(
        column="mcda_balanced",
        cmap="YlGnBu",
        linewidth=0.35,
        edgecolor="#ffffff",
        legend=True,
        legend_kwds={"label": "MCDA 綜合評分（0-100）", "shrink": 0.68},
        ax=ax,
    )
    ax.scatter(
        mrt_df["x_3826"],
        mrt_df["y_3826"],
        s=14,
        color="#1b2631",
        alpha=0.72,
        edgecolor="white",
        linewidth=0.3,
        label="捷運站",
        zorder=4,
    )
    top5_mcda = li_gdf_scored_3826.sort_values("mcda_balanced", ascending=False).head(5)
    mcda_offsets = [(10, 12), (10, -14), (-65, 10), (-70, -12), (12, 0)]
    for idx, (_, r) in enumerate(top5_mcda.iterrows()):
        pt = r.geometry.centroid
        dx, dy = mcda_offsets[idx % len(mcda_offsets)]
        ax.annotate(
            f"{idx+1}.{r['行政區'][:2]}{r['里名']}",
            (pt.x, pt.y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color="#1b2631",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#2c3e50", "lw": 0.5, "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": "#2c3e50", "lw": 0.6},
            zorder=5,
        )
    ax.set_title("台北市 456 里綜合選址評分熱力圖（訓練集鎖定權重）", fontsize=12.8, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)
    ax.set_axis_off()

    # Right: ML OOF Market Gap Residual centered at 0
    ax2 = axes[1]
    res_vals = li_gdf_scored_3826["market_gap_residual"].values
    vmin = float(np.percentile(res_vals, 2))
    vmax = float(np.percentile(res_vals, 98))
    vmin = min(vmin, -1.0)
    vmax = max(vmax, 1.0)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    li_gdf_scored_3826.plot(
        column="market_gap_residual",
        cmap="RdYlGn",
        norm=norm,
        linewidth=0.35,
        edgecolor="#ffffff",
        legend=True,
        legend_kwds={"label": "市場缺口殘差（預測 - 實際，家數）", "shrink": 0.68},
        ax=ax2,
    )
    ax2.scatter(
        mrt_df["x_3826"],
        mrt_df["y_3826"],
        s=14,
        color="#1b2631",
        alpha=0.72,
        edgecolor="white",
        linewidth=0.3,
        label="捷運站",
        zorder=4,
    )
    top5_gap = li_gdf_scored_3826.sort_values("market_gap_residual", ascending=False).head(5)
    gap_offsets = [(10, 12), (-72, 10), (10, -14), (-74, -14), (12, 2)]
    for idx, (_, r) in enumerate(top5_gap.iterrows()):
        pt = r.geometry.centroid
        dx, dy = gap_offsets[idx % len(gap_offsets)]
        ax2.annotate(
            f"{idx+1}.{r['行政區'][:2]}{r['里名']}",
            (pt.x, pt.y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color="#145a32",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#145a32", "lw": 0.5, "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": "#145a32", "lw": 0.6},
            zorder=5,
        )
    ax2.set_title("台北市 456 里 ML 市場缺口殘差熱力圖（綠=缺口 / 紅=飽和）", fontsize=12.8, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)
    ax2.set_axis_off()

    fig.suptitle("台北市便利商店選址空間熱力圖（黑點為 73 個捷運站點）", fontsize=15, fontweight="bold", y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "12_taipei_li_choropleth_maps.png", dpi=150)
    plt.close(fig)


def mm_fit_transform(train_series: pd.Series, all_series: pd.Series, invert: bool = False) -> pd.Series:
    """Fit Min-Max [0, 100] bounds strictly on training rows and clip test rows."""
    lo = float(train_series.min())
    hi = float(train_series.max())
    if hi <= lo:
        return pd.Series(np.full(len(all_series), 50.0), index=all_series.index)
    scaled = np.clip((all_series - lo) / (hi - lo) * 100.0, 0.0, 100.0)
    return 100.0 - scaled if invert else scaled


def run_li_mcda_scoring(
    li_feat: pd.DataFrame,
    li_500_bench: dict,
    li_500_bench_no_rent: dict,
    li_clusters_df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, list[dict]]:
    """Compute locked site-selection weights strictly on the 80% training split for both with_rent and without_rent modes."""
    df = li_feat.copy().reset_index(drop=True)
    df["predicted_cvs_500m"] = np.round(li_500_bench["oof_predictions"], 2)
    df["market_gap_residual"] = np.round(li_500_bench["residuals"], 2)
    df["market_gap_zscore"] = np.round(li_500_bench["gap_zscore"], 3)

    df["predicted_cvs_500m_no_rent"] = np.round(li_500_bench_no_rent["oof_predictions"], 2)
    df["market_gap_residual_no_rent"] = np.round(li_500_bench_no_rent["residuals"], 2)
    df["market_gap_zscore_no_rent"] = np.round(li_500_bench_no_rent["gap_zscore"], 3)

    df = df.merge(
        li_clusters_df[["li_key", "cluster", "cluster_label"]],
        on="li_key",
        how="left",
    )

    # Explicit 80/20 Train/Test split (n=364 train / n=92 test)
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
    df["data_split"] = "test"
    df.loc[train_idx, "data_split"] = "train"
    tr = df.loc[train_idx]

    # Normalize all 6 criteria strictly using training-set Min-Max bounds
    df["norm_pop_demand"] = (
        mm_fit_transform(tr["pop_density"], df["pop_density"]) * 0.5
        + mm_fit_transform(tr["core_pop_500m"], df["core_pop_500m"]) * 0.5
    )
    df["norm_mrt_access"] = mm_fit_transform(tr["log_mrt_idw"], df["log_mrt_idw"])
    df["norm_bus_access"] = (
        mm_fit_transform(tr["bus_stop_count_500m"], df["bus_stop_count_500m"]) * 0.7
        + mm_fit_transform(tr["log_nearest_bus_dist"], df["log_nearest_bus_dist"], invert=True) * 0.3
    )
    df["norm_school_access"] = (
        mm_fit_transform(tr["school_count_500m"], df["school_count_500m"]) * 0.6
        + mm_fit_transform(tr["log_nearest_school_dist"], df["log_nearest_school_dist"], invert=True) * 0.4
    )
    df["norm_competition_inverse"] = mm_fit_transform(tr["cvs_count_500m"], df["cvs_count_500m"], invert=True)
    df["norm_rent_friendly"] = mm_fit_transform(tr["log_est_rent_per_ping"], df["log_est_rent_per_ping"], invert=True)
    df["norm_growth"] = mm_fit_transform(tr["nearest_mrt_growth_pct"], df["nearest_mrt_growth_pct"])

    criteria_meta_with_rent = [
        ("competition_inverse", "norm_competition_inverse", "避開競品飽和度", "負向指標（500m 門市越少分數越高）"),
        ("mrt_access", "norm_mrt_access", "捷運交通可及性", "正向指標（捷運 IDW 人流加權越高越高）"),
        ("bus_access", "norm_bus_access", "公車路網可及性", "正向指標（500m 公車站牌數與最近站距）"),
        ("rent_friendly", "norm_rent_friendly", "租金成本友善度", "負向指標（估算單坪租金越低越高）"),
        ("pop_demand", "norm_pop_demand", "人口與核心客群", "正向指標（人口密度與 500m 核心客群）"),
        ("school_access", "norm_school_access", "學區穩定客源", "正向指標（500m 學校數與最近距離）"),
    ]
    criteria_meta_no_rent = [c for c in criteria_meta_with_rent if c[0] != "rent_friendly"]

    demand_groups_with_rent = {
        "捷運交通可及性": ["log_mrt_idw", "mrt_ridership_within_800m", "log_nearest_mrt_dist", "mrt_exits_within_500m", "dist_to_taipei_main_m"],
        "公車路網可及性": ["bus_stop_count_500m", "log_nearest_bus_dist"],
        "人口與核心客群": ["pop_density", "population", "area_km2", "pop_500m", "core_pop_500m", "core_15_64_ratio", "young_adult_ratio", "senior_ratio", "mean_age"],
        "商業租金與活絡度": ["rent_tx_count_800m", "log_est_rent_per_ping"],
        "學區穩定客源": ["school_count_500m", "log_nearest_school_dist"],
    }
    demand_groups_no_rent = {k: v for k, v in demand_groups_with_rent.items() if k != "商業租金與活絡度"}

    def fit_locked_critic_and_rf(criteria_meta: list[tuple[str, str, str, str]], demand_groups: dict[str, list[str]]) -> tuple[dict[str, float], dict]:
        crit_cols = [m[1] for m in criteria_meta]
        X_tr = df.loc[train_idx, crit_cols].values / 100.0
        stds = X_tr.std(axis=0)
        corr = np.corrcoef(X_tr, rowvar=False)
        conflict = (1.0 - corr).sum(axis=1)
        critic_info = stds * conflict
        w_arr = critic_info / critic_info.sum()

        learned_weights_list = []
        weight_map: dict[str, float] = {}
        for (key, norm_col, label, direction), w in zip(criteria_meta, w_arr):
            wf = float(w)
            weight_map[norm_col] = wf
            learned_weights_list.append(
                {
                    "key": key,
                    "norm_col": norm_col,
                    "label": label,
                    "direction": direction,
                    "weight": round(wf, 4),
                    "weight_pct": round(wf * 100.0, 2),
                }
            )
        learned_weights_list.sort(key=lambda x: x["weight"], reverse=True)

        demand_cols = [c for cols in demand_groups.values() for c in cols]
        X_ml_tr = df.loc[train_idx, demand_cols].fillna(df.loc[train_idx, demand_cols].median())
        y_ml_tr = df.loc[train_idx, "cvs_count_500m"].values.astype(float)
        X_ml_te = df.loc[test_idx, demand_cols].fillna(df.loc[train_idx, demand_cols].median())
        y_ml_te = df.loc[test_idx, "cvs_count_500m"].values.astype(float)

        rf_split = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42)
        rf_split.fit(X_ml_tr, y_ml_tr)
        pred_te = rf_split.predict(X_ml_te)
        test_r2 = float(r2_score(y_ml_te, pred_te))
        test_rmse = float(np.sqrt(mean_squared_error(y_ml_te, pred_te)))

        perm_tr = permutation_importance(
            rf_split, X_ml_tr, y_ml_tr, n_repeats=30, random_state=42, scoring="neg_root_mean_squared_error"
        )
        imp_by_col = dict(zip(demand_cols, np.maximum(perm_tr.importances_mean, 0.0)))
        pillar_raw = {g: float(sum(imp_by_col[c] for c in cols)) for g, cols in demand_groups.items()}
        pillar_sum = sum(pillar_raw.values()) or 1.0
        ml_pillars = sorted(
            [{"label": g, "weight_pct": round(v / pillar_sum * 100.0, 2)} for g, v in pillar_raw.items()],
            key=lambda x: x["weight_pct"],
            reverse=True,
        )

        payload = {
            "method": "Training-Set CRITIC Objective Weighting (80/20 Train/Test Split, Zero Leakage)",
            "train_n": int(len(train_idx)),
            "test_n": int(len(test_idx)),
            "random_state": 42,
            "locked": True,
            "weights": learned_weights_list,
            "supervised_ml_demand_weights": {
                "model": "RandomForest",
                "train_n": int(len(train_idx)),
                "test_n": int(len(test_idx)),
                "test_r2": round(test_r2, 4),
                "test_rmse": round(test_rmse, 3),
                "pillars": ml_pillars,
            },
        }
        return weight_map, payload

    w_with_rent, lw_with_rent = fit_locked_critic_and_rf(criteria_meta_with_rent, demand_groups_with_rent)
    w_no_rent, lw_no_rent = fit_locked_critic_and_rf(criteria_meta_no_rent, demand_groups_no_rent)

    # Mode 1: With rent (6 criteria)
    df["site_score"] = sum(df[col] * w for col, w in w_with_rent.items())
    df["mcda_balanced"] = df["site_score"]

    # Mode 2: Without rent (5 criteria, zero rent distortion)
    df["site_score_no_rent"] = sum(df[col] * w for col, w in w_no_rent.items())
    df = df.sort_values(["site_score_no_rent", "market_gap_residual_no_rent"], ascending=[False, False]).reset_index(drop=True)
    df["site_rank_no_rent"] = np.arange(1, len(df) + 1)

    df = df.sort_values(["site_score", "market_gap_residual"], ascending=[False, False]).reset_index(drop=True)
    df["site_rank"] = np.arange(1, len(df) + 1)

    def build_top10(score_col: str, rank_col: str, gap_col: str) -> list[dict]:
        top10 = df.sort_values(rank_col, ascending=True).head(10)
        return [
            {
                "rank": int(r[rank_col]),
                "li_key": str(r["li_key"]),
                "district": str(r["行政區"]),
                "li_name": str(r["里名"]),
                "data_split": str(r["data_split"]),
                "score": round(float(r[score_col]), 2),
                "cvs_count": int(r["cvs_count"]),
                "cvs_count_500m": int(r["cvs_count_500m"]),
                "bus_stop_count_500m": int(r["bus_stop_count_500m"]),
                "school_count_500m": int(r["school_count_500m"]),
                "est_rent_per_ping": round(float(r["est_rent_per_ping"]), 1),
                "pop_density": round(float(r["pop_density"]), 1),
                "nearest_mrt_station": str(r["nearest_mrt_station"]),
                "market_gap_residual": round(float(r[gap_col]), 2),
                "cluster_label": str(r["cluster_label"]),
            }
            for _, r in top10.iterrows()
        ]

    top10_with_rent = build_top10("site_score", "site_rank", "market_gap_residual")
    top10_no_rent = build_top10("site_score_no_rent", "site_rank_no_rent", "market_gap_residual_no_rent")

    df.to_csv(PROC_DIR / "li_spatial_features_scored.csv", index=False, encoding="utf-8-sig")

    records = []
    for _, r in df.iterrows():
        records.append(
            {
                "li_key": str(r["li_key"]),
                "district": str(r["行政區"]),
                "li_name": str(r["里名"]),
                "data_split": str(r["data_split"]),
                "site_rank": int(r["site_rank"]),
                "site_score": round(float(r["site_score"]), 2),
                "site_rank_no_rent": int(r["site_rank_no_rent"]),
                "site_score_no_rent": round(float(r["site_score_no_rent"]), 2),
                "centroid_lon": round(float(r["centroid_lon"]), 6),
                "centroid_lat": round(float(r["centroid_lat"]), 6),
                "population": int(r["population"]),
                "area_km2": round(float(r["area_km2"]), 4),
                "pop_density": round(float(r["pop_density"]), 1),
                "core_15_64": int(r["core_15_64"]),
                "core_15_64_ratio": round(float(r["core_15_64_ratio"]), 4),
                "young_adult_ratio": round(float(r["young_adult_ratio"]), 4),
                "senior_ratio": round(float(r["senior_ratio"]), 4),
                "mean_age": round(float(r["mean_age"]), 2),
                "pop_500m": int(r["pop_500m"]),
                "core_pop_500m": int(r["core_pop_500m"]),
                "cvs_count": int(r["cvs_count"]),
                "cvs_711": int(r["cvs_711"]),
                "cvs_family": int(r["cvs_family"]),
                "cvs_hilife": int(r["cvs_hilife"]),
                "cvs_other": int(r["cvs_other"]),
                "cvs_count_500m": int(r["cvs_count_500m"]),
                "cvs_711_500m": int(r["cvs_711_500m"]),
                "cvs_family_500m": int(r["cvs_family_500m"]),
                "cvs_hilife_500m": int(r["cvs_hilife_500m"]),
                "suspect_coord_ratio_500m": round(float(r["suspect_coord_ratio_500m"]), 4),
                "school_count": int(r["school_count"]),
                "school_count_500m": int(r["school_count_500m"]),
                "nearest_school_dist_m": round(float(r["nearest_school_dist_m"]), 1),
                "bus_stop_count": int(r["bus_stop_count"]),
                "bus_stop_count_500m": int(r["bus_stop_count_500m"]),
                "nearest_bus_dist_m": round(float(r["nearest_bus_dist_m"]), 1),
                "est_rent_per_ping": round(float(r["est_rent_per_ping"]), 1),
                "li_rent_count": int(r["li_rent_count"]) if "li_rent_count" in r and pd.notna(r["li_rent_count"]) else 0,
                "li_rent_median": round(float(r["li_rent_median"]), 1) if "li_rent_median" in r and pd.notna(r["li_rent_median"]) else None,
                "rent_dist_med": round(float(r["rent_dist_med"]), 1) if "rent_dist_med" in r and pd.notna(r["rent_dist_med"]) else None,
                "rent_eb_self_weight": round(float(r["rent_eb_self_weight"]), 4) if "rent_eb_self_weight" in r and pd.notna(r["rent_eb_self_weight"]) else 0.0,
                "is_rent_imputed": bool(r["is_rent_imputed"]) if "is_rent_imputed" in r and pd.notna(r["is_rent_imputed"]) else True,
                "rent_tx_count_800m": int(r["rent_tx_count_800m"]),
                "nearest_rent_dist_m": round(float(r["nearest_rent_dist_m"]), 1),
                "rent_data_confidence": str(r["rent_data_confidence"]),
                "nearest_mrt_station": str(r["nearest_mrt_station"]),
                "nearest_mrt_exit_dist_m": round(float(r["nearest_mrt_exit_dist_m"]), 1),
                "nearest_mrt_growth_pct": round(float(r["nearest_mrt_growth_pct"]), 2),
                "mrt_exits_within_500m": int(r["mrt_exits_within_500m"]),
                "mrt_ridership_within_800m": round(float(r["mrt_ridership_within_800m"]), 1),
                "mrt_idw_accessibility": round(float(r["mrt_idw_accessibility"]), 1),
                "log_mrt_idw": round(float(r["log_mrt_idw"]), 4),
                "predicted_cvs_500m": round(float(r["predicted_cvs_500m"]), 2),
                "market_gap_residual": round(float(r["market_gap_residual"]), 2),
                "market_gap_zscore": round(float(r["market_gap_zscore"]), 3),
                "predicted_cvs_500m_no_rent": round(float(r["predicted_cvs_500m_no_rent"]), 2),
                "market_gap_residual_no_rent": round(float(r["market_gap_residual_no_rent"]), 2),
                "market_gap_zscore_no_rent": round(float(r["market_gap_zscore_no_rent"]), 3),
                "cluster": int(r["cluster"]),
                "cluster_label": str(r["cluster_label"]),
                "norm_pop_demand": round(float(r["norm_pop_demand"]), 2),
                "norm_mrt_access": round(float(r["norm_mrt_access"]), 2),
                "norm_bus_access": round(float(r["norm_bus_access"]), 2),
                "norm_school_access": round(float(r["norm_school_access"]), 2),
                "norm_competition_inverse": round(float(r["norm_competition_inverse"]), 2),
                "norm_rent_friendly": round(float(r["norm_rent_friendly"]), 2),
                "norm_growth": round(float(r["norm_growth"]), 2),
            }
        )

    presets_out = {
        "learned_weights": lw_with_rent,
        "top_10": top10_with_rent,
        "modes": {
            "with_rent": {
                "label": "含租金權重（6 大準則）",
                "description": "納入經驗貝氏平滑 (EB, m=3) 租金與無洩漏 Ridge+RF 缺值補值（20 項 ML 特徵）",
                "learned_weights": lw_with_rent,
                "top_10": top10_with_rent,
            },
            "without_rent": {
                "label": "不含租金權重（5 大準則）",
                "description": "排除稀疏租金資料以防失真，僅以 100% 全市覆蓋之人口、捷運、公車、學校與超商資料訓練（18 項 ML 特徵）",
                "learned_weights": lw_no_rent,
                "top_10": top10_no_rent,
            },
        },
    }
    return presets_out, df, records


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)

    mrt_df = pd.read_csv(PROC_DIR / "mrt_catchment_features.csv")
    li_demo = pd.read_csv(CLEAN_DIR / "li_demographics.csv")

    mrt_features = list(FEATURE_LABELS_MRT.keys())
    mrt_bench = run_regression_benchmark(
        mrt_df, mrt_features, "cvs_count_500m", FEATURE_LABELS_MRT, "mrt_catchment_500m", for_li_456=False
    )
    plot_07_ml_model_comparison(mrt_bench)
    plot_08_feature_importance_and_residuals(mrt_df, mrt_bench)

    kmeans_out = run_kmeans_clustering(li_demo)
    li_clusters_df = pd.read_csv(PROC_DIR / "li_clusters.csv")
    mrt_mcda_out, mrt_site_records = run_mcda_scoring(mrt_df, mrt_bench)

    # Check if full 456-li polygon features exist
    li_feat_path = PROC_DIR / "li_spatial_features.csv"
    li_500_summary = None
    li_500_no_rent_summary = None
    li_in_summary = None
    li_in_no_rent_summary = None
    li_mcda_out = None
    li_site_records = None

    if li_feat_path.exists():
        li_feat = pd.read_csv(li_feat_path)
        li_features = list(FEATURE_LABELS_LI.keys())
        li_features_no_rent = list(FEATURE_LABELS_LI_NO_RENT.keys())

        # Primary 456-li benchmark: 500m walking catchment CVS count (with rent vs without rent)
        li_500_bench = run_regression_benchmark(
            li_feat, li_features, "cvs_count_500m", FEATURE_LABELS_LI, "li_catchment_500m", for_li_456=True
        )
        li_500_bench_no_rent = run_regression_benchmark(
            li_feat, li_features_no_rent, "cvs_count_500m", FEATURE_LABELS_LI_NO_RENT, "li_catchment_500m_no_rent", for_li_456=True
        )
        # Ablation 456-li benchmark: naive single-li polygon CVS count (demonstrates MAUP)
        li_in_bench = run_regression_benchmark(
            li_feat, li_features, "cvs_count", FEATURE_LABELS_LI, "li_in_polygon_ablation", for_li_456=True
        )
        li_in_bench_no_rent = run_regression_benchmark(
            li_feat, li_features_no_rent, "cvs_count", FEATURE_LABELS_LI_NO_RENT, "li_in_polygon_ablation_no_rent", for_li_456=True
        )

        li_mcda_out, li_scored_df, li_site_records = run_li_mcda_scoring(
            li_feat, li_500_bench, li_500_bench_no_rent, li_clusters_df
        )

        plot_10_li_ml_benchmark_and_ablation(li_500_bench, li_in_bench)
        plot_11_li_feature_importance_and_gaps(li_scored_df, li_500_bench)

        # Build web-ready taipei_li_scored.geojson & render Taipei choropleth maps
        base_geo_path = PROC_DIR / "taipei_li_base.geojson"
        if base_geo_path.exists():
            base_geo = gpd.read_file(base_geo_path)
            geo_cols = [
                "li_key", "core_15_64", "core_15_64_ratio", "young_adult_ratio", "senior_ratio", "mean_age",
                "pop_500m", "core_pop_500m", "cvs_count", "cvs_count_500m", "cvs_711_500m", "cvs_family_500m",
                "cvs_hilife_500m", "suspect_coord_ratio_500m", "school_count", "school_count_500m",
                "nearest_school_dist_m", "bus_stop_count", "bus_stop_count_500m", "nearest_bus_dist_m",
                "est_rent_per_ping", "li_rent_count", "li_rent_median", "rent_dist_med", "rent_eb_self_weight",
                "is_rent_imputed", "rent_tx_count_800m", "nearest_rent_dist_m",
                "rent_data_confidence", "nearest_mrt_station", "nearest_mrt_exit_dist_m",
                "nearest_mrt_growth_pct", "mrt_exits_within_500m", "mrt_ridership_within_800m",
                "mrt_idw_accessibility", "predicted_cvs_500m", "market_gap_residual", "market_gap_zscore",
                "predicted_cvs_500m_no_rent", "market_gap_residual_no_rent", "market_gap_zscore_no_rent",
                "cluster", "cluster_label", "data_split", "site_rank", "site_score",
                "site_rank_no_rent", "site_score_no_rent",
                "norm_pop_demand", "norm_mrt_access", "norm_bus_access", "norm_school_access",
                "norm_competition_inverse", "norm_rent_friendly", "norm_growth", "mcda_balanced",
            ]
            geo_scored = base_geo.merge(li_scored_df[geo_cols], on="li_key", how="inner")
            geo_scored_path = WEB_DIR / "taipei_li_scored.geojson"
            geo_scored.to_file(geo_scored_path, driver="GeoJSON")
            plot_12_taipei_li_choropleth_maps(geo_scored.to_crs("EPSG:3826"), mrt_df)

        li_500_summary = {
            "dataset": li_500_bench["dataset"],
            "n_samples": li_500_bench["n_samples"],
            "target": li_500_bench["target"],
            "best_model": li_500_bench["best_model"],
            "metrics": li_500_bench["metrics"],
            "feature_importance": li_500_bench["feature_importance"],
        }
        li_500_no_rent_summary = {
            "dataset": li_500_bench_no_rent["dataset"],
            "n_samples": li_500_bench_no_rent["n_samples"],
            "target": li_500_bench_no_rent["target"],
            "best_model": li_500_bench_no_rent["best_model"],
            "metrics": li_500_bench_no_rent["metrics"],
            "feature_importance": li_500_bench_no_rent["feature_importance"],
        }
        li_in_summary = {
            "dataset": li_in_bench["dataset"],
            "n_samples": li_in_bench["n_samples"],
            "target": li_in_bench["target"],
            "best_model": li_in_bench["best_model"],
            "metrics": li_in_bench["metrics"],
        }
        li_in_no_rent_summary = {
            "dataset": li_in_bench_no_rent["dataset"],
            "n_samples": li_in_bench_no_rent["n_samples"],
            "target": li_in_bench_no_rent["target"],
            "best_model": li_in_bench_no_rent["best_model"],
            "metrics": li_in_bench_no_rent["metrics"],
        }

        with open(WEB_DIR / "li_site_scores.json", "w", encoding="utf-8") as f:
            json.dump(li_site_records, f, ensure_ascii=False, indent=2)

    # Export web-ready JSONs
    model_metrics_payload = {
        "li_catchment_500m": (
            {
                "dataset": li_500_summary["dataset"],
                "n_samples": li_500_summary["n_samples"],
                "target": li_500_summary["target"],
                "best_model": li_500_summary["best_model"],
                "metrics": li_500_summary["metrics"],
            }
            if li_500_summary
            else None
        ),
        "li_catchment_500m_no_rent": (
            {
                "dataset": li_500_no_rent_summary["dataset"],
                "n_samples": li_500_no_rent_summary["n_samples"],
                "target": li_500_no_rent_summary["target"],
                "best_model": li_500_no_rent_summary["best_model"],
                "metrics": li_500_no_rent_summary["metrics"],
            }
            if li_500_no_rent_summary
            else None
        ),
        "li_in_polygon_ablation": li_in_summary,
        "li_in_polygon_ablation_no_rent": li_in_no_rent_summary,
        "mrt_catchment_500m": {
            "dataset": mrt_bench["dataset"],
            "n_samples": mrt_bench["n_samples"],
            "target": mrt_bench["target"],
            "best_model": mrt_bench["best_model"],
            "metrics": mrt_bench["metrics"],
        },
    }
    feat_imp_payload = {
        "li_catchment_500m": (
            {"model": li_500_summary["best_model"], "features": li_500_summary["feature_importance"]}
            if li_500_summary
            else None
        ),
        "li_catchment_500m_no_rent": (
            {"model": li_500_no_rent_summary["best_model"], "features": li_500_no_rent_summary["feature_importance"]}
            if li_500_no_rent_summary
            else None
        ),
        "mrt_catchment_500m": {
            "model": mrt_bench["best_model"],
            "features": mrt_bench["feature_importance"],
        },
    }
    mcda_combined = {
        "li_456": li_mcda_out,
        "mrt_73": mrt_mcda_out,
    }

    with open(WEB_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(model_metrics_payload, f, ensure_ascii=False, allow_nan=False, indent=2)
    with open(WEB_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(feat_imp_payload, f, ensure_ascii=False, allow_nan=False, indent=2)
    with open(WEB_DIR / "mrt_site_scores.json", "w", encoding="utf-8") as f:
        json.dump(mrt_site_records, f, ensure_ascii=False, allow_nan=False, indent=2)
    with open(WEB_DIR / "li_clusters.json", "w", encoding="utf-8") as f:
        json.dump(kmeans_out, f, ensure_ascii=False, allow_nan=False, indent=2)
    with open(WEB_DIR / "mcda_presets.json", "w", encoding="utf-8") as f:
        json.dump(mcda_combined, f, ensure_ascii=False, allow_nan=False, indent=2)

    print("[04_ml_experiments] Done!")
    print(f"  - MRT 500m best model: {mrt_bench['best_model']}")
    for m in mrt_bench["metrics"]:
        print(
            f"    {m['model']:22s} | CV R2={m['r2_cv_mean']:+.3f} (±{m['r2_cv_std']:.3f}) "
            f"| RMSE={m['rmse_cv_mean']:.2f} | MAE={m['mae_cv_mean']:.2f} | OOF MAPE={m['oof_mape_pct']:.1f}%"
        )
    if li_500_summary is not None and li_in_summary is not None and li_site_records is not None and li_mcda_out is not None:
        print(f"  - 456-Li Primary (500m catchment) best model: {li_500_summary['best_model']}")
        for m in li_500_summary["metrics"]:
            print(
                f"    {m['model']:22s} | CV R2={m['r2_cv_mean']:+.3f} (±{m['r2_cv_std']:.3f}) "
                f"| RMSE={m['rmse_cv_mean']:.2f} | MAE={m['mae_cv_mean']:.2f} | OOF MAPE={m['oof_mape_pct']:.1f}%"
            )
        print(f"  - 456-Li Ablation (in-polygon MAUP) best model: {li_in_summary['best_model']}")
        for m in li_in_summary["metrics"]:
            print(f"    {m['model']:22s} | CV R2={m['r2_cv_mean']:+.3f} | RMSE={m['rmse_cv_mean']:.2f}")
        print("  - Top 5 Market Gap Lis (OOF predicted 500m - actual 500m):")
        for r in sorted(li_site_records, key=lambda x: x["market_gap_residual"], reverse=True)[:5]:
            print(
                f"    {r['district']}{r['li_name']}: actual500m={r['cvs_count_500m']}, pred={r['predicted_cvs_500m']:.1f}, "
                f"gap={r['market_gap_residual']:+.1f}, nearestMRT={r['nearest_mrt_station']}"
            )
        print("  - Training-Set CRITIC Locked Weights (WITH RENT, 6 criteria):")
        lw = li_mcda_out["modes"]["with_rent"]["learned_weights"]
        for w in lw["weights"]:
            print(f"    {w['label']:10s}: {w['weight_pct']:5.2f}%")
        sup = lw["supervised_ml_demand_weights"]
        print(f"  - Supervised RF Verification (WITH RENT): Test R2={sup['test_r2']:.4f}, RMSE={sup['test_rmse']:.3f}")
        print("  - Top 5 Site Scores (WITH RENT):")
        for r in li_mcda_out["modes"]["with_rent"]["top_10"][:5]:
            print(
                f"    #{r['rank']} {r['district']}{r['li_name']} [{r['data_split']}]: score={r['score']:.2f}, "
                f"cvs500m={r['cvs_count_500m']}, bus500m={r['bus_stop_count_500m']}, "
                f"schools={r['school_count_500m']}, rent={r['est_rent_per_ping']:.0f}"
            )
        if li_500_no_rent_summary is not None:
            print(f"  - 456-Li Primary WITHOUT RENT (18 features) best model: {li_500_no_rent_summary['best_model']}")
            for m in li_500_no_rent_summary["metrics"][:3]:
                print(
                    f"    {m['model']:22s} | CV R2={m['r2_cv_mean']:+.3f} (±{m['r2_cv_std']:.3f}) "
                    f"| RMSE={m['rmse_cv_mean']:.2f} | MAE={m['mae_cv_mean']:.2f} | OOF MAPE={m['oof_mape_pct']:.1f}%"
                )
        print("  - Training-Set CRITIC Locked Weights (WITHOUT RENT, 5 criteria):")
        lw_nr = li_mcda_out["modes"]["without_rent"]["learned_weights"]
        for w in lw_nr["weights"]:
            print(f"    {w['label']:10s}: {w['weight_pct']:5.2f}%")
        sup_nr = lw_nr["supervised_ml_demand_weights"]
        print(f"  - Supervised RF Verification (WITHOUT RENT): Test R2={sup_nr['test_r2']:.4f}, RMSE={sup_nr['test_rmse']:.3f}")
        print("  - Top 5 Site Scores (WITHOUT RENT):")
        for r in li_mcda_out["modes"]["without_rent"]["top_10"][:5]:
            print(
                f"    #{r['rank']} {r['district']}{r['li_name']} [{r['data_split']}]: score={r['score']:.2f}, "
                f"cvs500m={r['cvs_count_500m']}, bus500m={r['bus_stop_count_500m']}, "
                f"schools={r['school_count_500m']}"
            )
    print(f"  - K-Means (k={kmeans_out['chosen_k']}) clusters:")
    for cp in kmeans_out["cluster_profiles"]:
        print(f"    [{cp['cluster']}] {cp['label']} ({cp['li_count']} lis) | density={cp['pop_density_mean']:,.0f}")


if __name__ == "__main__":
    main()
