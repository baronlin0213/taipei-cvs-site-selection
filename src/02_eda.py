"""Step 02: Exploratory Data Analysis (EDA) and Traditional Chinese visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "cleaned"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
WEB_DIR = PROJECT_ROOT / "outputs" / "web_ready"

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BRAND_COLORS = {
    "7-ELEVEN": "#008060",
    "全家": "#00A0E9",
    "萊爾富": "#E60012",
    "富達零售": "#8E44AD",
}


def plot_01_district_cvs_brands(cvs: pd.DataFrame) -> dict:
    ct = pd.crosstab(cvs["district"], cvs["brand"])
    for b in ["7-ELEVEN", "全家", "萊爾富", "富達零售"]:
        if b not in ct.columns:
            ct[b] = 0
    ct = ct[["7-ELEVEN", "全家", "萊爾富", "富達零售"]]
    ct["total"] = ct.sum(axis=1)
    ct = ct.sort_values("total", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    left = np.zeros(len(ct))
    for b in ["7-ELEVEN", "全家", "萊爾富", "富達零售"]:
        vals = ct[b].values
        ax.barh(ct.index, vals, left=left, label=b, color=BRAND_COLORS[b], edgecolor="white", linewidth=0.5)
        left += vals

    for i, total in enumerate(ct["total"].values):
        ax.text(total + 3, i, f"{total}", va="center", ha="left", fontsize=9, fontweight="bold", color="#2c3e50")

    ax.set_xlabel("門市數量（家）", fontsize=11)
    ax.set_title(f"台北市各行政區便利商店品牌分佈（清理後總計 {int(ct['total'].sum()):,} 家）", fontsize=14, fontweight="bold", pad=12)
    ax.legend(title="品牌", loc="lower right", frameon=True, facecolor="white")
    ax.set_xlim(0, ct["total"].max() * 1.12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_district_cvs_brands.png", dpi=150)
    plt.close(fig)

    return {
        "district_brands": [
            {
                "district": str(idx),
                "total": int(row["total"]),
                "7-ELEVEN": int(row["7-ELEVEN"]),
                "全家": int(row["全家"]),
                "萊爾富": int(row["萊爾富"]),
                "富達零售": int(row["富達零售"]),
            }
            for idx, row in ct.sort_values("total", ascending=False).iterrows()
        ]
    }


def plot_02_li_demographics_overview(li_demo: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6))

    # Left: population density histogram + KDE
    dens = li_demo["pop_density"].values
    ax = axes[0]
    ax.hist(dens, bins=30, density=True, color="#5dade2", edgecolor="white", alpha=0.75, label="直方圖")
    x_grid = np.linspace(0, dens.max(), 300)
    kde = gaussian_kde(dens)
    ax.plot(x_grid, kde(x_grid), color="#1b4f72", linewidth=2, label="KDE 密度曲線")
    median_d = float(np.median(dens))
    mean_d = float(np.mean(dens))
    ax.axvline(median_d, color="#e74c3c", linestyle="--", linewidth=1.6, label=f"中位數 {median_d:,.0f}")
    ax.axvline(mean_d, color="#f39c12", linestyle="-.", linewidth=1.6, label=f"平均值 {mean_d:,.0f}")
    ax.set_xlabel("人口密度（人 / km²）", fontsize=11)
    ax.set_ylabel("機率密度", fontsize=11)
    ax.set_title("台北市 456 里人口密度分佈", fontsize=13, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Top 15 lis by 15-64 core consumer population
    top15 = li_demo.sort_values("core_15_64", ascending=False).head(15).sort_values("core_15_64", ascending=True)
    labels = [f"{r['行政區']} {r['里名']}" for _, r in top15.iterrows()]
    ax2 = axes[1]
    bars = ax2.barh(labels, top15["core_15_64"].values, color="#2e86c1", edgecolor="white")
    for i, val in enumerate(top15["core_15_64"].values):
        ax2.text(val + 80, i, f"{val:,}", va="center", ha="left", fontsize=8.5, color="#1b2631")
    ax2.set_xlabel("15–64 歲核心消費人口數（人）", fontsize=11)
    ax2.set_title("15–64 歲核心消費客群前 15 大里別", fontsize=13, fontweight="bold")
    ax2.set_xlim(0, top15["core_15_64"].max() * 1.16)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_li_demographics_overview.png", dpi=150)
    plt.close(fig)

    return {
        "pop_density_median": round(median_d, 1),
        "pop_density_mean": round(mean_d, 1),
        "pop_density_max": round(float(dens.max()), 1),
        "top_15_core_pop_lis": [
            {
                "li_key": str(r["li_key"]),
                "district": str(r["行政區"]),
                "li_name": str(r["里名"]),
                "core_15_64": int(r["core_15_64"]),
                "population": int(r["population"]),
                "pop_density": round(float(r["pop_density"]), 1),
            }
            for _, r in top15.sort_values("core_15_64", ascending=False).iterrows()
        ],
    }


def plot_03_mrt_ridership_growth(mrt: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

    # Left: Top 15 daily ridership
    top_r = mrt.sort_values("daily_ridership", ascending=False).head(15).sort_values("daily_ridership", ascending=True)
    ax = axes[0]
    colors_r = ["#c0392b" if s == "台北車站" else "#2471a3" for s in top_r["station_name"]]
    ax.barh(top_r["station_name"], top_r["daily_ridership"] / 1000.0, color=colors_r, edgecolor="white")
    for i, val in enumerate(top_r["daily_ridership"].values / 1000.0):
        ax.text(val + 3, i, f"{val:,.1f}k", va="center", ha="left", fontsize=8.5, color="#1b2631")
    ax.set_xlabel("日均進出站人次（千人次）", fontsize=11)
    ax.set_title("台北捷運日均進出站人次前 15 名", fontsize=13, fontweight="bold")
    ax.set_xlim(0, (top_r["daily_ridership"].max() / 1000.0) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Top 15 growth rate
    top_g = mrt.sort_values("avg_growth_rate_pct", ascending=False).head(15).sort_values("avg_growth_rate_pct", ascending=True)
    ax2 = axes[1]
    highlight = {"南港軟體園區", "南港展覽館", "國父紀念館"}
    colors_g = ["#d35400" if s in highlight else "#16a085" for s in top_g["station_name"]]
    ax2.barh(top_g["station_name"], top_g["avg_growth_rate_pct"].values, color=colors_g, edgecolor="white")
    for i, val in enumerate(top_g["avg_growth_rate_pct"].values):
        ax2.text(val + 0.5, i, f"+{val:.1f}%", va="center", ha="left", fontsize=8.5, color="#1b2631")
    ax2.set_xlabel("進出站人次平均年增率（%）", fontsize=11)
    ax2.set_title("台北捷運人流成長率前 15 名（橘色為顯著爆發站點）", fontsize=13, fontweight="bold")
    ax2.set_xlim(0, top_g["avg_growth_rate_pct"].max() * 1.2)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_mrt_ridership_growth.png", dpi=150)
    plt.close(fig)

    return {
        "top_10_ridership_stations": [
            {
                "station_name": str(r["station_name"]),
                "daily_ridership": round(float(r["daily_ridership"]), 1),
                "avg_growth_rate_pct": round(float(r["avg_growth_rate_pct"]), 2),
            }
            for _, r in top_r.sort_values("daily_ridership", ascending=False).head(10).iterrows()
        ],
        "top_10_growth_stations": [
            {
                "station_name": str(r["station_name"]),
                "daily_ridership": round(float(r["daily_ridership"]), 1),
                "avg_growth_rate_pct": round(float(r["avg_growth_rate_pct"]), 2),
            }
            for _, r in top_g.sort_values("avg_growth_rate_pct", ascending=False).head(10).iterrows()
        ],
    }


def plot_04_cvs_geocoding_audit(audit: dict, rent_valid: pd.DataFrame, all_districts: list[str]) -> list[dict]:
    cvs_audit = audit["cvs_stores"]
    raw_items = [
        (cvs_audit["coord_group_size_1_stores"], "獨立精準座標", "#27ae60"),
        (cvs_audit["coord_group_size_2_stores"], "兩家共用座標", "#f1c40f"),
        (cvs_audit["coord_suspect_ge3_stores"], "疑似路段中心\n(>=3家重疊)", "#e67e22"),
        (cvs_audit["missing_coord_count"], "缺少經緯度", "#95a5a6"),
    ]
    non_zero = [(sz, lbl, col) for sz, lbl, col in raw_items if sz > 0]
    sizes = [x[0] for x in non_zero]
    labels = [f"{x[1]}\n({x[0]:,} 家)" for x in non_zero]
    colors = [x[2] for x in non_zero]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.9), gridspec_kw={"width_ratios": [1.0, 1.3]})

    ax = axes[0]
    _, _, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=130,
        colors=colors,
        pctdistance=0.68,
        wedgeprops={"edgecolor": "white", "linewidth": 1.6},
        textprops={"fontsize": 9.8},
    )
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_color("#1b2631")
    ax.set_title(
        f"超商地理編碼品質（100% 定位 / {cvs_audit['coord_suspect_pct_of_geocoded']:.1f}% 路中心重疊）",
        fontsize=12.4,
        fontweight="bold",
    )

    # Right: 12-district commercial storefront median rent (元/坪)
    dist_rows = []
    for d in all_districts:
        sub = rent_valid[rent_valid["district"] == d]["rent_per_ping"]
        if len(sub) > 0:
            dist_rows.append(
                {
                    "district": d,
                    "count": int(len(sub)),
                    "median_rent_ping": round(float(sub.median()), 1),
                    "mean_rent_ping": round(float(sub.mean()), 1),
                }
            )
        else:
            dist_rows.append(
                {
                    "district": d,
                    "count": 0,
                    "median_rent_ping": None,
                    "mean_rent_ping": None,
                }
            )

    dist_rows_sorted = sorted(
        dist_rows,
        key=lambda r: (r["median_rent_ping"] is not None, r["median_rent_ping"] or 0.0),
        reverse=True,
    )
    plot_rows = list(reversed(dist_rows_sorted))
    d_labels = [f"{r['district']} (n={r['count']})" for r in plot_rows]
    d_vals = [r["median_rent_ping"] if r["median_rent_ping"] is not None else 0.0 for r in plot_rows]
    d_colors = ["#cbd5e1" if r["count"] == 0 else "#d97706" for r in plot_rows]

    ax2 = axes[1]
    ax2.barh(d_labels, d_vals, color=d_colors, edgecolor="white")
    for i, r in enumerate(plot_rows):
        if r["median_rent_ping"] is not None:
            ax2.text(r["median_rent_ping"] + 45, i, f"{r['median_rent_ping']:,.0f} 元/坪", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1e293b")
        else:
            ax2.text(55, i, "無樣本（鄰區 IDW 推估）", va="center", ha="left", fontsize=8.5, color="#64748b")
    max_val = max(d_vals) if d_vals else 3000.0
    ax2.set_xlabel("商業店面中位數單坪租金（元 / 坪）", fontsize=11)
    ax2.set_title("台北市 12 行政區商業店面租金分佈（n=272 筆市內樣本）", fontsize=12.4, fontweight="bold")
    ax2.set_xlim(0, max_val * 1.28)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_cvs_geocoding_audit.png", dpi=150)
    plt.close(fig)
    return dist_rows_sorted


def plot_05_mrt_vs_cvs_scatter(mrt_feat: pd.DataFrame) -> dict:
    x = mrt_feat["daily_ridership"].values / 1000.0
    y = mrt_feat["cvs_count_500m"].values
    g = mrt_feat["avg_growth_rate_pct"].values

    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    sc = ax.scatter(
        x, y, c=g, cmap="RdYlGn", s=75, alpha=0.88, edgecolor="#2c3e50", linewidth=0.6, vmin=-2, vmax=22
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("進出站人次平均年增率（%）", fontsize=10)

    # Trendline (OLS on all 73 stations)
    slope, intercept = np.polyfit(x, y, 1)
    corr = float(np.corrcoef(x, y)[0, 1])
    x_line = np.linspace(0, x.max() * 1.03, 200)
    ax.plot(x_line, slope * x_line + intercept, color="#2c3e50", linestyle="--", linewidth=1.6,
            label=f"線性趨勢線 (r = {corr:.2f})")

    # Annotate key notable stations
    annotate_names = {
        "台北車站", "西門", "市政府", "中山", "忠孝復興", "南京復興", "忠孝敦化",
        "松江南京", "南港軟體園區", "南港展覽館", "國父紀念館", "士林", "公館", "松山",
    }
    # Also annotate top 3 highest CVS count
    for n in mrt_feat.sort_values("cvs_count_500m", ascending=False).head(3)["station_name"]:
        annotate_names.add(n)

    offsets = {
        "台北車站": (-45, -18),
        "西門": (-28, 10),
        "市政府": (8, -14),
        "中山": (8, 6),
        "南港軟體園區": (8, -14),
        "南港展覽館": (8, 6),
        "國父紀念館": (8, 6),
        "忠孝敦化": (-48, 8),
        "忠孝復興": (8, -14),
        "南京復興": (8, 6),
    }
    for _, r in mrt_feat.iterrows():
        nm = r["station_name"]
        if nm in annotate_names:
            dx, dy = offsets.get(nm, (6, 6))
            ax.annotate(
                nm,
                (r["daily_ridership"] / 1000.0, r["cvs_count_500m"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#1b2631",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.72},
            )

    ax.set_xlabel("捷運站日均進出站人次（千人次）", fontsize=11)
    ax.set_ylabel("500 公尺出入口聯集環域內超商數（家）", fontsize=11)
    ax.set_title("台北捷運站日均人流 vs 500m 環域超商數（色彩為年增率）", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor="white")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_mrt_vs_cvs_scatter.png", dpi=150)
    plt.close(fig)

    return {
        "mrt_ridership_vs_cvs500m_pearson_r": round(corr, 4),
        "mrt_ridership_vs_cvs500m_slope_per_1k": round(float(slope), 4),
    }


def plot_06_li_age_correlation(li_demo: pd.DataFrame) -> dict:
    cols = [
        ("population", "總人口數"),
        ("pop_density", "人口密度"),
        ("core_15_64_ratio", "核心消費比(15-64)"),
        ("young_adult_ratio", "青壯年比(20-39)"),
        ("senior_ratio", "高齡比(65+)"),
        ("mean_age", "平均年齡"),
        ("aging_index", "老化指數"),
    ]
    corr_df = li_demo[[c for c, _ in cols]].corr()
    labels = [lbl for _, lbl in cols]

    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    im = ax.imshow(corr_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("皮爾森相關係數 (r)", fontsize=10)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_df.values[i, j]
            text_color = "white" if abs(val) > 0.65 else "#1b2631"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9.5, fontweight="bold")

    ax.set_title("台北市 456 里人口結構特徵相關係數矩陣", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_li_age_correlation.png", dpi=150)
    plt.close(fig)

    return {"correlation_columns": labels}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)

    cvs = pd.read_csv(CLEAN_DIR / "cvs_stores_clean.csv")
    li_demo = pd.read_csv(CLEAN_DIR / "li_demographics.csv")
    mrt = pd.read_csv(CLEAN_DIR / "mrt_stations.csv")
    mrt_feat = pd.read_csv(PROC_DIR / "mrt_catchment_features.csv")
    schools = pd.read_csv(CLEAN_DIR / "schools_clean.csv")
    bus_stops = pd.read_csv(CLEAN_DIR / "bus_stops_clean.csv")
    bus_valid = bus_stops[bus_stops["in_taipei_polygon"] == True].copy()
    li_feat_path = PROC_DIR / "li_spatial_features.csv"
    rent = pd.read_csv(CLEAN_DIR / "commercial_rent_clean.csv")
    rent_valid = rent[rent["in_taipei_polygon"] == True].copy()
    all_districts = sorted(li_demo["行政區"].unique().tolist())

    with open(CLEAN_DIR / "data_quality_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)

    summary = {}
    summary.update(plot_01_district_cvs_brands(cvs))
    summary.update(plot_02_li_demographics_overview(li_demo))
    summary.update(plot_03_mrt_ridership_growth(mrt))
    district_rent_summary = plot_04_cvs_geocoding_audit(audit, rent_valid, all_districts)
    summary.update(plot_05_mrt_vs_cvs_scatter(mrt_feat))
    summary.update(plot_06_li_age_correlation(li_demo))

    summary["geocoding_audit"] = {
        "has_coord_count": audit["cvs_stores"]["has_coord_count"],
        "missing_coord_count": audit["cvs_stores"]["missing_coord_count"],
        "unique_coord_points": audit["cvs_stores"]["unique_coord_points"],
        "coord_group_size_1_stores": audit["cvs_stores"]["coord_group_size_1_stores"],
        "coord_group_size_2_stores": audit["cvs_stores"]["coord_group_size_2_stores"],
        "coord_suspect_ge3_stores": audit["cvs_stores"]["coord_suspect_ge3_stores"],
        "coord_suspect_pct_of_geocoded": audit["cvs_stores"]["coord_suspect_pct_of_geocoded"],
    }
    summary["school_type_counts"] = {k: int(v) for k, v in schools["school_type"].value_counts().items()}
    summary["district_rent_summary"] = district_rent_summary

    bus_r = None
    if li_feat_path.exists():
        li_feat = pd.read_csv(li_feat_path)
        if "bus_stop_count_500m" in li_feat.columns and "cvs_count_500m" in li_feat.columns:
            bus_r = round(float(li_feat["bus_stop_count_500m"].corr(li_feat["cvs_count_500m"])), 4)
    bus_dist_vc = bus_valid["district"].value_counts().to_dict()
    summary["bus_stops_summary"] = {
        "total_stops": int(len(bus_valid)),
        "unique_names": int(bus_valid["stop_name"].nunique()),
        "district_counts": {k: int(v) for k, v in sorted(bus_dist_vc.items(), key=lambda x: x[1], reverse=True)},
        "bus_500m_vs_cvs500m_pearson_r": bus_r,
    }

    out_json = WEB_DIR / "eda_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, allow_nan=False, indent=2)

    print("[02_eda] Done! Generated 6 figures in outputs/figures/ and eda_summary.json.")
    print(f"  - Pearson r (MRT daily ridership vs 500m CVS count): {summary['mrt_ridership_vs_cvs500m_pearson_r']}")
    print(f"  - Pop density median={summary['pop_density_median']:,.0f}, mean={summary['pop_density_mean']:,.0f}")


if __name__ == "__main__":
    main()
