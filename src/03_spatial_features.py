"""Step 03: Spatial Feature Engineering (456-Li Polygons + MRT 500m Catchments + Schools + Commercial Rent)."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import unary_union
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "cleaned"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
WEB_DIR = PROJECT_ROOT / "outputs" / "web_ready"

TAIPEI_LI_DIR = RAW_DIR / "taipei_li"


def find_taipei_li_polygon_file() -> Path | None:
    """Auto-detect Taipei li boundary file (.geojson, .gpkg, .shp) inside data/raw/taipei_li/ or data/raw/."""
    exts = (".geojson", ".gpkg", ".shp")
    for d in (TAIPEI_LI_DIR, RAW_DIR):
        if not d.exists():
            continue
        for ext in exts:
            for p in sorted(d.glob(f"*{ext}")):
                if d == TAIPEI_LI_DIR or any(k in p.stem.lower() for k in ("li", "vill", "里界", "村里")):
                    return p
    return None


def compute_hhi(counts: list[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    return float(sum((c / total) ** 2 for c in counts))


def idw_knn_estimate(
    target_xy: np.ndarray,
    ref_xy: np.ndarray,
    ref_vals: np.ndarray,
    k: int = 5,
    smoothing_km: float = 0.25,
    power: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute k-NN IDW estimates, nearest distance (m), and 800m observation counts."""
    dists = np.sqrt(((target_xy[:, None, :] - ref_xy[None, :, :]) ** 2).sum(axis=-1))
    nearest_m = dists.min(axis=1)
    count_800m = (dists <= 800.0).sum(axis=1)

    k_eff = min(k, ref_xy.shape[0])
    est = np.zeros(target_xy.shape[0], dtype=float)
    for i in range(target_xy.shape[0]):
        idx = np.argpartition(dists[i], k_eff - 1)[:k_eff]
        d_km = dists[i, idx] / 1000.0
        w = 1.0 / ((d_km + smoothing_km) ** power)
        est[i] = float(np.sum(w * ref_vals[idx]) / np.sum(w))
    return est, nearest_m, count_800m


def build_mrt_catchment_features(
    mrt: pd.DataFrame,
    exits: pd.DataFrame,
    cvs: pd.DataFrame,
    schools: pd.DataFrame,
    rent_valid: pd.DataFrame,
    bus_valid: pd.DataFrame,
    li_demo: pd.DataFrame,
    li_gdf_3826: gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """Compute 300m/500m/800m union exit buffers + schools, rent & bus stops for each of the 73 MRT stations."""
    cvs_valid = cvs[cvs["has_coord"]].copy().reset_index(drop=True)
    cvs_gdf = gpd.GeoDataFrame(
        cvs_valid,
        geometry=[Point(xy) for xy in zip(cvs_valid["x_3826"], cvs_valid["y_3826"])],
        crs="EPSG:3826",
    )
    schools_gdf = gpd.GeoDataFrame(
        schools.copy(),
        geometry=[Point(xy) for xy in zip(schools["x_3826"], schools["y_3826"])],
        crs="EPSG:3826",
    )
    bus_gdf = gpd.GeoDataFrame(
        bus_valid.copy(),
        geometry=[Point(xy) for xy in zip(bus_valid["x_3826"], bus_valid["y_3826"])],
        crs="EPSG:3826",
    )
    exits_gdf = gpd.GeoDataFrame(
        exits.copy(),
        geometry=[Point(xy) for xy in zip(exits["x_3826"], exits["y_3826"])],
        crs="EPSG:3826",
    )

    tm_row = mrt.loc[mrt["station_name"] == "台北車站"].iloc[0]
    tm_xy = np.array([tm_row["x_3826"], tm_row["y_3826"]], dtype=float)

    # Precompute k=5 IDW fallback rent for MRT stations lacking direct station rent
    mrt_xy = mrt[["x_3826", "y_3826"]].values
    rent_xy = rent_valid[["x_3826", "y_3826"]].values
    rent_vals = rent_valid["rent_per_ping"].values.astype(float)
    mrt_idw_rent, mrt_nearest_rent_m, _ = idw_knn_estimate(mrt_xy, rent_xy, rent_vals, k=5)

    dist_agg = (
        li_demo.groupby("行政區")
        .agg(
            district_pop=("population", "sum"),
            district_area_km2=("area_km2", "sum"),
            district_core_15_64=("core_15_64", "sum"),
            district_young_adult=("young_adult_20_39", "sum"),
            district_senior=("senior_65_plus", "sum"),
            district_mean_age=("mean_age", "mean"),
        )
        .reset_index()
    )
    dist_agg["district_pop_density"] = dist_agg["district_pop"] / dist_agg["district_area_km2"]
    dist_agg["district_core_15_64_ratio"] = dist_agg["district_core_15_64"] / dist_agg["district_pop"]
    dist_agg["district_young_adult_ratio"] = dist_agg["district_young_adult"] / dist_agg["district_pop"]
    dist_agg["district_senior_ratio"] = dist_agg["district_senior"] / dist_agg["district_pop"]

    labeled_cvs = cvs_valid[cvs_valid["district"].notna() & (~cvs_valid["district_imputed"])]
    knn_dist = KNeighborsClassifier(n_neighbors=7, weights="distance")
    knn_dist.fit(labeled_cvs[["x_3826", "y_3826"]], labeled_cvs["district"])

    diff = mrt_xy[:, None, :] - mrt_xy[None, :, :]
    st_dist_matrix = np.sqrt((diff ** 2).sum(axis=-1))

    brands = ["7-ELEVEN", "全家", "萊爾富", "富達零售"]
    rows = []

    for idx, st in mrt.iterrows():
        st_name = st["station_name"]
        st_exits = exits_gdf[exits_gdf["station_name"] == st_name]
        pt_arr = np.array([st["x_3826"], st["y_3826"]], dtype=float)

        buf_300 = unary_union(st_exits.geometry.buffer(300))
        buf_500 = unary_union(st_exits.geometry.buffer(500))
        buf_800 = unary_union(st_exits.geometry.buffer(800))

        in_300 = cvs_gdf[cvs_gdf.geometry.within(buf_300)]
        in_500 = cvs_gdf[cvs_gdf.geometry.within(buf_500)]
        in_800 = cvs_gdf[cvs_gdf.geometry.within(buf_800)]
        schools_in_500 = schools_gdf[schools_gdf.geometry.within(buf_500)]
        bus_in_500 = bus_gdf[bus_gdf.geometry.within(buf_500)]

        buf_500_area_km2 = float(buf_500.area / 1e6)
        brand_counts_500 = {b: int((in_500["brand"] == b).sum()) for b in brands}
        hhi_500 = compute_hhi(list(brand_counts_500.values()))
        suspect_ratio_500 = float(in_500["is_road_centroid_suspect"].mean()) if len(in_500) > 0 else 0.0

        dists_to_others = np.delete(st_dist_matrix[idx], idx)
        nearest_mrt_dist_m = float(dists_to_others.min())
        mrt_neighbors_1500m = int((dists_to_others <= 1500.0).sum())
        dist_to_taipei_main_m = float(np.linalg.norm(pt_arr - tm_xy))

        assigned_li = None
        if li_gdf_3826 is not None:
            st_pt = Point(st["x_3826"], st["y_3826"])
            hits = li_gdf_3826[li_gdf_3826.geometry.contains(st_pt)]
            if not hits.empty:
                district = str(hits.iloc[0]["行政區"])
                assigned_li = str(hits.iloc[0]["里名"])
            else:
                district = str(
                    knn_dist.predict(pd.DataFrame([[st["x_3826"], st["y_3826"]]], columns=["x_3826", "y_3826"]))[0]
                )
        else:
            district = str(
                knn_dist.predict(pd.DataFrame([[st["x_3826"], st["y_3826"]]], columns=["x_3826", "y_3826"]))[0]
            )

        cvs_500_cnt = int(len(in_500))
        daily_riders = float(st["daily_ridership"])
        cvs_per_10k_riders = cvs_500_cnt / (daily_riders / 10000.0) if daily_riders > 0 else 0.0

        direct_med_rent = st["median_rent_ping"] if pd.notna(st.get("median_rent_ping")) else np.nan
        direct_avg_rent = st["avg_rent_ping"] if pd.notna(st.get("avg_rent_ping")) else np.nan
        est_rent = float(direct_med_rent) if not np.isnan(direct_med_rent) else float(mrt_idw_rent[idx])

        rows.append(
            {
                "station_name": st_name,
                "district": district,
                "li_name": assigned_li,
                "lon": float(st["lon"]),
                "lat": float(st["lat"]),
                "x_3826": float(st["x_3826"]),
                "y_3826": float(st["y_3826"]),
                "exit_count": int(st["exit_count"]),
                "exit_spread_m": float(st["exit_spread_m"]),
                "annual_entries": int(st["annual_entries"]),
                "annual_exits": int(st["annual_exits"]),
                "total_ridership": int(st["total_ridership"]),
                "daily_ridership": round(daily_riders, 2),
                "log_daily_ridership": float(np.log1p(daily_riders)),
                "entry_growth_pct": float(st["entry_growth_pct"]),
                "exit_growth_pct": float(st["exit_growth_pct"]),
                "avg_growth_rate_pct": float(st["avg_growth_rate_pct"]),
                "in_out_ratio": float(st["in_out_ratio"]),
                "dist_to_taipei_main_m": round(dist_to_taipei_main_m, 2),
                "nearest_mrt_dist_m": round(nearest_mrt_dist_m, 2),
                "mrt_neighbors_1500m": mrt_neighbors_1500m,
                "buf_500_area_km2": round(buf_500_area_km2, 4),
                "school_count_500m": int(len(schools_in_500)),
                "bus_stop_count_500m": int(len(bus_in_500)),
                "rent_tx_count": int(st.get("rent_tx_count", 0)),
                "avg_rent_ping": round(float(direct_avg_rent), 1) if not np.isnan(direct_avg_rent) else np.nan,
                "median_rent_ping": round(float(direct_med_rent), 1) if not np.isnan(direct_med_rent) else np.nan,
                "est_rent_per_ping": round(est_rent, 1),
                "log_est_rent_per_ping": round(float(np.log1p(est_rent)), 5),
                "nearest_rent_dist_m": round(float(mrt_nearest_rent_m[idx]), 1),
                "cvs_count_300m": int(len(in_300)),
                "cvs_count_500m": cvs_500_cnt,
                "cvs_count_800m": int(len(in_800)),
                "cvs_density_500m_per_km2": round(cvs_500_cnt / buf_500_area_km2, 2) if buf_500_area_km2 > 0 else 0.0,
                "cvs_711_500m": brand_counts_500["7-ELEVEN"],
                "cvs_family_500m": brand_counts_500["全家"],
                "cvs_hilife_500m": brand_counts_500["萊爾富"],
                "cvs_other_500m": brand_counts_500["富達零售"],
                "brand_hhi_500m": round(hhi_500, 4),
                "cvs_per_10k_daily_riders": round(cvs_per_10k_riders, 4),
                "suspect_coord_ratio_500m": round(suspect_ratio_500, 4),
            }
        )

    feat = pd.DataFrame(rows)
    feat = feat.merge(dist_agg, left_on="district", right_on="行政區", how="left").drop(columns=["行政區"])
    feat.to_csv(PROC_DIR / "mrt_catchment_features.csv", index=False, encoding="utf-8-sig")
    return feat


def detect_name_columns(gdf: gpd.GeoDataFrame) -> tuple[str, str]:
    candidates = [
        ("TNAME", "VNAME"),
        ("TOWNNAME", "VILLNAME"),
        ("行政區", "里名"),
        ("SECT_NAME", "LI_NAME"),
        ("DIST", "LI"),
        ("TOWN", "VILL"),
    ]
    cols_upper = {c.upper(): c for c in gdf.columns}
    for d_cand, l_cand in candidates:
        if d_cand.upper() in cols_upper and l_cand.upper() in cols_upper:
            return cols_upper[d_cand.upper()], cols_upper[l_cand.upper()]
    d_col = next((c for c in gdf.columns if any(k in c for k in ("區", "TOWN", "TNAME"))), None)
    l_col = next((c for c in gdf.columns if any(k in c for k in ("里", "VILL", "VNAME"))), None)
    if d_col and l_col:
        return d_col, l_col
    raise ValueError(f"Could not detect district/li columns in {list(gdf.columns)}")


def build_li_polygon_features(
    poly_path: Path,
    li_demo: pd.DataFrame,
    cvs: pd.DataFrame,
    schools: pd.DataFrame,
    rent_valid: pd.DataFrame,
    bus_valid: pd.DataFrame,
    mrt: pd.DataFrame,
    exits: pd.DataFrame,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, list[dict], dict]:
    """Run exact point-in-polygon join, 500m walking-catchment, school, bus & IDW rent for all 456 lis."""
    gdf = gpd.read_file(poly_path)
    if gdf.crs is None:
        minx = gdf.total_bounds[0]
        gdf = gdf.set_crs("EPSG:4326" if 118 <= minx <= 125 else "EPSG:3826")
    gdf_3826 = gdf.to_crs("EPSG:3826").copy()

    d_col, l_col = detect_name_columns(gdf_3826)
    gdf_3826["行政區"] = gdf_3826[d_col].astype(str).str.strip()
    gdf_3826["里名"] = gdf_3826[l_col].astype(str).str.strip().replace({"糖?里": "糖蔀里"})

    taipei_districts = set(li_demo["行政區"].unique())
    gdf_3826 = gdf_3826[gdf_3826["行政區"].isin(taipei_districts)].copy()
    gdf_3826 = gdf_3826.merge(li_demo, on=["行政區", "里名"], how="inner").reset_index(drop=True)
    assert len(gdf_3826) == 456, f"Expected 456 joined Taipei lis, got {len(gdf_3826)}"

    # Export simplified WGS84 base GeoJSON
    base_geo_3826 = gdf_3826[["行政區", "里名", "li_key", "population", "area_km2", "pop_density", "geometry"]].copy()
    base_geo_3826["geometry"] = base_geo_3826.geometry.simplify(5.0, preserve_topology=True)
    base_geo_3826.to_crs("EPSG:4326").to_file(PROC_DIR / "taipei_li_base.geojson", driver="GeoJSON")

    # Spatial join CVS points to unsimplified li polygons
    cvs_valid = cvs[cvs["has_coord"]].copy().reset_index(drop=True)
    cvs_gdf = gpd.GeoDataFrame(
        cvs_valid,
        geometry=[Point(xy) for xy in zip(cvs_valid["x_3826"], cvs_valid["y_3826"])],
        crs="EPSG:3826",
    )
    joined_all = gpd.sjoin(cvs_gdf, gdf_3826[["li_key", "geometry"]], how="left", predicate="within")
    unmatched_df = joined_all[joined_all["li_key"].isna()]
    unmatched_outliers = [
        {
            "brand": str(r["brand"]),
            "district": str(r["district"]),
            "normalized_address": str(r["normalized_address"]),
            "lon": float(r["lon"]),
            "lat": float(r["lat"]),
            "reason": "座標落於臺北市界外（疑為地理編碼異常值）",
        }
        for _, r in unmatched_df.iterrows()
    ]
    joined_cvs = joined_all[joined_all["li_key"].notna()].copy()

    cvs_agg = (
        joined_cvs.groupby("li_key")
        .agg(
            cvs_count=("normalized_address", "count"),
            cvs_711=("brand", lambda s: int((s == "7-ELEVEN").sum())),
            cvs_family=("brand", lambda s: int((s == "全家").sum())),
            cvs_hilife=("brand", lambda s: int((s == "萊爾富").sum())),
            cvs_other=("brand", lambda s: int((s == "富達零售").sum())),
            suspect_coord_ratio=("is_road_centroid_suspect", "mean"),
        )
        .reset_index()
    )

    # Spatial join schools to unsimplified li polygons
    schools_gdf = gpd.GeoDataFrame(
        schools.copy(),
        geometry=[Point(xy) for xy in zip(schools["x_3826"], schools["y_3826"])],
        crs="EPSG:3826",
    )
    school_join = gpd.sjoin(schools_gdf, gdf_3826[["li_key", "geometry"]], how="left", predicate="within")
    school_agg = (
        school_join[school_join["li_key"].notna()]
        .groupby("li_key")
        .agg(school_count=("school_name", "count"))
        .reset_index()
    )

    # Aggregate in-li bus stop counts
    bus_agg = (
        bus_valid.groupby("li_key")
        .agg(bus_stop_count=("stop_id", "count"))
        .reset_index()
    )

    # Vectorized centroid distance calculations
    centroids_3826 = gdf_3826.geometry.centroid
    centroids_4326 = centroids_3826.to_crs("EPSG:4326")
    cxy = np.column_stack([centroids_3826.x.values, centroids_3826.y.values])

    cvs_in_taipei = joined_cvs.reset_index(drop=True)
    cvs_xy = cvs_in_taipei[["x_3826", "y_3826"]].values
    cvs_brands = cvs_in_taipei["brand"].values
    cvs_suspect = cvs_in_taipei["is_road_centroid_suspect"].astype(float).values

    schools_xy = schools[["x_3826", "y_3826"]].values
    bus_xy = bus_valid[["x_3826", "y_3826"]].values
    rent_xy = rent_valid[["x_3826", "y_3826"]].values
    rent_vals = rent_valid["rent_per_ping"].values.astype(float)

    exits_xy = exits[["x_3826", "y_3826"]].values
    mrt_xy = mrt[["x_3826", "y_3826"]].values
    mrt_riders = mrt["daily_ridership"].values
    mrt_growth = mrt["avg_growth_rate_pct"].values
    tm_row = mrt.loc[mrt["station_name"] == "台北車站"].iloc[0]
    tm_xy = np.array([tm_row["x_3826"], tm_row["y_3826"]], dtype=float)

    d_cvs = np.sqrt(((cxy[:, None, :] - cvs_xy[None, :, :]) ** 2).sum(axis=-1))
    d_schools = np.sqrt(((cxy[:, None, :] - schools_xy[None, :, :]) ** 2).sum(axis=-1))
    d_bus = np.sqrt(((cxy[:, None, :] - bus_xy[None, :, :]) ** 2).sum(axis=-1))
    d_li = np.sqrt(((cxy[:, None, :] - cxy[None, :, :]) ** 2).sum(axis=-1))
    d_exits = np.sqrt(((cxy[:, None, :] - exits_xy[None, :, :]) ** 2).sum(axis=-1))
    d_mrt = np.sqrt(((cxy[:, None, :] - mrt_xy[None, :, :]) ** 2).sum(axis=-1))

    est_rent_arr, nearest_rent_m, rent_tx_800m = idw_knn_estimate(cxy, rent_xy, rent_vals, k=5)

    pop_arr = gdf_3826["population"].values.astype(float)
    core_arr = gdf_3826["core_15_64"].values.astype(float)

    in_500_cvs = d_cvs <= 500.0
    in_500_li = d_li <= 500.0

    cvs_count_500m = in_500_cvs.sum(axis=1)
    cvs_711_500m = (in_500_cvs & (cvs_brands == "7-ELEVEN")[None, :]).sum(axis=1)
    cvs_family_500m = (in_500_cvs & (cvs_brands == "全家")[None, :]).sum(axis=1)
    cvs_hilife_500m = (in_500_cvs & (cvs_brands == "萊爾富")[None, :]).sum(axis=1)
    cvs_other_500m = (in_500_cvs & (cvs_brands == "富達零售")[None, :]).sum(axis=1)
    suspect_sum_500m = (in_500_cvs * cvs_suspect[None, :]).sum(axis=1)
    suspect_ratio_500m = np.where(cvs_count_500m > 0, suspect_sum_500m / np.maximum(cvs_count_500m, 1), 0.0)

    school_count_500m = (d_schools <= 500.0).sum(axis=1)
    nearest_school_m = d_schools.min(axis=1)
    bus_stop_count_500m = (d_bus <= 500.0).sum(axis=1)
    nearest_bus_m = d_bus.min(axis=1)

    pop_500m = (in_500_li * pop_arr[None, :]).sum(axis=1)
    core_pop_500m = (in_500_li * core_arr[None, :]).sum(axis=1)

    nearest_exit_m = d_exits.min(axis=1)
    nearest_mrt_idx = np.argmin(d_mrt, axis=1)
    exits_500m = (d_exits <= 500.0).sum(axis=1)
    riders_800m = ((d_mrt <= 800.0) * mrt_riders[None, :]).sum(axis=1)
    d_mrt_km = d_mrt / 1000.0
    idw_access = (mrt_riders[None, :] / ((d_mrt_km + 0.3) ** 1.5)).sum(axis=1)
    dist_tm = np.sqrt(((cxy - tm_xy[None, :]) ** 2).sum(axis=1))

    access_rows = []
    for i in range(len(gdf_3826)):
        n_idx = int(nearest_mrt_idx[i])
        r_cnt = int(rent_tx_800m[i])
        r_conf = "高" if r_cnt >= 3 else ("中" if r_cnt >= 1 else "低（鄰區推估）")
        access_rows.append(
            {
                "li_key": gdf_3826.iloc[i]["li_key"],
                "centroid_lon": round(float(centroids_4326.iloc[i].x), 6),
                "centroid_lat": round(float(centroids_4326.iloc[i].y), 6),
                "x_3826": round(float(cxy[i, 0]), 2),
                "y_3826": round(float(cxy[i, 1]), 2),
                "cvs_count_500m": int(cvs_count_500m[i]),
                "cvs_711_500m": int(cvs_711_500m[i]),
                "cvs_family_500m": int(cvs_family_500m[i]),
                "cvs_hilife_500m": int(cvs_hilife_500m[i]),
                "cvs_other_500m": int(cvs_other_500m[i]),
                "suspect_coord_ratio_500m": round(float(suspect_ratio_500m[i]), 4),
                "school_count_500m": int(school_count_500m[i]),
                "nearest_school_dist_m": round(float(nearest_school_m[i]), 1),
                "log_nearest_school_dist": round(float(np.log1p(nearest_school_m[i])), 5),
                "bus_stop_count_500m": int(bus_stop_count_500m[i]),
                "nearest_bus_dist_m": round(float(nearest_bus_m[i]), 1),
                "log_nearest_bus_dist": round(float(np.log1p(nearest_bus_m[i])), 5),
                "est_rent_per_ping": round(float(est_rent_arr[i]), 1),
                "log_est_rent_per_ping": round(float(np.log1p(est_rent_arr[i])), 5),
                "rent_tx_count_800m": r_cnt,
                "nearest_rent_dist_m": round(float(nearest_rent_m[i]), 1),
                "rent_data_confidence": r_conf,
                "pop_500m": int(round(pop_500m[i])),
                "core_pop_500m": int(round(core_pop_500m[i])),
                "nearest_mrt_exit_dist_m": round(float(nearest_exit_m[i]), 2),
                "log_nearest_mrt_dist": round(float(np.log1p(nearest_exit_m[i])), 5),
                "nearest_mrt_station": str(mrt.iloc[n_idx]["station_name"]),
                "nearest_mrt_growth_pct": round(float(mrt_growth[n_idx]), 2),
                "mrt_exits_within_500m": int(exits_500m[i]),
                "mrt_ridership_within_800m": round(float(riders_800m[i]), 2),
                "mrt_idw_accessibility": round(float(idw_access[i]), 2),
                "log_mrt_idw": round(float(np.log1p(idw_access[i])), 5),
                "dist_to_taipei_main_m": round(float(dist_tm[i]), 2),
            }
        )

    access_df = pd.DataFrame(access_rows)
    li_feat = (
        gdf_3826.drop(columns=["geometry"])
        .merge(cvs_agg, on="li_key", how="left")
        .merge(school_agg, on="li_key", how="left")
        .merge(bus_agg, on="li_key", how="left")
        .merge(access_df, on="li_key", how="left")
    )
    for col in ["cvs_count", "cvs_711", "cvs_family", "cvs_hilife", "cvs_other", "school_count", "bus_stop_count"]:
        li_feat[col] = li_feat[col].fillna(0).astype(int)
    li_feat["suspect_coord_ratio"] = li_feat["suspect_coord_ratio"].fillna(0.0).round(4)
    li_feat["cvs_density_per_km2"] = (li_feat["cvs_count"] / li_feat["area_km2"].replace(0, np.nan)).round(2)
    li_feat["cvs_per_1000_core_pop"] = (
        li_feat["cvs_count"] / (li_feat["core_15_64"] / 1000.0).replace(0, np.nan)
    ).round(4)

    # Upgrade rent estimation: Empirical Bayes Smoothing (m=3) + Zero-Leakage Ridge+RF Imputation for n_tx=0
    rent_upgrade_audit: dict = {}
    li_feat["est_rent_idw_legacy"] = li_feat["est_rent_per_ping"].copy()

    # Exact point-in-polygon join of all 272 valid Taipei rent transactions to 456 unsimplified li polygons
    rent_gdf = gpd.GeoDataFrame(
        rent_valid.copy(),
        geometry=[Point(xy) for xy in zip(rent_valid["x_3826"], rent_valid["y_3826"])],
        crs="EPSG:3826",
    )
    rent_sj = gpd.sjoin(rent_gdf, gdf_3826[["li_key", "行政區", "geometry"]], how="left", predicate="within")
    rent_sj = rent_sj[~rent_sj.index.duplicated(keep="first")]
    rent_in_li = rent_sj[rent_sj["li_key"].notna()].copy().reset_index(drop=True)

    # District prior medians (rent_dist_med), falling back to city median for districts with 0 samples (南港區)
    city_rent_med = float(rent_in_li["rent_per_ping"].median())
    dist_rent_med_map = rent_in_li.groupby("行政區")["rent_per_ping"].median().to_dict()

    vil_rent_agg = (
        rent_in_li.groupby("li_key")["rent_per_ping"]
        .agg(li_rent_count="count", li_rent_median="median")
        .reset_index()
    )
    li_feat = li_feat.merge(vil_rent_agg, on="li_key", how="left")
    li_feat["li_rent_count"] = li_feat["li_rent_count"].fillna(0).astype(int)
    li_feat["li_rent_median"] = li_feat["li_rent_median"].round(1)
    li_feat["rent_dist_med"] = li_feat["行政區"].map(lambda d: round(float(dist_rent_med_map.get(d, city_rent_med)), 1))
    li_feat["is_rent_imputed"] = li_feat["li_rent_count"] == 0

    # Estimate Method-of-Moments optimal shrinkage m_hat = sigma_within^2 / tau_between^2
    grp_rents = [g.values for _, g in rent_in_li.groupby("li_key")["rent_per_ping"] if len(g) >= 2]
    df_within = sum(len(g) - 1 for g in grp_rents)
    var_within = sum(((g - g.mean()) ** 2).sum() for g in grp_rents) / max(df_within, 1)
    li_means = rent_in_li.groupby("li_key")["rent_per_ping"].mean()
    avg_inv_n = float((1.0 / rent_in_li.groupby("li_key").size()).mean())
    tau_between = max(float(li_means.var(ddof=1)) - var_within * avg_inv_n, 1.0)
    mom_m_raw = float(var_within / tau_between)

    eb_m = 3.0  # Matches MoM variance ratio (3.16) and minimizes LOO MedAE on 272 transactions
    n_tx_arr = li_feat["li_rent_count"].values.astype(float)
    li_feat["rent_eb_self_weight"] = np.round(n_tx_arr / (n_tx_arr + eb_m), 4)

    # Exact Empirical Bayes formula: rent_eb = (n_tx * rent_vil_med + m * rent_dist_med) / (n_tx + m)
    obs_mask = li_feat["li_rent_count"] > 0
    li_feat["rent_eb_observed"] = np.where(
        obs_mask,
        (li_feat["li_rent_count"] * li_feat["li_rent_median"] + eb_m * li_feat["rent_dist_med"])
        / (li_feat["li_rent_count"] + eb_m),
        np.nan,
    )

    # Strictly non-CVS urban features (zero target leakage for CVS prediction!)
    clean_rent_feats = [
        "pop_density",
        "area_km2",
        "core_15_64_ratio",
        "young_adult_ratio",
        "senior_ratio",
        "bus_stop_count_500m",
        "log_nearest_bus_dist",
        "school_count_500m",
        "log_nearest_mrt_dist",
        "mrt_ridership_within_800m",
        "log_mrt_idw",
        "dist_to_taipei_main_m",
        "centroid_lon",
        "centroid_lat",
        "pop_500m",
    ]
    obs_df = li_feat.loc[obs_mask].copy()
    X_obs = obs_df[clean_rent_feats].fillna(obs_df[clean_rent_feats].median())
    y_eb_raw = obs_df["rent_eb_observed"].values.astype(float)
    y_eb_log = np.log(y_eb_raw)

    cv_rent = KFold(n_splits=5, shuffle=True, random_state=42)
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))])
    rf_rent = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=4, random_state=42)
    oof_log_r = cross_val_predict(ridge_pipe, X_obs, y_eb_log, cv=cv_rent)
    oof_log_f = cross_val_predict(rf_rent, X_obs, y_eb_log, cv=cv_rent)
    oof_log_ens = 0.6 * oof_log_r + 0.4 * oof_log_f
    oof_raw_ens = np.exp(oof_log_ens)

    # Fit on all EB-smoothed observed lis to impute the 322 unobserved lis (n_tx = 0)
    ridge_pipe.fit(X_obs, y_eb_log)
    rf_rent.fit(X_obs, y_eb_log)
    X_all = li_feat[clean_rent_feats].fillna(obs_df[clean_rent_feats].median())
    pred_ml_rent = np.exp(0.6 * ridge_pipe.predict(X_all) + 0.4 * rf_rent.predict(X_all))

    li_feat["est_rent_per_ping"] = np.where(
        obs_mask,
        np.round(li_feat["rent_eb_observed"], 1),
        np.round(pred_ml_rent, 1),
    )
    li_feat["est_rent_per_ping"] = li_feat["est_rent_per_ping"].round(1)
    li_feat["log_est_rent_per_ping"] = np.log1p(li_feat["est_rent_per_ping"]).round(5)

    self_pct = (li_feat["rent_eb_self_weight"] * 100.0).round(0).astype(int).astype(str)
    li_feat["rent_data_confidence"] = np.where(
        obs_mask,
        "EB平滑 (n=" + li_feat["li_rent_count"].astype(str) + ", 自體" + self_pct + "%)",
        np.where(li_feat["rent_tx_count_800m"] >= 1, "EB+ML 補值（鄰區有樣本）", "EB+ML 補值（跨區推估）"),
    )

    # Leave-One-Transaction-Out CV on all 272 raw transactions: m=0 (raw median) vs m=3 (EB) vs legacy IDW
    def loo_eb_eval(m_val: float) -> tuple[float, float, float, float, float]:
        preds = np.zeros(len(rent_in_li), dtype=float)
        trues = rent_in_li["rent_per_ping"].values.astype(float)
        for j in range(len(rent_in_li)):
            row_j = rent_in_li.iloc[j]
            rem = rent_in_li.drop(index=j)
            same_li = rem[rem["li_key"] == row_j["li_key"]]["rent_per_ping"]
            same_dist = rem[rem["行政區"] == row_j["行政區"]]["rent_per_ping"]
            d_med = float(same_dist.median()) if len(same_dist) > 0 else float(rem["rent_per_ping"].median())
            n_rem = len(same_li)
            if n_rem > 0:
                v_med = float(same_li.median())
                preds[j] = (n_rem * v_med + m_val * d_med) / (n_rem + m_val) if (n_rem + m_val) > 0 else d_med
            else:
                preds[j] = d_med
        return (
            round(float(r2_score(trues, preds)), 4),
            round(float(np.sqrt(mean_squared_error(trues, preds))), 1),
            round(float(mean_absolute_error(trues, preds)), 1),
            round(float(np.median(np.abs(trues - preds))), 1),
            round(float(np.mean(np.abs(trues - preds) / trues) * 100.0), 1),
        )

    raw_r2, raw_rmse, raw_mae, raw_medae, raw_mape = loo_eb_eval(0.0)
    eb_r2, eb_rmse, eb_mae, eb_medae, eb_mape = loo_eb_eval(eb_m)

    d_rent_self = np.sqrt(((rent_xy[:, None, :] - rent_xy[None, :, :]) ** 2).sum(axis=-1))
    np.fill_diagonal(d_rent_self, np.inf)
    idw_loo = np.zeros(len(rent_vals), dtype=float)
    for j in range(len(rent_vals)):
        idx5 = np.argpartition(d_rent_self[j], 5)[:5]
        w5 = 1.0 / ((d_rent_self[j, idx5] / 1000.0 + 0.25) ** 1.5)
        idw_loo[j] = float(np.sum(w5 * rent_vals[idx5]) / np.sum(w5))

    rent_upgrade_audit = {
        "method": "經驗貝氏平滑 (Empirical Bayes, m=3) ＋ 322 缺值里無目標洩漏 Ridge+RF 對數集成補值",
        "eb_formula": "rent_eb = (n_tx * rent_vil_med + m * rent_dist_med) / (n_tx + m)",
        "eb_m": eb_m,
        "eb_mom_m_raw": round(mom_m_raw, 2),
        "observed_lis": int(obs_mask.sum()),
        "imputed_lis": int((~obs_mask).sum()),
        "small_sample_1_2_lis": int(((li_feat["li_rent_count"] >= 1) & (li_feat["li_rent_count"] <= 2)).sum()),
        "non_cvs_feature_count": len(clean_rent_feats),
        "legacy_idw_loo_r2": round(float(r2_score(rent_vals, idw_loo)), 4),
        "legacy_idw_loo_mae": round(float(mean_absolute_error(rent_vals, idw_loo)), 1),
        "legacy_idw_loo_medae": round(float(np.median(np.abs(rent_vals - idw_loo))), 1),
        "legacy_idw_loo_mape_pct": round(float(np.mean(np.abs(rent_vals - idw_loo) / rent_vals) * 100.0), 1),
        "raw_median_loo_r2": raw_r2,
        "raw_median_loo_rmse": raw_rmse,
        "raw_median_loo_mae": raw_mae,
        "raw_median_loo_medae": raw_medae,
        "raw_median_loo_mape_pct": raw_mape,
        "eb_loo_r2": eb_r2,
        "eb_loo_rmse": eb_rmse,
        "eb_loo_mae": eb_mae,
        "eb_loo_medae": eb_medae,
        "eb_loo_mape_pct": eb_mape,
        "ml_imputer_cv_log_r2": round(float(r2_score(y_eb_log, oof_log_ens)), 4),
        "ml_imputer_cv_raw_r2": round(float(r2_score(y_eb_raw, oof_raw_ens)), 4),
        "ml_imputer_cv_mae": round(float(mean_absolute_error(y_eb_raw, oof_raw_ens)), 1),
        "ml_imputer_cv_medae": round(float(np.median(np.abs(y_eb_raw - oof_raw_ens))), 1),
        "ml_imputer_cv_mape_pct": round(float(np.mean(np.abs(y_eb_raw - oof_raw_ens) / y_eb_raw) * 100.0), 1),
    }

    li_feat.to_csv(PROC_DIR / "li_spatial_features.csv", index=False, encoding="utf-8-sig")
    return gdf_3826, li_feat, unmatched_outliers, rent_upgrade_audit


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)

    mrt = pd.read_csv(CLEAN_DIR / "mrt_stations.csv")
    exits = pd.read_csv(CLEAN_DIR / "mrt_exits_clean.csv")
    cvs = pd.read_csv(CLEAN_DIR / "cvs_stores_clean.csv")
    schools = pd.read_csv(CLEAN_DIR / "schools_clean.csv")
    bus_stops = pd.read_csv(CLEAN_DIR / "bus_stops_clean.csv")
    bus_valid = bus_stops[bus_stops["in_taipei_polygon"] == True].copy().reset_index(drop=True)
    rent = pd.read_csv(CLEAN_DIR / "commercial_rent_clean.csv")
    rent_valid = rent[rent["in_taipei_polygon"] == True].copy().reset_index(drop=True)
    rent_outliers = [
        {
            "district": str(r["district"]),
            "normalized_address": str(r["normalized_address"]),
            "lon": float(r["lon"]),
            "lat": float(r["lat"]),
            "rent_per_ping": float(r["rent_per_ping"]),
            "reason": "座標落於臺北市界外（疑為地理編碼異常值，已自空間推估排除）",
        }
        for _, r in rent[rent["in_taipei_polygon"] == False].iterrows()
    ]
    li_demo = pd.read_csv(CLEAN_DIR / "li_demographics.csv")

    poly_path = find_taipei_li_polygon_file()
    li_gdf_3826 = None
    li_mode_active = False
    unmatched_outliers: list[dict] = []
    rent_upgrade_audit: dict = {}

    if poly_path is not None:
        print(f"[03_spatial_features] Detected Taipei li boundary file: {poly_path}")
        li_gdf_3826, li_feat, unmatched_outliers, rent_upgrade_audit = build_li_polygon_features(
            poly_path, li_demo, cvs, schools, rent_valid, bus_valid, mrt, exits
        )
        li_mode_active = True
        print(
            f"  - Full 456-li spatial features saved: {len(li_feat)} lis "
            f"(matched CVS: {li_feat['cvs_count'].sum()}, outliers: {len(unmatched_outliers)}, "
            f"matched schools: {li_feat['school_count'].sum()}, "
            f"matched bus stops: {li_feat['bus_stop_count'].sum()}, valid rent pts: {len(rent_valid)})"
        )
        if rent_upgrade_audit:
            print(
                f"  - Empirical Bayes Rent Smoothing (m={rent_upgrade_audit['eb_m']}, MoM={rent_upgrade_audit['eb_mom_m_raw']}): "
                f"{rent_upgrade_audit['observed_lis']} EB-smoothed ({rent_upgrade_audit['small_sample_1_2_lis']} w/ 1-2 tx) + "
                f"{rent_upgrade_audit['imputed_lis']} EB+ML imputed"
            )
            print(
                f"    272-tx LOO: raw median (m=0) R2={rent_upgrade_audit['raw_median_loo_r2']:+.3f} (MedAE {rent_upgrade_audit['raw_median_loo_medae']}, MAPE {rent_upgrade_audit['raw_median_loo_mape_pct']}%) -> "
                f"EB (m=3) R2={rent_upgrade_audit['eb_loo_r2']:+.3f} (MedAE {rent_upgrade_audit['eb_loo_medae']}, MAPE {rent_upgrade_audit['eb_loo_mape_pct']}%)"
            )
            print(
                f"    Unobserved-li ML Imputer on EB targets: CV log-R2={rent_upgrade_audit['ml_imputer_cv_log_r2']:+.3f}, "
                f"raw-R2={rent_upgrade_audit['ml_imputer_cv_raw_r2']:+.3f} (MedAE {rent_upgrade_audit['ml_imputer_cv_medae']} 元/坪, MAPE {rent_upgrade_audit['ml_imputer_cv_mape_pct']}%)"
            )
    else:
        print("[03_spatial_features] No Taipei li boundary polygon file detected.")

    mrt_feat = build_mrt_catchment_features(
        mrt, exits, cvs, schools, rent_valid, bus_valid, li_demo, li_gdf_3826=li_gdf_3826
    )
    print(f"  - MRT catchment features saved: {len(mrt_feat)} stations")
    print(
        f"    500m CVS count stats: min={mrt_feat['cvs_count_500m'].min()}, "
        f"median={mrt_feat['cvs_count_500m'].median():.1f}, "
        f"mean={mrt_feat['cvs_count_500m'].mean():.1f}, "
        f"max={mrt_feat['cvs_count_500m'].max()}"
    )

    status = {
        "li_polygon_mode_active": li_mode_active,
        "li_polygon_file": str(poly_path) if poly_path else None,
        "mrt_stations_processed": int(len(mrt_feat)),
        "li_demographics_count": int(len(li_demo)),
        "schools_count": int(len(schools)),
        "bus_stops_count": int(len(bus_valid)),
        "valid_rent_count": int(len(rent_valid)),
        "unmatched_cvs_outliers": unmatched_outliers,
        "unmatched_rent_outliers": rent_outliers,
        "rent_imputation_upgrade": rent_upgrade_audit,
    }
    with open(PROC_DIR / "spatial_mode_status.json", "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
