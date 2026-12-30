"""Step 01: Data cleaning, normalization, and data quality audit."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from sklearn.neighbors import KNeighborsClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "cleaned"
TAIPEI_LI_SHP = RAW_DIR / "taipei_li" / "G97_A_CAVLGE_P.shp"

BRAND_MAP = {
    "統一超商股份有限公司": "7-ELEVEN",
    "全家便利商店股份有限公司": "全家",
    "萊爾富國際股份有限公司": "萊爾富",
    "富達零售股份有限公司": "富達零售",
}

CHINESE_DIGITS = {
    "零": "0",
    "〇": "0",
    "一": "1",
    "壹": "1",
    "二": "2",
    "貳": "2",
    "兩": "2",
    "三": "3",
    "參": "3",
    "四": "4",
    "肆": "4",
    "五": "5",
    "伍": "5",
    "六": "6",
    "陸": "6",
    "七": "7",
    "柒": "7",
    "八": "8",
    "捌": "8",
    "九": "9",
    "玖": "9",
}

PING_FACTOR = 3.305785


def sanitize_json(obj: Any) -> Any:
    """Recursively replace float NaN / Infinity with None for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def chinese_floor_to_int(text: str) -> str:
    """Convert small Chinese numeral strings (1-99) to Arabic numeral text."""
    text = text.strip()
    if not text:
        return ""
    if text.isdigit():
        return str(int(text))
    if "十" in text:
        parts = text.split("十", 1)
        tens = CHINESE_DIGITS.get(parts[0], "1") if parts[0] else "1"
        ones = CHINESE_DIGITS.get(parts[1], "0") if parts[1] else "0"
        return str(int(tens) * 10 + int(ones))
    out = "".join(CHINESE_DIGITS.get(ch, ch) for ch in text)
    return str(int(out)) if out.isdigit() else out


def extract_floor(address: str) -> str:
    """Extract normalized primary floor label from a Taiwan branch address."""
    if not isinstance(address, str) or not address.strip():
        return "1樓"
    s = address.replace("Ｂ", "B").replace("ｂ", "B").replace("Ｆ", "樓").replace("F", "樓").replace("f", "樓")

    m_b = re.search(r"B\s*(\d+)", s)
    if m_b:
        return f"B{int(m_b.group(1))}"
    m_ug = re.search(r"地下([零〇一壹二貳兩三參四肆五伍六陸七柒八捌九玖十\d]+)[樓層]", s)
    if m_ug:
        num = chinese_floor_to_int(m_ug.group(1))
        return f"B{num}" if num else "B1"
    if "地下層" in s or "地下室" in s:
        return "B1"

    m_fl = re.search(r"([一壹二貳三參四肆五伍六陸七柒八捌九玖十\d]+)\s*[樓層]", s)
    if m_fl:
        num = chinese_floor_to_int(m_fl.group(1))
        if num and num.isdigit():
            val = int(num)
            if 1 <= val <= 101:
                return f"{val}樓"

    return "1樓"


def parse_station_name(exit_name: str) -> str:
    """Extract base MRT station name matching ridership table."""
    name = str(exit_name).strip()
    if name.startswith("台北車站"):
        return "台北車站"
    m = re.match(r"^(.+?)站", name)
    return m.group(1).strip() if m else name


def read_csv_auto(path: Path, encodings: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp950", "big5")) -> pd.DataFrame:
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise ValueError(f"Failed to read {path} with encodings {encodings}")


def load_taipei_li_polygons_3826(taipei_districts: set[str]) -> gpd.GeoDataFrame | None:
    if not TAIPEI_LI_SHP.exists():
        return None
    gdf = gpd.read_file(TAIPEI_LI_SHP)
    if gdf.crs is None:
        minx = gdf.total_bounds[0]
        gdf = gdf.set_crs("EPSG:4326" if 118 <= minx <= 125 else "EPSG:3826")
    gdf_3826 = gdf.to_crs("EPSG:3826").copy()

    cols_upper = {c.upper(): c for c in gdf_3826.columns}
    if "TNAME" in cols_upper and "VNAME" in cols_upper:
        d_col, l_col = cols_upper["TNAME"], cols_upper["VNAME"]
    elif "行政區" in gdf_3826.columns and "里名" in gdf_3826.columns:
        d_col, l_col = "行政區", "里名"
    else:
        d_col = next(c for c in gdf_3826.columns if any(k in c for k in ("區", "TOWN", "TNAME")))
        l_col = next(c for c in gdf_3826.columns if any(k in c for k in ("里", "VILL", "VNAME")))

    gdf_3826["行政區"] = gdf_3826[d_col].astype(str).str.strip()
    gdf_3826["里名"] = gdf_3826[l_col].astype(str).str.strip().replace({"糖?里": "糖蔀里"})
    gdf_3826 = gdf_3826[gdf_3826["行政區"].isin(taipei_districts)].reset_index(drop=True)
    return gdf_3826


def clean_li_demographics() -> tuple[pd.DataFrame, dict]:
    dens = pd.read_csv(RAW_DIR / "li_population_density.csv")
    age_raw = pd.read_csv(RAW_DIR / "li_population_by_age.csv")

    dens["行政區"] = dens["行政區"].astype(str).str.strip()
    dens["里名"] = dens["里名"].astype(str).str.strip()
    districts = set(dens["行政區"].unique())

    age_cols = [c for c in age_raw.columns if "歲" in c]
    assert len(age_cols) == 101, f"Expected 101 single-age columns, got {len(age_cols)}"

    age_values = [int(re.match(r"(\d+)", c).group(1)) for c in age_cols]
    age_values_arr = np.array(age_values, dtype=float)

    current_district = None
    parsed_rows = []
    fixed_glitches = []
    skipped_totals = 0

    for _, row in age_raw.iterrows():
        label = str(row["區域別"]).strip()
        if label == "總計":
            skipped_totals += 1
            continue
        if label in districts:
            current_district = label
            skipped_totals += 1
            continue
        if current_district is None:
            raise ValueError(f"Encountered li '{label}' before any district header.")
        if current_district == "萬華區" and label == "糖?里":
            fixed_glitches.append({"行政區": current_district, "from": label, "to": "糖蔀里"})
            label = "糖蔀里"

        counts = row[age_cols].astype(float).values
        total_age_sum = float(counts.sum())
        youth_0_14 = float(counts[age_values_arr <= 14].sum())
        core_15_64 = float(counts[(age_values_arr >= 15) & (age_values_arr <= 64)].sum())
        young_adult_20_39 = float(counts[(age_values_arr >= 20) & (age_values_arr <= 39)].sum())
        middle_40_64 = float(counts[(age_values_arr >= 40) & (age_values_arr <= 64)].sum())
        senior_65_plus = float(counts[age_values_arr >= 65].sum())
        mean_age = float((counts * age_values_arr).sum() / total_age_sum) if total_age_sum > 0 else np.nan
        aging_index = float(senior_65_plus / youth_0_14 * 100.0) if youth_0_14 > 0 else np.nan

        parsed_rows.append(
            {
                "行政區": current_district,
                "里名": label,
                "age_table_total": int(row["總計"]),
                "youth_0_14": int(round(youth_0_14)),
                "core_15_64": int(round(core_15_64)),
                "young_adult_20_39": int(round(young_adult_20_39)),
                "middle_40_64": int(round(middle_40_64)),
                "senior_65_plus": int(round(senior_65_plus)),
                "youth_ratio": youth_0_14 / total_age_sum,
                "core_15_64_ratio": core_15_64 / total_age_sum,
                "young_adult_ratio": young_adult_20_39 / total_age_sum,
                "middle_40_64_ratio": middle_40_64 / total_age_sum,
                "senior_ratio": senior_65_plus / total_age_sum,
                "mean_age": mean_age,
                "aging_index": aging_index,
            }
        )

    age_df = pd.DataFrame(parsed_rows)
    merged = dens.merge(age_df, on=["行政區", "里名"], how="inner")
    assert len(merged) == 456, f"Expected 456 joined lis, got {len(merged)}"
    assert (merged["總人口數"] == merged["age_table_total"]).all(), "Population mismatch between density and age tables!"

    merged = merged.rename(columns={"總人口數": "population", "面積": "area_km2", "人口密度": "pop_density"})
    merged["li_key"] = merged["行政區"] + "_" + merged["里名"]
    merged = merged.sort_values(["行政區", "里名"]).reset_index(drop=True)

    dup_li_names = merged[merged.duplicated("里名", keep=False)]["里名"].unique().tolist()
    merged.to_csv(CLEAN_DIR / "li_demographics.csv", index=False, encoding="utf-8-sig")

    audit = {
        "density_rows": int(len(dens)),
        "age_raw_rows": int(len(age_raw)),
        "skipped_summary_rows": int(skipped_totals),
        "joined_rows": int(len(merged)),
        "total_population": int(merged["population"].sum()),
        "total_area_km2": round(float(merged["area_km2"].sum()), 4),
        "fixed_encoding_glitches": fixed_glitches,
        "repeated_li_names_across_districts_count": len(dup_li_names),
        "repeated_li_names_examples": sorted(dup_li_names)[:15],
        "population_exact_match": True,
    }
    return merged, audit


def clean_mrt_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    flow = pd.read_csv(RAW_DIR / "mrt_ridership.csv")
    exits = pd.read_csv(RAW_DIR / "mrt_exits.csv")

    flow["station_name"] = flow["捷運站別"].astype(str).str.strip()
    exits["出入口名稱"] = exits["出入口名稱"].astype(str).str.strip()
    exits["station_name"] = exits["出入口名稱"].apply(parse_station_name)

    set_flow = set(flow["station_name"])
    set_exit = set(exits["station_name"])
    assert set_flow == set_exit, (
        f"MRT station mismatch! Only in flow: {set_flow - set_exit}; only in exits: {set_exit - set_flow}"
    )

    exits_gdf = gpd.GeoDataFrame(
        exits,
        geometry=[Point(xy) for xy in zip(exits["經度"], exits["緯度"])],
        crs="EPSG:4326",
    ).to_crs("EPSG:3826")
    exits["x_3826"] = exits_gdf.geometry.x
    exits["y_3826"] = exits_gdf.geometry.y

    station_rows = []
    for st, grp in exits.groupby("station_name"):
        coords = grp[["x_3826", "y_3826"]].values
        if len(coords) >= 2:
            diffs = coords[:, None, :] - coords[None, :, :]
            dists = np.sqrt((diffs ** 2).sum(axis=-1))
            exit_spread_m = float(dists.max())
        else:
            exit_spread_m = 0.0
        station_rows.append(
            {
                "station_name": st,
                "exit_count": int(len(grp)),
                "lon": float(grp["經度"].mean()),
                "lat": float(grp["緯度"].mean()),
                "x_3826": float(grp["x_3826"].mean()),
                "y_3826": float(grp["y_3826"].mean()),
                "exit_spread_m": round(exit_spread_m, 2),
            }
        )

    st_geo = pd.DataFrame(station_rows)
    mrt = flow.merge(st_geo, on="station_name", how="inner")
    assert len(mrt) == 73, f"Expected 73 MRT stations, got {len(mrt)}"

    # Merge station-level commercial rent summary from mrt_stations_full.csv if present
    mrt_full_path = RAW_DIR / "mrt_stations_full.csv"
    null_rent_stations = 0
    if mrt_full_path.exists():
        mrt_full = pd.read_csv(mrt_full_path)
        mrt_full["station_name"] = mrt_full["捷運站別"].astype(str).str.strip()
        rent_cols = mrt_full[["station_name", "店面租賃交易量", "平均單坪租金", "中位數單坪租金"]].rename(
            columns={
                "店面租賃交易量": "rent_tx_count",
                "平均單坪租金": "avg_rent_ping",
                "中位數單坪租金": "median_rent_ping",
            }
        )
        mrt = mrt.merge(rent_cols, on="station_name", how="left")
        mrt["rent_tx_count"] = mrt["rent_tx_count"].fillna(0).astype(int)
        null_rent_stations = int(mrt["median_rent_ping"].isna().sum())
    else:
        mrt["rent_tx_count"] = 0
        mrt["avg_rent_ping"] = np.nan
        mrt["median_rent_ping"] = np.nan

    mrt = mrt.rename(
        columns={
            "進站人次": "annual_entries",
            "出站人次": "annual_exits",
            "進站人次增減率[%]": "entry_growth_pct",
            "出站人次增減率[%]": "exit_growth_pct",
        }
    )
    mrt["total_ridership"] = mrt["annual_entries"] + mrt["annual_exits"]
    mrt["daily_ridership"] = mrt["total_ridership"] / 365.0
    mrt["avg_growth_rate_pct"] = (mrt["entry_growth_pct"] + mrt["exit_growth_pct"]) / 2.0
    mrt["in_out_ratio"] = mrt["annual_entries"] / mrt["annual_exits"]
    mrt = mrt.drop(columns=["捷運站別"]).sort_values("total_ridership", ascending=False).reset_index(drop=True)

    exits_clean = exits.rename(columns={"出入口名稱": "exit_name", "經度": "lon", "緯度": "lat"})
    mrt.to_csv(CLEAN_DIR / "mrt_stations.csv", index=False, encoding="utf-8-sig")
    exits_clean.to_csv(CLEAN_DIR / "mrt_exits_clean.csv", index=False, encoding="utf-8-sig")

    audit = {
        "station_count": int(len(mrt)),
        "exit_count": int(len(exits_clean)),
        "station_match_pct": 100.0,
        "total_annual_ridership": int(mrt["total_ridership"].sum()),
        "avg_daily_ridership_per_station": round(float(mrt["daily_ridership"].mean()), 1),
        "top_station_ridership": mrt.iloc[0]["station_name"],
        "top_station_daily": round(float(mrt.iloc[0]["daily_ridership"]), 1),
        "stations_with_direct_rent": int(len(mrt) - null_rent_stations),
        "stations_missing_direct_rent": null_rent_stations,
    }
    return mrt, exits_clean, audit


def clean_cvs_stores(li_gdf_3826: gpd.GeoDataFrame | None) -> tuple[pd.DataFrame, dict]:
    raw = read_csv_auto(RAW_DIR / "cvs_stores_geocoded.csv")
    raw_count = len(raw)

    df = raw.copy()
    df["公司名稱"] = df["公司名稱"].astype(str).str.strip()
    df["brand"] = df["公司名稱"].map(BRAND_MAP).fillna(df["公司名稱"])
    df["分公司地址"] = df["分公司地址"].astype(str).str.strip()
    df["正規化地址"] = df["正規化地址"].astype(str).str.strip()
    df["行政區"] = df["行政區"].where(df["行政區"].notna(), np.nan)
    df["floor"] = df["分公司地址"].apply(extract_floor)
    df["has_coord"] = df["經度"].notna() & df["緯度"].notna()

    df["_keep_priority"] = df["has_coord"].astype(int) * 2 + df["行政區"].notna().astype(int)
    df = df.sort_values("_keep_priority", ascending=False)

    dup_mask = df.duplicated(subset=["brand", "正規化地址", "floor"], keep="first")
    dropped_dupes = sanitize_json(
        df[dup_mask][["brand", "行政區", "分公司地址", "正規化地址", "floor", "經度", "緯度"]].to_dict(
            orient="records"
        )
    )
    df = df[~dup_mask].drop(columns=["_keep_priority"]).reset_index(drop=True)

    df["x_3826"] = np.nan
    df["y_3826"] = np.nan
    valid_idx = df["has_coord"]
    if valid_idx.any():
        gdf = gpd.GeoDataFrame(
            df.loc[valid_idx, ["經度", "緯度"]],
            geometry=[Point(xy) for xy in zip(df.loc[valid_idx, "經度"], df.loc[valid_idx, "緯度"])],
            crs="EPSG:4326",
        ).to_crs("EPSG:3826")
        df.loc[valid_idx, "x_3826"] = gdf.geometry.x.values
        df.loc[valid_idx, "y_3826"] = gdf.geometry.y.values

    # Impute missing district: prefer exact point-in-polygon against 456 li polygons, fallback to 5-NN
    df["district_imputed"] = False
    df["district_impute_method"] = ""
    miss_dist_mask = df["行政區"].isna()
    impute_candidates = miss_dist_mask & df["has_coord"]

    if impute_candidates.any() and li_gdf_3826 is not None:
        cand_df = df.loc[impute_candidates, ["x_3826", "y_3826"]].copy()
        cand_gdf = gpd.GeoDataFrame(
            cand_df,
            geometry=[Point(xy) for xy in zip(cand_df["x_3826"], cand_df["y_3826"])],
            crs="EPSG:3826",
        )
        sjoined = gpd.sjoin(cand_gdf, li_gdf_3826[["行政區", "geometry"]], how="left", predicate="within")
        sjoined = sjoined[~sjoined.index.duplicated(keep="first")]
        matched = sjoined["行政區"].notna()
        matched_idx = sjoined.index[matched]
        df.loc[matched_idx, "行政區"] = sjoined.loc[matched_idx, "行政區"].values
        df.loc[matched_idx, "district_imputed"] = True
        df.loc[matched_idx, "district_impute_method"] = "polygon_within"

    # Fallback 5-NN for any remaining missing district
    still_miss = df["行政區"].isna() & df["has_coord"]
    if still_miss.any():
        labeled_mask = df["行政區"].notna() & df["has_coord"]
        knn = KNeighborsClassifier(n_neighbors=5, weights="distance")
        knn.fit(df.loc[labeled_mask, ["x_3826", "y_3826"]], df.loc[labeled_mask, "行政區"])
        df.loc[still_miss, "行政區"] = knn.predict(df.loc[still_miss, ["x_3826", "y_3826"]])
        df.loc[still_miss, "district_imputed"] = True
        df.loc[still_miss, "district_impute_method"] = "knn_5"

    # Geocoding quality audit: group size by exact (lon, lat)
    df["coord_group_size"] = 0
    coord_sizes = df.loc[valid_idx].groupby(["經度", "緯度"])["正規化地址"].transform("count")
    df.loc[valid_idx, "coord_group_size"] = coord_sizes.astype(int).values
    df["is_road_centroid_suspect"] = df["coord_group_size"] >= 3

    df["outside_taipei_bbox"] = False
    df.loc[valid_idx, "outside_taipei_bbox"] = (
        (df.loc[valid_idx, "經度"] < 121.44)
        | (df.loc[valid_idx, "經度"] > 121.67)
        | (df.loc[valid_idx, "緯度"] < 24.95)
        | (df.loc[valid_idx, "緯度"] > 25.22)
    )

    def extract_road(addr: str) -> str:
        m = re.search(r"臺北市(?:[^區]+區)?([^段巷弄號\d]+(?:[一二三四五六七八九十\d]+段)?)", addr)
        return m.group(1) if m else addr[:10]

    df["road_name"] = df["正規化地址"].apply(extract_road)
    df = df.rename(
        columns={
            "公司名稱": "company_name",
            "行政區": "district",
            "分公司地址": "raw_address",
            "正規化地址": "normalized_address",
            "經度": "lon",
            "緯度": "lat",
        }
    )

    df.to_csv(CLEAN_DIR / "cvs_stores_clean.csv", index=False, encoding="utf-8-sig")

    valid_df = df[df["has_coord"]]
    unique_coords = int(valid_df.drop_duplicates(["lon", "lat"]).shape[0])
    coord_exact_unique = int((valid_df["coord_group_size"] == 1).sum())
    coord_pair = int((valid_df["coord_group_size"] == 2).sum())
    coord_suspect = int((valid_df["coord_group_size"] >= 3).sum())
    missing_coord = int((~df["has_coord"]).sum())

    top_clusters = []
    vc = (
        valid_df.groupby(["lon", "lat"])
        .agg(
            store_count=("normalized_address", "count"),
            sample_road=("road_name", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
            district=("district", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
        )
        .reset_index()
        .sort_values("store_count", ascending=False)
        .head(10)
    )
    for _, r in vc.iterrows():
        top_clusters.append(
            {
                "lon": float(r["lon"]),
                "lat": float(r["lat"]),
                "store_count": int(r["store_count"]),
                "label": f"{r['district']}{r['sample_road']}",
            }
        )

    audit = {
        "raw_rows": int(raw_count),
        "cleaned_rows": int(len(df)),
        "dropped_exact_dupes_count": int(len(dropped_dupes)),
        "dropped_exact_dupes": dropped_dupes,
        "brand_counts": {k: int(v) for k, v in df["brand"].value_counts().items()},
        "district_counts": {k: int(v) for k, v in df["district"].value_counts().items()},
        "missing_district_raw": int(raw["行政區"].isna().sum()),
        "district_imputed_count": int(df["district_imputed"].sum()),
        "district_impute_polygon_count": int((df["district_impute_method"] == "polygon_within").sum()),
        "district_impute_knn_count": int((df["district_impute_method"] == "knn_5").sum()),
        "missing_district_remaining": int(df["district"].isna().sum()),
        "has_coord_count": int(df["has_coord"].sum()),
        "missing_coord_count": missing_coord,
        "unique_coord_points": unique_coords,
        "coord_group_size_1_stores": coord_exact_unique,
        "coord_group_size_2_stores": coord_pair,
        "coord_suspect_ge3_stores": coord_suspect,
        "coord_suspect_pct_of_geocoded": round(coord_suspect / max(len(valid_df), 1) * 100.0, 2),
        "outside_taipei_bbox_count": int(df["outside_taipei_bbox"].sum()),
        "top_10_coord_clusters": top_clusters,
    }
    return df, audit


def clean_schools(li_gdf_3826: gpd.GeoDataFrame | None) -> tuple[pd.DataFrame, dict]:
    raw = read_csv_auto(RAW_DIR / "schools.csv")
    df = raw.rename(
        columns={
            "school": "school_type",
            "schoolname": "school_name",
            "行政區": "district",
            "address": "raw_address",
            "正規化地址": "normalized_address",
            "經度": "lon",
            "緯度": "lat",
            "比對狀態": "match_status",
            "比對分數": "match_score",
        }
    ).copy()
    for col in ("school_type", "school_name", "district", "normalized_address", "match_status"):
        df[col] = df[col].astype(str).str.strip()

    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(xy) for xy in zip(df["lon"], df["lat"])],
        crs="EPSG:4326",
    ).to_crs("EPSG:3826")
    df["x_3826"] = gdf.geometry.x.values
    df["y_3826"] = gdf.geometry.y.values

    if li_gdf_3826 is not None:
        union_poly = li_gdf_3826.geometry.union_all()
        df["in_taipei_polygon"] = [bool(union_poly.contains(pt)) for pt in gdf.geometry]
    else:
        df["in_taipei_polygon"] = True

    df.to_csv(CLEAN_DIR / "schools_clean.csv", index=False, encoding="utf-8-sig")

    audit = {
        "total_schools": int(len(df)),
        "in_taipei_count": int(df["in_taipei_polygon"].sum()),
        "outside_taipei_count": int((~df["in_taipei_polygon"]).sum()),
        "type_counts": {k: int(v) for k, v in df["school_type"].value_counts().items()},
        "district_counts": {k: int(v) for k, v in df["district"].value_counts().items()},
        "match_status_counts": {k: int(v) for k, v in df["match_status"].value_counts().items()},
        "match_score_min": round(float(df["match_score"].min()), 2),
        "match_score_median": round(float(df["match_score"].median()), 2),
        "note": "含國小、國中、高中職、特教學校與市立大專校院（不含公私立一般大學）。",
    }
    return df, audit


def clean_commercial_rent(
    taipei_districts: list[str],
    li_gdf_3826: gpd.GeoDataFrame | None,
) -> tuple[pd.DataFrame, dict]:
    raw = read_csv_auto(RAW_DIR / "commercial_rent.csv")
    df = raw.rename(
        columns={
            "鄉鎮市區": "district",
            "土地位置建物門牌": "raw_address",
            "正規化地址": "normalized_address",
            "經度": "lon",
            "緯度": "lat",
            "單價元平方公尺": "rent_per_sqm",
        }
    ).copy()
    df["district"] = df["district"].astype(str).str.strip()
    df["normalized_address"] = df["normalized_address"].astype(str).str.strip()
    df["rent_per_sqm"] = pd.to_numeric(df["rent_per_sqm"], errors="coerce")
    df["rent_per_ping"] = (df["rent_per_sqm"] * PING_FACTOR).round(1)

    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(xy) for xy in zip(df["lon"], df["lat"])],
        crs="EPSG:4326",
    ).to_crs("EPSG:3826")
    df["x_3826"] = gdf.geometry.x.values
    df["y_3826"] = gdf.geometry.y.values

    if li_gdf_3826 is not None:
        union_poly = li_gdf_3826.geometry.union_all()
        df["in_taipei_polygon"] = [bool(union_poly.contains(pt)) for pt in gdf.geometry]
    else:
        df["in_taipei_polygon"] = True

    df.to_csv(CLEAN_DIR / "commercial_rent_clean.csv", index=False, encoding="utf-8-sig")

    valid = df[df["in_taipei_polygon"]].copy()
    outliers_df = df[~df["in_taipei_polygon"]]
    outliers = [
        {
            "district": str(r["district"]),
            "normalized_address": str(r["normalized_address"]),
            "lon": float(r["lon"]),
            "lat": float(r["lat"]),
            "rent_per_sqm": float(r["rent_per_sqm"]),
            "rent_per_ping": float(r["rent_per_ping"]),
            "reason": "座標落於臺北市界外（疑為地理編碼異常值，已自空間推估排除）",
        }
        for _, r in outliers_df.iterrows()
    ]

    vc = valid["district"].value_counts().to_dict()
    district_counts = {d: int(vc.get(d, 0)) for d in sorted(taipei_districts)}
    zero_districts = [d for d, c in district_counts.items() if c == 0]

    audit = {
        "raw_rows": int(len(df)),
        "valid_in_taipei": int(len(valid)),
        "unique_valid_coords": int(valid.drop_duplicates(["lon", "lat"]).shape[0]),
        "outlier_count": int(len(outliers)),
        "outliers": outliers,
        "district_counts": district_counts,
        "zero_sample_districts": zero_districts,
        "rent_per_ping_median": round(float(valid["rent_per_ping"].median()), 1),
        "rent_per_ping_mean": round(float(valid["rent_per_ping"].mean()), 1),
        "rent_per_ping_min": round(float(valid["rent_per_ping"].min()), 1),
        "rent_per_ping_max": round(float(valid["rent_per_ping"].max()), 1),
    }
    return df, audit


def clean_bus_stops(
    taipei_districts: list[str],
    li_gdf_3826: gpd.GeoDataFrame | None,
) -> tuple[pd.DataFrame, dict]:
    raw = read_csv_auto(RAW_DIR / "bus_stops.csv")
    raw_count = len(raw)

    df = raw.rename(
        columns={
            "BSM_BUSSTO": "stop_id",
            "BSM_CHINES": "stop_name",
        }
    ).copy()
    df["stop_name"] = df["stop_name"].astype(str).str.strip()
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df = df.dropna(subset=["stop_id", "lon", "lat"]).drop_duplicates(subset=["stop_id"], keep="first").reset_index(drop=True)
    df["stop_id"] = df["stop_id"].astype(int)

    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(xy) for xy in zip(df["lon"], df["lat"])],
        crs="EPSG:4326",
    ).to_crs("EPSG:3826")
    df["x_3826"] = gdf.geometry.x.values
    df["y_3826"] = gdf.geometry.y.values

    df["district"] = ""
    df["li_name"] = ""
    df["in_taipei_polygon"] = False
    df["border_snapped"] = False

    if li_gdf_3826 is not None:
        sjoined = gpd.sjoin(gdf, li_gdf_3826[["行政區", "里名", "geometry"]], how="left", predicate="within")
        sjoined = sjoined[~sjoined.index.duplicated(keep="first")]
        matched_mask = sjoined["行政區"].notna()
        matched_idx = sjoined.index[matched_mask]
        df.loc[matched_idx, "district"] = sjoined.loc[matched_idx, "行政區"].astype(str).values
        df.loc[matched_idx, "li_name"] = sjoined.loc[matched_idx, "里名"].astype(str).values
        df.loc[matched_idx, "in_taipei_polygon"] = True

        unmatched_mask = ~df["in_taipei_polygon"]
        if unmatched_mask.any():
            unmatched_gdf = gdf.loc[unmatched_mask]
            snapped = gpd.sjoin_nearest(
                unmatched_gdf,
                li_gdf_3826[["行政區", "里名", "geometry"]],
                how="left",
                max_distance=50.0,
                distance_col="_dist_m",
            )
            snapped = snapped[~snapped.index.duplicated(keep="first")]
            snap_ok = snapped["行政區"].notna()
            snap_idx = snapped.index[snap_ok]
            df.loc[snap_idx, "district"] = snapped.loc[snap_idx, "行政區"].astype(str).values
            df.loc[snap_idx, "li_name"] = snapped.loc[snap_idx, "里名"].astype(str).values
            df.loc[snap_idx, "in_taipei_polygon"] = True
            df.loc[snap_idx, "border_snapped"] = True
    else:
        df["in_taipei_polygon"] = True

    df["li_key"] = np.where(df["in_taipei_polygon"], df["district"] + "_" + df["li_name"], "")
    df.to_csv(CLEAN_DIR / "bus_stops_clean.csv", index=False, encoding="utf-8-sig")

    valid = df[df["in_taipei_polygon"]].copy()
    vc = valid["district"].value_counts().to_dict()
    district_counts = {d: int(vc.get(d, 0)) for d in sorted(taipei_districts)}
    snapped_df = df[df["border_snapped"]]
    snapped_examples = [
        {"stop_id": int(r["stop_id"]), "stop_name": str(r["stop_name"]), "district": str(r["district"]), "li_name": str(r["li_name"])}
        for _, r in snapped_df.iterrows()
    ]

    audit = {
        "raw_rows": int(raw_count),
        "cleaned_rows": int(len(df)),
        "in_taipei_count": int(valid.shape[0]),
        "border_snapped_count": int(df["border_snapped"].sum()),
        "border_snapped_examples": snapped_examples,
        "outside_taipei_count": int((~df["in_taipei_polygon"]).sum()),
        "unique_stop_names": int(valid["stop_name"].nunique()),
        "unique_coords": int(valid.drop_duplicates(["lon", "lat"]).shape[0]),
        "district_counts": district_counts,
        "note": "含台北市公車站牌點位（BSM_BUSSTO/BSM_CHINES），與里界誤差 <=50m 之邊界站牌採最近鄰歸戶。",
    }
    return df, audit


def clean_team_li_rent(li_df: pd.DataFrame) -> tuple[pd.DataFrame | None, dict | None]:
    """Clean team's 456-li rent summary table (135 observed lis + baseline), fixing 2 char variants."""
    src = RAW_DIR / "li_rent_imputed_team.csv"
    if not src.exists():
        return None, None

    raw = read_csv_auto(src)
    df = raw.copy()
    df["行政區"] = df["行政區"].astype(str).str.strip()
    df["里名"] = df["里名"].astype(str).str.strip().replace({"富臺里": "富台里", "糖廍里": "糖蔀里"})
    df["li_key"] = df["行政區"] + "_" + df["里名"]

    expected_keys = set(li_df["li_key"].unique())
    actual_keys = set(df["li_key"].unique())
    assert actual_keys == expected_keys, (
        f"Team li rent key mismatch! Extra={actual_keys - expected_keys}, Missing={expected_keys - actual_keys}"
    )

    out = df[
        [
            "li_key",
            "行政區",
            "里名",
            "rent_count",
            "rent_median",
            "rent_mean",
            "is_rent_imputed",
            "rent_baseline",
            "rent_final",
            "佔比_0_14",
            "佔比_15_24",
            "佔比_25_44",
            "佔比_45_64",
            "佔比_65以上",
        ]
    ].rename(
        columns={
            "rent_count": "li_rent_count",
            "rent_median": "li_rent_median",
            "rent_mean": "li_rent_mean",
            "rent_baseline": "team_rent_baseline",
            "rent_final": "team_rent_final",
        }
    )
    out["li_rent_count"] = pd.to_numeric(out["li_rent_count"], errors="coerce").fillna(0).astype(int)
    out["is_rent_imputed"] = out["is_rent_imputed"].astype(str).str.lower().isin(["true", "1", "yes"])
    out.to_csv(CLEAN_DIR / "li_rent_team_clean.csv", index=False, encoding="utf-8-sig")

    obs_cnt = int((~out["is_rent_imputed"]).sum())
    imp_cnt = int(out["is_rent_imputed"].sum())
    audit = {
        "rows": int(len(out)),
        "observed_lis": obs_cnt,
        "imputed_lis": imp_cnt,
        "total_in_li_rent_samples": int(out["li_rent_count"].sum()),
        "fixed_li_name_variants": [
            {"from": "信義區_富臺里", "to": "信義區_富台里"},
            {"from": "萬華區_糖廍里", "to": "萬華區_糖蔀里"},
        ],
        "leakage_audit_note": "原始團隊補值檔之 rent_final 因含超商密度特徵，在補值里別與 store_density 相關性高達 0.520（實測里僅 0.280）；本系統保留其 135 里實測中位數架構，並於步驟 03 改以無超商特徵之 Ridge+RF 集成模型重算 321 里補值以消除目標洩漏。",
    }
    return out, audit


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    li_df, li_audit = clean_li_demographics()
    taipei_districts = sorted(li_df["行政區"].unique().tolist())
    li_gdf_3826 = load_taipei_li_polygons_3826(set(taipei_districts))

    mrt_df, exits_df, mrt_audit = clean_mrt_data()
    cvs_df, cvs_audit = clean_cvs_stores(li_gdf_3826)
    schools_df, schools_audit = clean_schools(li_gdf_3826)
    rent_df, rent_audit = clean_commercial_rent(taipei_districts, li_gdf_3826)
    bus_df, bus_audit = clean_bus_stops(taipei_districts, li_gdf_3826)
    team_rent_df, team_rent_audit = clean_team_li_rent(li_df)

    audit_all = sanitize_json(
        {
            "li_demographics": li_audit,
            "mrt": mrt_audit,
            "cvs_stores": cvs_audit,
            "schools": schools_audit,
            "commercial_rent": rent_audit,
            "bus_stops": bus_audit,
            "team_li_rent": team_rent_audit,
        }
    )
    audit_path = CLEAN_DIR / "data_quality_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_all, f, ensure_ascii=False, allow_nan=False, indent=2)

    print("[01_clean_data] Done!")
    print(f"  - Li demographics: {len(li_df)} rows (total pop: {li_audit['total_population']:,})")
    print(f"    Fixed encoding glitches: {li_audit['fixed_encoding_glitches']}")
    print(
        f"  - MRT stations: {len(mrt_df)} stations, {len(exits_df)} exits (100% matched; "
        f"{mrt_audit['stations_with_direct_rent']} with direct rent, {mrt_audit['stations_missing_direct_rent']} missing)"
    )
    print(
        f"  - CVS stores: {cvs_audit['raw_rows']} -> {cvs_audit['cleaned_rows']} "
        f"(dropped {cvs_audit['dropped_exact_dupes_count']} dupes; "
        f"imputed {cvs_audit['district_imputed_count']} districts via polygon={cvs_audit['district_impute_polygon_count']}, knn={cvs_audit['district_impute_knn_count']})"
    )
    print(
        f"    Geocoding audit: {cvs_audit['has_coord_count']} geocoded "
        f"({cvs_audit['unique_coord_points']} unique pts), "
        f"{cvs_audit['coord_suspect_ge3_stores']} suspect (>=3 stacked, "
        f"{cvs_audit['coord_suspect_pct_of_geocoded']}%), "
        f"{cvs_audit['missing_coord_count']} missing coords"
    )
    print(
        f"  - Schools: {len(schools_df)} rows ({schools_audit['in_taipei_count']} in Taipei; "
        f"types={schools_audit['type_counts']})"
    )
    print(
        f"  - Commercial rent: {len(rent_df)} rows ({rent_audit['valid_in_taipei']} valid in Taipei, "
        f"{rent_audit['outlier_count']} outlier excluded; median={rent_audit['rent_per_ping_median']:,.1f} 元/坪; "
        f"zero-sample districts={rent_audit['zero_sample_districts']})"
    )
    print(
        f"  - Bus stops: {len(bus_df)} rows ({bus_audit['in_taipei_count']} in Taipei, "
        f"border_snapped={bus_audit['border_snapped_count']}, outside={bus_audit['outside_taipei_count']}; "
        f"unique_names={bus_audit['unique_stop_names']})"
    )
    if team_rent_audit is not None:
        print(
            f"  - Team 456-li rent table: {team_rent_audit['rows']} lis "
            f"({team_rent_audit['observed_lis']} observed, {team_rent_audit['imputed_lis']} to ML-impute; "
            f"2 char variants fixed)"
        )
    print(f"  - Saved audit JSON: {audit_path}")


if __name__ == "__main__":
    main()
