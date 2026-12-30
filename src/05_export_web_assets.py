"""Export sanitized, web-ready data assets into web/data/ for the static frontend."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_READY_DIR = PROJECT_ROOT / "outputs" / "web_ready"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WEB_DATA_DIR = PROJECT_ROOT / "web" / "data"

WEB_READY_FILES = [
    "eda_summary.json",
    "feature_importance.json",
    "li_clusters.json",
    "li_site_scores.json",
    "mcda_presets.json",
    "model_metrics.json",
    "mrt_site_scores.json",
    "taipei_li_scored.geojson",
]

BRAND_ORDER = ["7-ELEVEN", "全家", "萊爾富", "富達零售"]
SCHOOL_TYPE_ORDER = ["國小", "國中", "高中職", "特教學校", "市立大專校院"]


def sanitize_json(obj: Any) -> Any:
    """Recursively replace float NaN / Infinity with None for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def read_json_relaxed(path: Path) -> Any:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return sanitize_json(raw)


def write_strict_json(path: Path, data: Any, indent: int | None = None) -> None:
    text = json.dumps(
        sanitize_json(data),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    )
    path.write_text(text, encoding="utf-8")


def export_cvs_points(status: dict[str, Any]) -> int:
    df = pd.read_csv(CLEANED_DIR / "cvs_stores_clean.csv", encoding="utf-8-sig")
    df = df[df["has_coord"] == True].copy()

    outlier_keys = {
        (str(o.get("brand", "")), str(o.get("normalized_address", "")))
        for o in status.get("unmatched_cvs_outliers", [])
    }

    brand_to_idx = {b: i for i, b in enumerate(BRAND_ORDER)}
    points: list[list[Any]] = []
    excluded = 0

    for _, row in df.iterrows():
        brand = str(row["brand"])
        addr = str(row["normalized_address"])
        if (brand, addr) in outlier_keys:
            excluded += 1
            continue
        lon = float(row["lon"])
        lat = float(row["lat"])
        if math.isnan(lon) or math.isnan(lat):
            continue
        b_idx = brand_to_idx.get(brand, len(BRAND_ORDER) - 1)
        district = "" if pd.isna(row["district"]) else str(row["district"])
        is_suspect = 1 if bool(row["is_road_centroid_suspect"]) else 0
        group_size = int(row["coord_group_size"]) if not pd.isna(row["coord_group_size"]) else 1
        points.append([round(lon, 6), round(lat, 6), b_idx, district, addr, is_suspect, group_size])

    payload = {
        "brands": BRAND_ORDER,
        "schema": ["lon", "lat", "brand_idx", "district", "address", "is_suspect", "coord_group_size"],
        "excluded_outliers_count": excluded,
        "count": len(points),
        "points": points,
    }
    write_strict_json(WEB_DATA_DIR / "cvs_stores_points.json", payload, indent=None)
    return len(points)


def export_schools_points() -> int:
    df = pd.read_csv(CLEANED_DIR / "schools_clean.csv", encoding="utf-8-sig")
    df = df[df["in_taipei_polygon"] == True].copy()
    type_to_idx = {t: i for i, t in enumerate(SCHOOL_TYPE_ORDER)}
    points: list[list[Any]] = []

    for _, row in df.iterrows():
        t_str = str(row["school_type"])
        t_idx = type_to_idx.get(t_str, 0)
        points.append([
            round(float(row["lon"]), 6),
            round(float(row["lat"]), 6),
            t_idx,
            str(row["district"]),
            str(row["school_name"]),
            str(row["normalized_address"]),
        ])

    payload = {
        "types": SCHOOL_TYPE_ORDER,
        "schema": ["lon", "lat", "type_idx", "district", "school_name", "address"],
        "count": len(points),
        "points": points,
    }
    write_strict_json(WEB_DATA_DIR / "schools_points.json", payload, indent=None)
    return len(points)


def export_rent_points() -> int:
    df = pd.read_csv(CLEANED_DIR / "commercial_rent_clean.csv", encoding="utf-8-sig")
    excluded = int((df["in_taipei_polygon"] == False).sum())
    df = df[df["in_taipei_polygon"] == True].copy()
    points: list[list[Any]] = []

    for _, row in df.iterrows():
        points.append([
            round(float(row["lon"]), 6),
            round(float(row["lat"]), 6),
            str(row["district"]),
            str(row["normalized_address"]),
            round(float(row["rent_per_sqm"]), 1),
            round(float(row["rent_per_ping"]), 1),
        ])

    payload = {
        "schema": ["lon", "lat", "district", "address", "rent_per_sqm", "rent_per_ping"],
        "excluded_outliers_count": excluded,
        "count": len(points),
        "points": points,
    }
    write_strict_json(WEB_DATA_DIR / "commercial_rent_points.json", payload, indent=None)
    return len(points)


def export_bus_stops_points() -> int:
    df = pd.read_csv(CLEANED_DIR / "bus_stops_clean.csv", encoding="utf-8-sig")
    df = df[df["in_taipei_polygon"] == True].copy()
    points: list[list[Any]] = []

    for _, row in df.iterrows():
        points.append([
            round(float(row["lon"]), 6),
            round(float(row["lat"]), 6),
            int(row["stop_id"]),
            str(row["district"]),
            str(row["stop_name"]),
        ])

    payload = {
        "schema": ["lon", "lat", "stop_id", "district", "name"],
        "count": len(points),
        "points": points,
    }
    write_strict_json(WEB_DATA_DIR / "bus_stops_points.json", payload, indent=None)
    return len(points)


def main() -> None:
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 68)
    print("[05] Exporting strict JSON/GeoJSON assets to web/data/")
    print("=" * 68)

    for filename in WEB_READY_FILES:
        src = WEB_READY_DIR / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing required web_ready file: {src}")
        data = read_json_relaxed(src)
        dst = WEB_DATA_DIR / filename
        indent = None if filename in {"taipei_li_scored.geojson", "li_site_scores.json", "li_clusters.json"} else 2
        write_strict_json(dst, data, indent=indent)
        size_kb = dst.stat().st_size / 1024
        print(f"  -> {filename:30s} ({size_kb:7.1f} KB)")

    audit = read_json_relaxed(CLEANED_DIR / "data_quality_audit.json")
    status = read_json_relaxed(PROCESSED_DIR / "spatial_mode_status.json")
    merged_audit = {
        **audit,
        "spatial_mode_status": status,
        "geocoding_upgrade_comparison": {
            "previous_geocoded": 1588,
            "previous_missing": 113,
            "previous_unique_pts": 579,
            "previous_suspect_stores": 1100,
            "previous_suspect_pct": 69.27,
            "previous_outliers": 1,
        },
        "excluded_datasets": [],
    }
    write_strict_json(WEB_DATA_DIR / "data_quality_audit.json", merged_audit, indent=2)
    print(f"  -> {'data_quality_audit.json':30s} ({(WEB_DATA_DIR / 'data_quality_audit.json').stat().st_size / 1024:7.1f} KB)")

    n_cvs = export_cvs_points(status)
    print(f"  -> {'cvs_stores_points.json':30s} ({(WEB_DATA_DIR / 'cvs_stores_points.json').stat().st_size / 1024:7.1f} KB, {n_cvs} stores)")

    n_sch = export_schools_points()
    print(f"  -> {'schools_points.json':30s} ({(WEB_DATA_DIR / 'schools_points.json').stat().st_size / 1024:7.1f} KB, {n_sch} schools)")

    n_rent = export_rent_points()
    print(f"  -> {'commercial_rent_points.json':30s} ({(WEB_DATA_DIR / 'commercial_rent_points.json').stat().st_size / 1024:7.1f} KB, {n_rent} rent pts)")

    n_bus = export_bus_stops_points()
    print(f"  -> {'bus_stops_points.json':30s} ({(WEB_DATA_DIR / 'bus_stops_points.json').stat().st_size / 1024:7.1f} KB, {n_bus} bus stops)")
    print("[05] Done.")


if __name__ == "__main__":
    main()
