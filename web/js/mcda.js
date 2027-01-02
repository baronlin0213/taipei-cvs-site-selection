(function () {
  "use strict";

  const CLUSTER_COLORS = {
    0: "#0f766e", // 高密家庭學區型 (Teal)
    1: "#2563eb", // 均衡成熟住宅型 (Blue)
    2: "#7c3aed", // 青壯核心都會型 (Violet)
    3: "#d97706", // 成熟高齡社區型 (Amber)
  };

  const BRAND_COLORS = ["#e11d48", "#0284c7", "#d97706", "#64748b"];
  const SCHOOL_TYPE_COLORS = ["#2563eb", "#0891b2", "#7c3aed", "#ec4899", "#0f766e"];

  function getLockedScoredLis(liRows, includeRent = true) {
    const projected = liRows.map((row) => {
      if (includeRent) {
        return {
          ...row,
          site_score: row.site_score,
          site_rank: row.site_rank,
          predicted_cvs_500m: row.predicted_cvs_500m,
          market_gap_residual: row.market_gap_residual,
          market_gap_zscore: row.market_gap_zscore,
        };
      }
      return {
        ...row,
        site_score: row.site_score_no_rent != null ? row.site_score_no_rent : row.site_score,
        site_rank: row.site_rank_no_rent != null ? row.site_rank_no_rent : row.site_rank,
        predicted_cvs_500m: row.predicted_cvs_500m_no_rent != null ? row.predicted_cvs_500m_no_rent : row.predicted_cvs_500m,
        market_gap_residual: row.market_gap_residual_no_rent != null ? row.market_gap_residual_no_rent : row.market_gap_residual,
        market_gap_zscore: row.market_gap_zscore_no_rent != null ? row.market_gap_zscore_no_rent : row.market_gap_zscore,
      };
    });
    const sorted = projected.sort((a, b) => {
      if (a.site_rank !== b.site_rank) return a.site_rank - b.site_rank;
      return b.site_score - a.site_score;
    });
    const scoreMap = new Map();
    sorted.forEach((row) => {
      scoreMap.set(row.li_key, row);
    });
    return { scored: sorted, scoreMap };
  }

  function getMcdaColor(score) {
    if (score >= 64) return "#0f766e";
    if (score >= 58) return "#0d9488";
    if (score >= 52) return "#2dd4bf";
    if (score >= 46) return "#99f6e4";
    if (score >= 40) return "#fde68a";
    return "#fed7aa";
  }

  function getGapColor(residual) {
    if (residual >= 10) return "#047857";
    if (residual >= 5) return "#10b981";
    if (residual >= 2) return "#6ee7b7";
    if (residual > -2) return "#f1f5f9";
    if (residual > -5) return "#fca5a5";
    if (residual > -10) return "#ef4444";
    return "#b91c1c";
  }

  function getRentColor(rentPerPing) {
    if (rentPerPing >= 4000) return "#991b1b";
    if (rentPerPing >= 3200) return "#dc2626";
    if (rentPerPing >= 2600) return "#f97316";
    if (rentPerPing >= 2100) return "#facc15";
    if (rentPerPing >= 1600) return "#6ee7b7";
    return "#059669";
  }

  function getSchoolColor(schoolCount500m) {
    if (schoolCount500m >= 5) return "#4c1d95";
    if (schoolCount500m >= 4) return "#6d28d9";
    if (schoolCount500m >= 3) return "#8b5cf6";
    if (schoolCount500m >= 2) return "#c4b5fd";
    if (schoolCount500m >= 1) return "#e0e7ff";
    return "#f8fafc";
  }

  function getBusColor(busCount500m) {
    if (busCount500m >= 32) return "#0c4a6e";
    if (busCount500m >= 25) return "#0369a1";
    if (busCount500m >= 18) return "#0284c7";
    if (busCount500m >= 12) return "#38bdf8";
    if (busCount500m >= 6) return "#bae6fd";
    return "#f1f5f9";
  }

  function getClusterColor(clusterId) {
    return CLUSTER_COLORS[clusterId] || "#64748b";
  }

  function getCvsDensityColor(count500m) {
    if (count500m >= 25) return "#991b1b";
    if (count500m >= 18) return "#dc2626";
    if (count500m >= 12) return "#f97316";
    if (count500m >= 7) return "#facc15";
    if (count500m >= 3) return "#bae6fd";
    return "#f1f5f9";
  }

  function getPopDensityColor(density) {
    if (density >= 50000) return "#312e81";
    if (density >= 35000) return "#4f46e5";
    if (density >= 25000) return "#6366f1";
    if (density >= 15000) return "#a5b4fc";
    if (density >= 8000) return "#e0e7ff";
    return "#f8fafc";
  }

  function getGrowthColor(pct) {
    if (pct >= 15) return "#059669";
    if (pct >= 5) return "#10b981";
    if (pct >= 0) return "#0ea5e9";
    return "#dc2626";
  }

  function escapeCsvCell(val) {
    if (val === null || val === undefined) return "";
    const str = String(val);
    if (/[",\n\r]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  }

  function exportFilteredCsv(rows, filename) {
    const headers = [
      "site_rank",
      "district",
      "li_name",
      "data_split",
      "site_score",
      "population",
      "pop_density",
      "core_15_64_ratio",
      "young_adult_ratio",
      "senior_ratio",
      "cvs_count",
      "cvs_count_500m",
      "predicted_cvs_500m",
      "market_gap_residual",
      "school_count",
      "school_count_500m",
      "bus_stop_count",
      "bus_stop_count_500m",
      "nearest_bus_dist_m",
      "est_rent_per_ping",
      "li_rent_count",
      "li_rent_median",
      "rent_dist_med",
      "rent_eb_self_weight",
      "is_rent_imputed",
      "rent_tx_count_800m",
      "rent_data_confidence",
      "nearest_mrt_station",
      "nearest_mrt_exit_dist_m",
      "nearest_mrt_growth_pct",
      "cluster_label",
      "norm_pop_demand",
      "norm_mrt_access",
      "norm_bus_access",
      "norm_school_access",
      "norm_competition_inverse",
      "norm_rent_friendly",
    ];
    const headerLabels = [
      "排名(鎖定權重)",
      "行政區",
      "里名",
      "資料切分(train/test)",
      "綜合選址評分(鎖定)",
      "總人口",
      "人口密度(人/km2)",
      "核心消費比(15-64)",
      "青壯年比(20-39)",
      "高齡比(65+)",
      "里內門市數",
      "500m門市數",
      "ML預測500m門市數",
      "市場缺口殘差",
      "里內學校數",
      "500m學校數",
      "里內公車站數",
      "500m公車站牌數",
      "最近公車站距(m)",
      "EB平滑/補值租金(元/坪)",
      "里內實價樣本數",
      "里內原始實價中位數(元/坪)",
      "行政區先驗中位數(元/坪)",
      "EB自體權重",
      "租金是否為ML補值",
      "800m租賃交易量",
      "租金推估信心",
      "最近捷運站",
      "最近出口距離(m)",
      "最近站年增率(%)",
      "客群類型",
      "標準化_人口需求",
      "標準化_捷運可及性",
      "標準化_公車路網",
      "標準化_學區客源",
      "標準化_避開競品",
      "標準化_租金友善度",
    ];

    const lines = [headerLabels.map(escapeCsvCell).join(",")];
    rows.forEach((r) => {
      lines.push(headers.map((k) => escapeCsvCell(r[k])).join(","));
    });

    const csv = "\uFEFF" + lines.join("\r\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename || "taipei_cvs_site_scores_locked.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  window.TaipeiCVS = window.TaipeiCVS || {};
  window.TaipeiCVS.mcda = {
    CLUSTER_COLORS,
    BRAND_COLORS,
    SCHOOL_TYPE_COLORS,
    getLockedScoredLis,
    getMcdaColor,
    getGapColor,
    getRentColor,
    getSchoolColor,
    getBusColor,
    getClusterColor,
    getCvsDensityColor,
    getPopDensityColor,
    getGrowthColor,
    exportFilteredCsv,
  };
})();
