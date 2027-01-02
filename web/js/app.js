(function () {
  "use strict";

  const DATA_FILES = {
    geojson: "data/taipei_li_scored.geojson",
    liScores: "data/li_site_scores.json",
    mrtScores: "data/mrt_site_scores.json",
    cvsPoints: "data/cvs_stores_points.json",
    schoolsPoints: "data/schools_points.json",
    rentPoints: "data/commercial_rent_points.json",
    busPoints: "data/bus_stops_points.json",
    modelMetrics: "data/model_metrics.json",
    featureImportance: "data/feature_importance.json",
    liClusters: "data/li_clusters.json",
    mcdaPresets: "data/mcda_presets.json",
    edaSummary: "data/eda_summary.json",
    audit: "data/data_quality_audit.json",
  };

  const state = {
    activeTab: "map",
    includeRent: true,
    colorMode: "mcda",
    filterDistrict: "ALL",
    filterCluster: "ALL",
    searchText: "",
    showMrt: true,
    showCvs: false,
    showSchools: false,
    showRent: false,
    showBus: false,
    selectedLiKey: null,
    scoredLis: [],
    filteredLis: [],
    filteredKeySet: new Set(),
    scoreMap: new Map(),
    cityAvg: {
      norm_pop_demand: 50,
      norm_mrt_access: 50,
      norm_bus_access: 50,
      norm_school_access: 50,
      norm_competition_inverse: 50,
      norm_rent_friendly: 50,
    },
    mlDataset: "li_catchment_500m",
    mlMetric: "r2",
    clusterFilter: "ALL",
    clusterSecondaryMode: "ksweep",
    clusterSearch: "",
    edaMrtMode: "ridership",
    clusterProfiles: [],
  };

  let data = null;

  function fmt(n, digits = 0) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "--";
    return Number(n).toLocaleString("zh-TW", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function loadAllData() {
    const entries = await Promise.all(
      Object.entries(DATA_FILES).map(async ([key, url]) => {
        const res = await fetch(url, { cache: "no-store" });
        if (!res.ok) throw new Error(`無法載入 ${url} (HTTP ${res.status})`);
        return [key, await res.json()];
      })
    );
    return Object.fromEntries(entries);
  }

  function computeCityAverage(rows) {
    const keys = [
      "norm_pop_demand",
      "norm_mrt_access",
      "norm_bus_access",
      "norm_school_access",
      "norm_competition_inverse",
      "norm_rent_friendly",
    ];
    const avg = {};
    keys.forEach((k) => {
      const sum = rows.reduce((acc, r) => acc + Number(r[k] || 0), 0);
      avg[k] = Number((sum / Math.max(1, rows.length)).toFixed(2));
    });
    return avg;
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });
    if (tabName === "map") {
      window.TaipeiCVS.mapView.invalidateSize();
    } else if (tabName === "ml") {
      renderMlTab();
    } else if (tabName === "cluster") {
      renderClusterTab();
    } else if (tabName === "eda") {
      renderEdaTab();
    }
  }

  function jumpToLiOnMap(liKey) {
    switchTab("map");
    state.selectedLiKey = liKey;
    if (!state.filteredKeySet.has(liKey)) {
      state.filterDistrict = "ALL";
      state.filterCluster = "ALL";
      state.searchText = "";
      document.getElementById("filter-district").value = "ALL";
      document.getElementById("filter-cluster").value = "ALL";
      document.getElementById("search-li").value = "";
      applyFiltersAndRender();
    } else {
      updateInspector(state.scoreMap.get(liKey));
      window.TaipeiCVS.mapView.updateChoropleth(state);
      renderTop15Table();
    }
    window.TaipeiCVS.mapView.flyToLi(liKey);
  }

  function jumpToMrtOnMap(stationName) {
    switchTab("map");
    window.TaipeiCVS.mapView.flyToMrt(stationName);
  }

  function getActiveLiMode() {
    const modes = data.mcdaPresets.li_456.modes;
    if (modes) {
      return state.includeRent ? modes.with_rent : modes.without_rent;
    }
    return {
      label: "含租金權重（6 大準則）",
      description: "",
      learned_weights: data.mcdaPresets.li_456.learned_weights,
      top_10: data.mcdaPresets.li_456.top_10,
    };
  }

  function getActiveMlKeys() {
    if (state.includeRent || !data.modelMetrics.li_catchment_500m_no_rent) {
      return {
        primaryKey: "li_catchment_500m",
        ablationKey: "li_in_polygon_ablation",
      };
    }
    return {
      primaryKey: "li_catchment_500m_no_rent",
      ablationKey: "li_in_polygon_ablation_no_rent",
    };
  }

  function initGlobalKpis() {
    const { primaryKey } = getActiveMlKeys();
    const liMl = data.modelMetrics[primaryKey];
    const bestRow = liMl.metrics.find((m) => m.model === liMl.best_model) || liMl.metrics[0];
    const cvsAudit = data.audit.cvs_stores;
    const geoPct = (cvsAudit.has_coord_count / Math.max(1, cvsAudit.cleaned_rows)) * 100;
    document.getElementById("kpi-lis").textContent = `${data.liScores.length} 里`;
    document.getElementById("kpi-best-r2").textContent = `${bestRow.r2_cv_mean >= 0 ? "+" : ""}${bestRow.r2_cv_mean.toFixed(3)}`;
    document.getElementById("kpi-geo-quality").textContent = `${geoPct.toFixed(0)}% (${cvsAudit.coord_suspect_pct_of_geocoded.toFixed(0)}%重疊)`;
    if (state.scoredLis.length) {
      const top = state.scoredLis[0];
      document.getElementById("kpi-top-li").textContent = `${top.district}${top.li_name}`;
    }
  }

  function syncRentToggleUi() {
    const on = state.includeRent;
    const chkMap = document.getElementById("toggle-include-rent");
    const chkMl = document.getElementById("toggle-include-rent-ml");
    const boxMap = document.getElementById("rent-toggle-box");
    const boxMl = document.getElementById("rent-toggle-inline-ml");
    const statusMap = document.getElementById("rent-mode-status");
    const statusMl = document.getElementById("rent-mode-status-ml");
    const descEl = document.getElementById("locked-weights-desc");
    const radarTitleEl = document.getElementById("selected-li-radar-title");

    if (chkMap) chkMap.checked = on;
    if (chkMl) chkMl.checked = on;
    if (boxMap) boxMap.classList.toggle("is-off", !on);
    if (boxMl) boxMl.classList.toggle("is-off", !on);
    if (statusMap) {
      statusMap.textContent = on
        ? "已開啟 · 含租金（6 準則）"
        : "已關閉 · 不含租金（5 準則）";
    }
    if (statusMl) {
      statusMl.textContent = on ? "含租金訓練 (20特徵)" : "不含租金訓練 (18特徵)";
    }
    if (descEl) {
      descEl.innerHTML = on
        ? "目前為 <strong>含租金訓練（6 項準則）</strong>：依 80/20 訓練集以 CRITIC 客觀賦權並鎖定。若擔心租金樣本不足造成失真，可關閉上方開關切換至無租金模式。"
        : "目前為 <strong>不含租金訓練（5 項準則）</strong>：已排除稀疏租金資料，僅以 100% 全市覆蓋之人口、捷運、公車、學校與超商於訓練集客觀賦權並鎖定。";
    }
    if (radarTitleEl) {
      radarTitleEl.textContent = on
        ? "六大選址準則分數 (0–100，訓練集標準化)"
        : "五大選址準則分數 (0–100，不含租金)";
    }
  }

  function setIncludeRent(nextVal) {
    state.includeRent = Boolean(nextVal);
    const locked = window.TaipeiCVS.mcda.getLockedScoredLis(data.liScores, state.includeRent);
    state.scoredLis = locked.scored;
    state.scoreMap = locked.scoreMap;

    syncRentToggleUi();
    initGlobalKpis();
    renderLockedWeightsPanel();
    applyFiltersAndRender();
    if (state.activeTab === "ml") {
      renderMlTab();
    }
  }

  function renderLockedWeightsPanel() {
    const activeMode = getActiveLiMode();
    const lw = activeMode.learned_weights;
    const listEl = document.getElementById("locked-weights-list");
    listEl.innerHTML = lw.weights
      .map(
        (w) => `
          <div class="locked-weight-item" title="${escapeHtml(w.direction)}">
            <div class="locked-weight-head">
              <span>${escapeHtml(w.label)}</span>
              <span class="locked-weight-pct">${w.weight_pct.toFixed(2)}%</span>
            </div>
            <div class="locked-bar-track">
              <div class="locked-bar-fill" style="width:${Math.min(100, w.weight_pct * 2.5)}%"></div>
            </div>
          </div>
        `
      )
      .join("");

    const sup = lw.supervised_ml_demand_weights;
    const boxEl = document.getElementById("ml-demand-weights-box");
    const chips = sup.pillars
      .map((p) => `<span class="ml-pillar-chip">${escapeHtml(p.label)} ${p.weight_pct.toFixed(1)}%</span>`)
      .join("");
    boxEl.innerHTML = `
      <div class="ml-weight-summary-title">監督式 RF 訓練驗證（${state.includeRent ? "含租金・5 大需求面向" : "不含租金・4 大需求面向"}）</div>
      <div>測試集表現（n=${sup.test_n}）：<strong>R² = ${sup.test_r2.toFixed(3)}</strong>｜RMSE = ${sup.test_rmse.toFixed(2)}</div>
      <div class="ml-pillar-chips">${chips}</div>
    `;
  }

  function initMapControls() {
    syncRentToggleUi();
    renderLockedWeightsPanel();

    const toggleRentWeight = document.getElementById("toggle-include-rent");
    if (toggleRentWeight) {
      toggleRentWeight.addEventListener("change", (e) => {
        setIncludeRent(e.target.checked);
      });
    }

    const districts = [...new Set(data.liScores.map((r) => r.district))].sort();
    const distSelect = document.getElementById("filter-district");
    districts.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = d;
      distSelect.appendChild(opt);
    });

    const clSelectMap = document.getElementById("filter-cluster");
    const clSelectTab = document.getElementById("cluster-filter-select");
    data.liClusters.cluster_profiles.forEach((p) => {
      const o1 = document.createElement("option");
      o1.value = String(p.cluster);
      o1.textContent = `${p.label} (${p.li_count} 里)`;
      clSelectMap.appendChild(o1);

      const o2 = document.createElement("option");
      o2.value = String(p.cluster);
      o2.textContent = `${p.label} (${p.li_count} 里)`;
      clSelectTab.appendChild(o2);
    });

    document.getElementById("map-color-mode").addEventListener("change", (e) => {
      state.colorMode = e.target.value;
      window.TaipeiCVS.mapView.updateChoropleth(state);
    });

    distSelect.addEventListener("change", (e) => {
      state.filterDistrict = e.target.value;
      applyFiltersAndRender();
    });

    clSelectMap.addEventListener("change", (e) => {
      state.filterCluster = e.target.value;
      applyFiltersAndRender();
    });

    document.getElementById("search-li").addEventListener("input", (e) => {
      state.searchText = e.target.value.trim().toLowerCase();
      applyFiltersAndRender();
    });

    const toggleMrt = document.getElementById("toggle-mrt");
    const toggleCvs = document.getElementById("toggle-cvs");
    const toggleSchools = document.getElementById("toggle-schools");
    const toggleRent = document.getElementById("toggle-rent");
    const toggleBus = document.getElementById("toggle-bus");
    const syncOverlays = () => {
      state.showMrt = toggleMrt.checked;
      state.showCvs = toggleCvs.checked;
      state.showSchools = toggleSchools.checked;
      state.showRent = toggleRent.checked;
      state.showBus = toggleBus.checked;
      window.TaipeiCVS.mapView.setOverlays(
        state.showMrt,
        state.showCvs,
        state.showSchools,
        state.showRent,
        state.showBus
      );
    };
    toggleMrt.addEventListener("change", syncOverlays);
    toggleCvs.addEventListener("change", syncOverlays);
    toggleSchools.addEventListener("change", syncOverlays);
    toggleRent.addEventListener("change", syncOverlays);
    toggleBus.addEventListener("change", syncOverlays);

    document.getElementById("btn-fit-taipei").addEventListener("click", () => {
      window.TaipeiCVS.mapView.fitTaipei();
    });

    document.getElementById("btn-export-csv").addEventListener("click", () => {
      const modeTag = state.includeRent ? "with_rent" : "without_rent";
      window.TaipeiCVS.mcda.exportFilteredCsv(
        state.filteredLis,
        `taipei_cvs_${modeTag}_${state.filterDistrict}_${state.filteredLis.length}lis.csv`
      );
    });
  }

  function applyFiltersAndRender() {
    const q = state.searchText;
    state.filteredLis = state.scoredLis.filter((r) => {
      if (state.filterDistrict !== "ALL" && r.district !== state.filterDistrict) return false;
      if (state.filterCluster !== "ALL" && String(r.cluster) !== state.filterCluster) return false;
      if (q) {
        const hay = `${r.district}${r.li_name} ${r.nearest_mrt_station || ""} ${r.cluster_label || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    state.filteredKeySet = new Set(state.filteredLis.map((r) => r.li_key));

    document.getElementById("map-count-badge").textContent = `顯示 ${state.filteredLis.length} / ${state.scoredLis.length} 里`;

    if (!state.selectedLiKey || !state.scoreMap.has(state.selectedLiKey)) {
      state.selectedLiKey = (state.filteredLis[0] || state.scoredLis[0])?.li_key || null;
    }

    window.TaipeiCVS.mapView.updateChoropleth(state);
    updateInspector(state.scoreMap.get(state.selectedLiKey));
    renderTop15Table();
  }

  function updateInspector(row) {
    if (!row) return;
    document.getElementById("selected-li-header").textContent = `${row.district} ${row.li_name}`;
    document.getElementById("selected-li-subtitle").textContent = `${row.cluster_label} · 最近捷運：${row.nearest_mrt_station}（${fmt(row.nearest_mrt_exit_dist_m, 0)}m）`;
    document.getElementById("selected-li-score").textContent = fmt(row.site_score, 2);
    document.getElementById("selected-li-rank").textContent = `第 ${row.site_rank} / ${state.scoredLis.length} 名`;

    const qualEl = document.getElementById("selected-li-quality-badge");
    if (row.is_rent_imputed) {
      qualEl.textContent =
        row.rent_tx_count_800m === 0
          ? `ℹ 本里與 800m 內無直接店面實價樣本，租金採「EB+ML（Ridge+RF）無目標洩漏模型」跨區補值（行政區基準：${fmt(row.rent_dist_med, 0)} 元/坪）。`
          : `ℹ 本里內無直接店面實價樣本（800m 內有 ${row.rent_tx_count_800m} 筆），租金採「EB+ML（Ridge+RF）無目標洩漏模型」補值。`;
      qualEl.classList.remove("hidden");
    } else if (row.li_rent_median != null) {
      const selfPct = Math.round((row.rent_eb_self_weight || 0) * 100);
      qualEl.textContent = `ℹ 經驗貝氏平滑 (m=3)：里內原始實價中位數 ${fmt(row.li_rent_median, 0)} 元/坪（n=${row.li_rent_count}，自體權重 ${selfPct}%）與行政區先驗 ${fmt(row.rent_dist_med, 0)} 元/坪平滑為 ${fmt(row.est_rent_per_ping, 0)} 元/坪。`;
      qualEl.classList.remove("hidden");
    } else {
      qualEl.classList.add("hidden");
    }

    const gapSign = row.market_gap_residual > 0 ? "+" : "";
    const gapColor = row.market_gap_residual >= 2 ? "text-emerald" : row.market_gap_residual <= -2 ? "text-coral" : "";
    const metricsHtml = [
      ["總人口 / 密度", `${fmt(row.population)} / ${fmt(row.pop_density, 0)}`],
      ["15–64 核心消費比", `${fmt(row.core_15_64_ratio * 100, 1)}%`],
      ["里內 / 500m 門市", `${row.cvs_count} 家 / ${row.cvs_count_500m} 家`],
      ["ML 預測 / 缺口", `${fmt(row.predicted_cvs_500m, 1)} / <span class="${gapColor}">${gapSign}${fmt(row.market_gap_residual, 1)}</span>`],
      ["里內 / 500m 學校", `${row.school_count} 所 / ${row.school_count_500m} 所`],
      ["里內 / 500m 公車站", `${row.bus_stop_count} 處 / ${row.bus_stop_count_500m} 處`],
      ["最近公車站距離", `${fmt(row.nearest_bus_dist_m, 0)} m`],
      ["估算租金 / 信心", `${fmt(row.est_rent_per_ping, 0)} 元/坪 · ${escapeHtml(row.rent_data_confidence)}`],
      ["800m 捷運日均人流", `${fmt(row.mrt_ridership_within_800m, 0)} 人`],
      ["最近捷運站年增率", `${row.nearest_mrt_growth_pct > 0 ? "+" : ""}${fmt(row.nearest_mrt_growth_pct, 2)}%`],
    ]
      .map(
        ([label, val]) =>
          `<div class="mini-metric"><div class="mini-metric-label">${label}</div><div class="mini-metric-val tabular">${val}</div></div>`
      )
      .join("");
    document.getElementById("selected-li-metrics").innerHTML = metricsHtml;

    window.TaipeiCVS.chartsView.renderSelectedLiRadar(row, state.cityAvg, state.includeRent);
  }

  function renderTop15Table() {
    const body = document.getElementById("live-top15-body");
    const top15 = state.filteredLis.slice(0, 15);
    if (!top15.length) {
      body.innerHTML = `<tr><td colspan="5" style="text-align:center;color:#64748b;padding:18px">沒有符合篩選條件的里別</td></tr>`;
      return;
    }
    body.innerHTML = top15
      .map((r) => {
        const cls = r.li_key === state.selectedLiKey ? "clickable-row selected-row" : "clickable-row";
        const gapSign = r.market_gap_residual > 0 ? "+" : "";
        const gapCls = r.market_gap_residual >= 2 ? "text-emerald" : r.market_gap_residual <= -2 ? "text-coral" : "";
        return `
          <tr class="${cls}" data-li-key="${escapeHtml(r.li_key)}">
            <td class="num col-rank">${r.site_rank}</td>
            <td><strong>${escapeHtml(r.district)}</strong> ${escapeHtml(r.li_name)}</td>
            <td class="num"><strong>${fmt(r.site_score, 2)}</strong></td>
            <td class="num ${gapCls}">${gapSign}${fmt(r.market_gap_residual, 1)}</td>
            <td class="num">${r.cvs_count_500m}</td>
          </tr>
        `;
      })
      .join("");

    body.querySelectorAll("tr[data-li-key]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const key = tr.dataset.liKey;
        state.selectedLiKey = key;
        window.TaipeiCVS.mapView.updateChoropleth(state);
        updateInspector(state.scoreMap.get(key));
        renderTop15Table();
        window.TaipeiCVS.mapView.flyToLi(key);
      });
    });
  }

  /* TAB 2: ML Dashboard */
  function initMlControls() {
    const toggleRentMl = document.getElementById("toggle-include-rent-ml");
    if (toggleRentMl) {
      toggleRentMl.addEventListener("change", (e) => {
        setIncludeRent(e.target.checked);
      });
    }

    document.querySelectorAll("#ml-dataset-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mlDataset = btn.dataset.dataset;
        document.querySelectorAll("#ml-dataset-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderMlTab();
      });
    });

    document.querySelectorAll("#ml-metric-toggle .mini-seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mlMetric = btn.dataset.metric;
        document.querySelectorAll("#ml-metric-toggle .mini-seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        const activeKey = state.mlDataset === "li_catchment_500m" ? getActiveMlKeys().primaryKey : state.mlDataset;
        window.TaipeiCVS.chartsView.renderMlModelsChart(data.modelMetrics[activeKey], state.mlMetric);
      });
    });
  }

  function renderMlTab() {
    const isLi = state.mlDataset === "li_catchment_500m";
    const { primaryKey, ablationKey } = getActiveMlKeys();
    const activeDsKey = isLi ? primaryKey : state.mlDataset;
    const ds = data.modelMetrics[activeDsKey];
    const fi = data.featureImportance[activeDsKey];
    const primaryLi = data.modelMetrics[primaryKey];
    const ablationLi = data.modelMetrics[ablationKey];
    const bestRow = ds.metrics.find((m) => m.model === ds.best_model) || ds.metrics[0];

    const bestLiR2 = primaryLi.metrics.find((m) => m.model === primaryLi.best_model).r2_cv_mean;
    const bestAblR2 = ablationLi.metrics.find((m) => m.model === ablationLi.best_model).r2_cv_mean;
    const ratio = (bestLiR2 / Math.max(0.001, bestAblR2)).toFixed(1);

    document.getElementById("ml-kpi-best-model").textContent = ds.best_model;
    document.getElementById("ml-kpi-best-sub").textContent = `樣本數 n=${ds.n_samples}｜目標：${ds.target}`;
    document.getElementById("ml-kpi-cv-r2").textContent = `${bestRow.r2_cv_mean >= 0 ? "+" : ""}${bestRow.r2_cv_mean.toFixed(3)}`;
    document.getElementById("ml-kpi-cv-r2-sub").textContent = `標準差 ±${bestRow.r2_cv_std.toFixed(3)}（OOF R²: ${bestRow.oof_r2.toFixed(3)}）`;
    document.getElementById("ml-kpi-rmse-mae").textContent = `${bestRow.rmse_cv_mean.toFixed(2)} / ${bestRow.mae_cv_mean.toFixed(2)}`;
    document.getElementById("ml-kpi-mape-sub").textContent = `OOF MAPE: ${bestRow.oof_mape_pct.toFixed(2)}%`;
    document.getElementById("ml-kpi-maup-gain").textContent = `~${ratio}x`;

    document.getElementById("ml-table-dataset-badge").textContent = isLi
      ? state.includeRent
        ? "456 里主模型（含租金・20特徵）"
        : "456 里主模型（不含租金・18特徵）"
      : "73 捷運站輔模型";
    document.getElementById("fi-subtitle").textContent = isLi
      ? state.includeRent
        ? `模型：${fi.model}（含公車站牌、學校數與店面租金共 20 特徵，以 RMSE 增幅衡量）`
        : `模型：${fi.model}（不含租金共 18 項全區覆蓋特徵，以 RMSE 增幅衡量）`
      : `模型：${fi.model}（73 捷運站 15 項特徵，以 RMSE 增幅衡量）`;
    document.getElementById("gap-col-name").textContent = isLi ? "里別" : "捷運站";
    document.getElementById("sat-col-name").textContent = isLi ? "里別" : "捷運站";

    document.getElementById("ml-metrics-table-body").innerHTML = ds.metrics
      .map((m) => {
        const cls = m.model === ds.best_model ? "best-model-row" : "";
        return `
          <tr class="${cls}">
            <td>${escapeHtml(m.model)}${m.model === ds.best_model ? ' <span class="badge badge-indigo">最佳</span>' : ""}</td>
            <td class="num">${m.r2_cv_mean >= 0 ? "+" : ""}${m.r2_cv_mean.toFixed(4)} ± ${m.r2_cv_std.toFixed(4)}</td>
            <td class="num">${m.rmse_cv_mean.toFixed(3)}</td>
            <td class="num">${m.mae_cv_mean.toFixed(3)}</td>
            <td class="num">${m.oof_r2 >= 0 ? "+" : ""}${m.oof_r2.toFixed(4)}</td>
            <td class="num">${m.oof_rmse.toFixed(3)}</td>
            <td class="num">${m.oof_mae.toFixed(3)}</td>
            <td class="num">${m.oof_mape_pct.toFixed(2)}%</td>
          </tr>
        `;
      })
      .join("");

    const sourceRows = isLi ? state.scoredLis : data.mrtScores;
    const topGap = [...sourceRows].sort((a, b) => b.market_gap_residual - a.market_gap_residual).slice(0, 15);
    const topSat = [...sourceRows].sort((a, b) => a.market_gap_residual - b.market_gap_residual).slice(0, 10);

    const buildResidualRows = (list, positive) =>
      list
        .map((r, i) => {
          const name = isLi ? `${escapeHtml(r.district)} ${escapeHtml(r.li_name)}` : `${escapeHtml(r.station_name)}站（${escapeHtml(r.district)}）`;
          const key = isLi ? r.li_key : r.station_name;
          const sign = r.market_gap_residual > 0 ? "+" : "";
          const cls = positive ? "text-emerald" : "text-coral";
          return `
            <tr>
              <td class="num col-rank">${i + 1}</td>
              <td>${name}</td>
              <td class="num">${r.cvs_count_500m}</td>
              <td class="num">${fmt(r.predicted_cvs_500m, 1)}</td>
              <td class="num ${cls}"><strong>${sign}${fmt(r.market_gap_residual, 2)}</strong></td>
              <td class="col-action"><button type="button" class="row-action-btn" data-jump-type="${isLi ? "li" : "mrt"}" data-jump-key="${escapeHtml(key)}">地圖</button></td>
            </tr>
          `;
        })
        .join("");

    const gapBody = document.getElementById("table-gap-top15-body");
    const satBody = document.getElementById("table-saturated-top10-body");
    gapBody.innerHTML = buildResidualRows(topGap, true);
    satBody.innerHTML = buildResidualRows(topSat, false);

    [gapBody, satBody].forEach((tb) => {
      tb.querySelectorAll("button[data-jump-key]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (btn.dataset.jumpType === "li") jumpToLiOnMap(btn.dataset.jumpKey);
          else jumpToMrtOnMap(btn.dataset.jumpKey);
        });
      });
    });

    window.TaipeiCVS.chartsView.renderMlModelsChart(ds, state.mlMetric);
    window.TaipeiCVS.chartsView.renderMaupAblationChart(primaryLi, ablationLi);
    window.TaipeiCVS.chartsView.renderFeatureImportanceChart(fi);
    window.TaipeiCVS.chartsView.renderPredActualScatter(sourceRows, state.mlDataset, (key) => {
      if (isLi) jumpToLiOnMap(key);
      else jumpToMrtOnMap(key);
    });
  }

  /* TAB 3: K-Means Clustering */
  function initClusterControls() {
    document.getElementById("btn-cluster-show-all").addEventListener("click", () => {
      state.clusterFilter = "ALL";
      document.getElementById("cluster-filter-select").value = "ALL";
      renderClusterTab();
    });

    document.getElementById("cluster-filter-select").addEventListener("change", (e) => {
      state.clusterFilter = e.target.value;
      renderClusterTab();
    });

    document.getElementById("cluster-search").addEventListener("input", (e) => {
      state.clusterSearch = e.target.value.trim().toLowerCase();
      renderClusterTable();
    });

    document.querySelectorAll("#cluster-right-toggle .mini-seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.clusterSecondaryMode = btn.dataset.mode;
        document.querySelectorAll("#cluster-right-toggle .mini-seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        window.TaipeiCVS.chartsView.renderClusterSecondaryChart(data.liClusters, state.clusterSecondaryMode);
      });
    });
  }

  function renderClusterTab() {
    const cl = data.liClusters;
    const mcda = window.TaipeiCVS.mcda;
    const vr = cl.pca_explained_variance_ratio;
    const totalVr = ((vr[0] + vr[1]) * 100).toFixed(2);
    document.getElementById("pca-variance-note").textContent =
      `PC1: ${(vr[0] * 100).toFixed(2)}%｜PC2: ${(vr[1] * 100).toFixed(2)}%（合計解釋 ${totalVr}% 變異）`;

    const badge = document.getElementById("cluster-active-badge");
    if (state.clusterFilter === "ALL") {
      badge.textContent = "目前顯示：全部 4 群";
    } else {
      const p = cl.cluster_profiles.find((x) => String(x.cluster) === String(state.clusterFilter));
      badge.textContent = p ? `篩選：${p.label}（${p.li_count} 里）` : "篩選中";
    }

    const cardsEl = document.getElementById("cluster-persona-cards");
    cardsEl.innerHTML = cl.cluster_profiles
      .map((p) => {
        const color = mcda.getClusterColor(p.cluster);
        const isActive = String(state.clusterFilter) === String(p.cluster);
        return `
          <div class="persona-card ${isActive ? "active" : ""}" data-cluster="${p.cluster}" style="${isActive ? `border-color:${color}` : ""}">
            <div class="persona-head">
              <div class="persona-name-wrap">
                <span class="persona-dot" style="background:${color}"></span>
                <span class="persona-name">${escapeHtml(p.label)}</span>
              </div>
              <span class="badge badge-neutral tabular">${p.li_count} 里</span>
            </div>
            <div class="persona-stats tabular">
              <div>密度均值：<strong>${fmt(p.pop_density_mean, 0)}</strong></div>
              <div>平均年齡：<strong>${fmt(p.mean_age_avg, 1)}</strong> 歲</div>
              <div>15–64 歲：<strong>${fmt(p.core_15_64_ratio_pct, 1)}%</strong></div>
              <div>20–39 歲：<strong>${fmt(p.young_adult_ratio_pct, 1)}%</strong></div>
              <div>0–14 歲：<strong>${fmt(p.youth_ratio_pct, 1)}%</strong></div>
              <div>65+ 高齡：<strong>${fmt(p.senior_ratio_pct, 1)}%</strong></div>
            </div>
            <div class="persona-examples">代表里別：${p.example_lis.map(escapeHtml).join("、")}</div>
          </div>
        `;
      })
      .join("");

    cardsEl.querySelectorAll(".persona-card").forEach((card) => {
      card.addEventListener("click", () => {
        const cid = card.dataset.cluster;
        state.clusterFilter = state.clusterFilter === cid ? "ALL" : cid;
        document.getElementById("cluster-filter-select").value = state.clusterFilter;
        renderClusterTab();
      });
    });

    window.TaipeiCVS.chartsView.renderClusterPcaChart(cl, state.clusterFilter, jumpToLiOnMap);
    window.TaipeiCVS.chartsView.renderClusterSecondaryChart(cl, state.clusterSecondaryMode);
    renderClusterTable();
  }

  function renderClusterTable() {
    const mcda = window.TaipeiCVS.mcda;
    const q = state.clusterSearch;
    const filtered = data.liClusters.lis.filter((li) => {
      if (state.clusterFilter !== "ALL" && String(li.cluster) !== String(state.clusterFilter)) return false;
      if (q && !`${li.district}${li.li_name} ${li.cluster_label}`.toLowerCase().includes(q)) return false;
      return true;
    });
    document.getElementById("cluster-count-note").textContent = `顯示 ${filtered.length} / ${data.liClusters.lis.length} 筆里別資料`;

    const tbody = document.getElementById("cluster-table-body");
    tbody.innerHTML = filtered
      .map((li) => {
        const color = mcda.getClusterColor(li.cluster);
        return `
          <tr>
            <td><strong>${escapeHtml(li.district)}</strong> ${escapeHtml(li.li_name)}</td>
            <td><span class="persona-dot" style="background:${color};display:inline-block;margin-right:6px"></span>${escapeHtml(li.cluster_label)}</td>
            <td class="num">${fmt(li.population)}</td>
            <td class="num">${fmt(li.pop_density, 0)}</td>
            <td class="num">${fmt(li.core_15_64_ratio * 100, 1)}%</td>
            <td class="num">${fmt(li.young_adult_ratio * 100, 1)}%</td>
            <td class="num">${fmt(li.senior_ratio * 100, 1)}%</td>
            <td class="num">${fmt(li.mean_age, 1)}</td>
            <td class="col-action"><button type="button" class="row-action-btn" data-li-key="${escapeHtml(li.li_key)}">查看</button></td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("button[data-li-key]").forEach((btn) => {
      btn.addEventListener("click", () => jumpToLiOnMap(btn.dataset.liKey));
    });
  }

  /* TAB 4: EDA & Data Quality */
  function initEdaControls() {
    document.querySelectorAll("#eda-mrt-toggle .mini-seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.edaMrtMode = btn.dataset.mode;
        document.querySelectorAll("#eda-mrt-toggle .mini-seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        window.TaipeiCVS.chartsView.renderEdaMrtTop10(data.edaSummary, state.edaMrtMode);
      });
    });
  }

  function renderEdaTab() {
    const cvs = data.audit.cvs_stores;
    const sch = data.audit.schools || {};
    const bus = data.audit.bus_stops || {};
    const rent = data.audit.commercial_rent || {};
    const eda = data.edaSummary;
    const busSummary = eda.bus_stops_summary || {};
    const sp = data.audit.spatial_mode_status || {};
    const rentOutliers = sp.unmatched_rent_outliers || rent.outliers || [];
    const rentUpgrade = sp.rent_imputation_upgrade || null;
    const excluded = data.audit.excluded_datasets || [];

    document.getElementById("eda-kpi-total-stores").textContent = `${fmt(cvs.cleaned_rows)} 家`;
    document.getElementById("eda-kpi-total-sub").textContent = `原始 ${fmt(cvs.raw_rows)} 筆，去重 ${cvs.dropped_exact_dupes_count} 筆（100% 市內）`;
    document.getElementById("eda-kpi-geo-precision").textContent = `100% / ${cvs.coord_suspect_pct_of_geocoded.toFixed(1)}%`;
    document.getElementById("eda-kpi-geo-sub").textContent = `${fmt(cvs.unique_coord_points)} 個唯一點位｜路中心重疊 69.3% → 0.0%`;
    document.getElementById("eda-kpi-schools").textContent = `${fmt(sch.total_schools)} 所`;
    document.getElementById("eda-kpi-schools-sub").textContent = `國小 ${sch.type_counts?.["國小"] || 0} / 高中職 ${sch.type_counts?.["高中職"] || 0} / 國中 ${sch.type_counts?.["國中"] || 0}`;
    document.getElementById("eda-kpi-rent-median").textContent = `${fmt(rent.rent_per_ping_median, 0)} 元/坪`;
    document.getElementById("eda-kpi-rent-sub").textContent = `市內 ${rent.valid_in_taipei} 筆（均值 ${fmt(rent.rent_per_ping_mean, 0)} 元/坪）`;

    window.TaipeiCVS.chartsView.renderEdaCharts(eda, data.audit, state.edaMrtMode);

    const govEl = document.getElementById("eda-governance-card");
    const rentOutlierHtml = rentOutliers.length
      ? rentOutliers
          .map(
            (o) =>
              `<li><strong>店面租金界外異常點</strong>：<code>${escapeHtml(o.district)} ${escapeHtml(o.normalized_address)}</code>（${o.lon}, ${o.lat}）座標落於市界外，已自 272 筆市內空間推估排除。</li>`
          )
          .join("")
      : "";

    const excludedHtml = excluded
      .map((e) => `<li><strong>${escapeHtml(e.name)}</strong>：${escapeHtml(e.reason)}</li>`)
      .join("");

    const rentUpgradeHtml = rentUpgrade
      ? `<li><strong>經驗貝氏平滑（Empirical Bayes Smoothing, m=${rentUpgrade.eb_m}）＋ 無洩漏 ML 補值</strong>：針對 <strong>${rentUpgrade.observed_lis} 個有交易里</strong>（其中 <strong>${rentUpgrade.small_sample_1_2_lis} 里</strong>僅 1–2 筆樣本），依公式 <code>rent_eb = (n_tx × rent_vil_med + m × rent_dist_med) / (n_tx + m)</code>（變異數比值法 MoM 估計 m̂=${rentUpgrade.eb_mom_m_raw}，取 m=${rentUpgrade.eb_m}）平滑小樣本極端值；272 筆實價 LOO 驗證由原始中位數（R²=${rentUpgrade.raw_median_loo_r2.toFixed(3)}, MedAE ${fmt(rentUpgrade.raw_median_loo_medae, 0)}, MAPE ${rentUpgrade.raw_median_loo_mape_pct}%）提升至 <strong>R²=+${rentUpgrade.eb_loo_r2.toFixed(3)}, MedAE ${fmt(rentUpgrade.eb_loo_medae, 0)} 元/坪, MAPE ${rentUpgrade.eb_loo_mape_pct}%</strong>。其餘 <strong>${rentUpgrade.imputed_lis} 個無交易里</strong>再以無超商特徵之 60% Ridge + 40% RF 對數模型學習平滑目標補值（5-Fold CV log-R²=<strong>+${rentUpgrade.ml_imputer_cv_log_r2.toFixed(3)}</strong>, MedAE <strong>${fmt(rentUpgrade.ml_imputer_cv_medae, 0)} 元/坪</strong>, MAPE <strong>${rentUpgrade.ml_imputer_cv_mape_pct}%</strong>）。</li>`
      : `<li><strong>店面租金空間分佈限制</strong>：市內 272 筆樣本集中於中山（62）、大安（61）、內湖（41），<strong>南港區目前為 0 筆</strong>。</li>`;

    govEl.innerHTML = `
      <h3 class="chart-title">資料治理、品質升級與研究限制說明</h3>
      <div class="gov-grid">
        <div class="gov-box">
          <h4>資料清理與定位品質大升級</h4>
          <ul>
            <li><strong>超商門牌精準化</strong>：新版門市資料已達 <strong>100% 具座標</strong>（缺失 113 → 0 筆）、唯一點位由 579 增至 ${fmt(cvs.unique_coord_points)} 個，<strong>疑路中心重疊由 69.27% 歸零至 0.00%</strong>，且 100% 落於台北市 456 里界內。</li>
            <li><strong>訓練集鎖定權重</strong>：依 80/20 Train/Test 切分，標準化邊界與 CRITIC 客觀權重僅由訓練集（n=364）擬合並鎖定於網站，無資料洩漏與人為調參問題。</li>
            <li><strong>里名亂碼修復</strong>：萬華區 <code>糖?里</code> 修復為 <code>糖蔀里</code>，並統一團隊補值表字形差異（<code>富臺里→富台里</code>、<code>糖廍里→糖蔀里</code>），456 里 100% 對齊。</li>
            <li><strong>捷運站點更新</strong>：更新 9 座轉乘站進出增減率，並整合 59 站直接租金數據（其餘 14 站採鄰區 IDW 補值）；捷運運量與 500m 門市 Pearson r = <strong>${eda.mrt_ridership_vs_cvs500m_pearson_r.toFixed(3)}</strong>。</li>
          </ul>
        </div>
        <div class="gov-box">
          <h4>新增維度與研究限制揭露</h4>
          <ul>
            <li><strong>283 所各級學校</strong>：100% 落於台北市內（地址比對分數中位數 100），涵蓋國小、國中、高中職、特教與市立大專（不含公私立一般大學）。</li>
            <li><strong>${fmt(bus.in_taipei_count || 0)} 處台北公車站牌</strong>：涵蓋全部 12 行政區（${fmt(bus.unique_stop_names || 0)} 個不重複站名；其中 ${bus.border_snapped_count || 0} 處邊界站牌採 50m 最近鄰歸戶），與 500m 門市數相關係數 r = <strong>${busSummary.bus_500m_vs_cvs500m_pearson_r != null ? busSummary.bus_500m_vs_cvs500m_pearson_r.toFixed(3) : "--"}</strong>，有效補強非捷運廊帶之大眾運輸可及性。</li>
            ${rentOutlierHtml}
            ${rentUpgradeHtml}
            ${excludedHtml}
          </ul>
        </div>
      </div>
    `;
  }

  async function bootstrap() {
    const overlay = document.getElementById("loading-overlay");
    const errEl = document.getElementById("loading-error");
    try {
      data = await loadAllData();
      state.clusterProfiles = data.liClusters.cluster_profiles;
      state.cityAvg = computeCityAverage(data.liScores);

      const locked = window.TaipeiCVS.mcda.getLockedScoredLis(data.liScores, state.includeRent);
      state.scoredLis = locked.scored;
      state.scoreMap = locked.scoreMap;

      document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.dataset.tab));
      });

      initGlobalKpis();
      initMapControls();
      initMlControls();
      initClusterControls();
      initEdaControls();

      window.TaipeiCVS.mapView.init(
        data.geojson,
        data.mrtScores,
        data.cvsPoints,
        data.schoolsPoints,
        data.rentPoints,
        data.busPoints,
        {
          getState: () => state,
          onSelectLi: (key) => {
            state.selectedLiKey = key;
            window.TaipeiCVS.mapView.updateChoropleth(state);
            updateInspector(state.scoreMap.get(key));
            renderTop15Table();
          },
        }
      );

      applyFiltersAndRender();
      overlay.classList.add("hidden");
    } catch (err) {
      console.error(err);
      document.getElementById("loading-title").textContent = "資料載入失敗";
      document.getElementById("loading-desc").textContent = "無法透過瀏覽器 fetch() 讀取 JSON / GeoJSON 資料檔。";
      errEl.classList.remove("hidden");
      errEl.innerHTML =
        `錯誤訊息：${escapeHtml(err.message)}<br/><br/>` +
        `若您是直接雙擊開啟 <code>index.html</code>（<code>file://</code>），瀏覽器會阻擋讀取本機 JSON。<br/>` +
        `請於專案根目錄執行：<code>python serve_web.py</code>，再開啟 <code>http://127.0.0.1:8000/</code>。`;
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
