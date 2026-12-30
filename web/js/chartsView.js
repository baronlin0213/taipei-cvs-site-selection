(function () {
  "use strict";

  const FONT_FAMILY = "'Inter', 'Noto Sans TC', 'Microsoft JhengHei', sans-serif";
  const charts = {};

  function setDefaults() {
    if (!window.Chart) return;
    Chart.defaults.font.family = FONT_FAMILY;
    Chart.defaults.color = "#475569";
  }

  function destroyChart(id) {
    if (charts[id]) {
      charts[id].destroy();
      delete charts[id];
    }
  }

  function renderSelectedLiRadar(row, cityAvg, includeRent = true) {
    const canvas = document.getElementById("selected-li-radar");
    if (!canvas || !row) return;
    destroyChart("radar");
    const labels = includeRent
      ? ["人口需求", "捷運可及", "公車路網", "學區客源", "避開競品", "租金友善"]
      : ["人口需求", "捷運可及", "公車路網", "學區客源", "避開競品"];
    const rowData = includeRent
      ? [
          row.norm_pop_demand,
          row.norm_mrt_access,
          row.norm_bus_access,
          row.norm_school_access,
          row.norm_competition_inverse,
          row.norm_rent_friendly,
        ]
      : [
          row.norm_pop_demand,
          row.norm_mrt_access,
          row.norm_bus_access,
          row.norm_school_access,
          row.norm_competition_inverse,
        ];
    const avgData = includeRent
      ? [
          cityAvg.norm_pop_demand,
          cityAvg.norm_mrt_access,
          cityAvg.norm_bus_access,
          cityAvg.norm_school_access,
          cityAvg.norm_competition_inverse,
          cityAvg.norm_rent_friendly,
        ]
      : [
          cityAvg.norm_pop_demand,
          cityAvg.norm_mrt_access,
          cityAvg.norm_bus_access,
          cityAvg.norm_school_access,
          cityAvg.norm_competition_inverse,
        ];
    charts.radar = new Chart(canvas, {
      type: "radar",
      data: {
        labels,
        datasets: [
          {
            label: `${row.district}${row.li_name}`,
            data: rowData,
            fill: true,
            backgroundColor: "rgba(15, 118, 110, 0.22)",
            borderColor: "#0f766e",
            borderWidth: 2,
            pointBackgroundColor: "#0f766e",
            pointRadius: 3.5,
          },
          {
            label: "全市平均",
            data: avgData,
            fill: false,
            borderColor: "#94a3b8",
            borderDash: [4, 4],
            borderWidth: 1.5,
            pointRadius: 2.5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          r: {
            min: 0,
            max: 100,
            ticks: { stepSize: 25, display: false },
            pointLabels: { font: { size: 11.5, weight: "600" }, color: "#334155" },
            grid: { color: "#e2e8f0" },
            angleLines: { color: "#e2e8f0" },
          },
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } },
        },
      },
    });
  }

  function renderMlModelsChart(datasetData, metricKey) {
    const canvas = document.getElementById("chart-ml-models");
    if (!canvas) return;
    destroyChart("mlModels");

    const cfgMap = {
      r2: { label: "5-Fold CV R²（越高越佳）", key: "r2_cv_mean", stdKey: "r2_cv_std", betterHigh: true },
      rmse: { label: "5-Fold CV RMSE（越低越佳）", key: "rmse_cv_mean", stdKey: "rmse_cv_std", betterHigh: false },
      mae: { label: "5-Fold CV MAE（越低越佳）", key: "mae_cv_mean", stdKey: "mae_cv_std", betterHigh: false },
      mape: { label: "OOF MAPE %（越低越佳）", key: "oof_mape_pct", stdKey: null, betterHigh: false },
    };
    const cfg = cfgMap[metricKey] || cfgMap.r2;
    const rows = [...datasetData.metrics].sort((a, b) =>
      cfg.betterHigh ? b[cfg.key] - a[cfg.key] : a[cfg.key] - b[cfg.key]
    );
    const bestName = rows[0] ? rows[0].model : "";

    charts.mlModels = new Chart(canvas, {
      type: "bar",
      data: {
        labels: rows.map((r) => r.model),
        datasets: [
          {
            label: cfg.label,
            data: rows.map((r) => r[cfg.key]),
            backgroundColor: rows.map((r) =>
              r.model === bestName ? "#4f46e5" : "#94a3b8"
            ),
            borderRadius: 6,
            barThickness: 24,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const r = rows[ctx.dataIndex];
                const stdTxt = cfg.stdKey ? ` (±${r[cfg.stdKey].toFixed(3)})` : "";
                return `${cfg.label}: ${Number(ctx.raw).toFixed(cfg.key === "oof_mape_pct" ? 2 : 3)}${stdTxt}`;
              },
            },
          },
        },
        scales: {
          x: { grid: { color: "#e2e8f0" }, title: { display: true, text: cfg.label, font: { size: 11.5 } } },
          y: { grid: { display: false }, ticks: { font: { size: 11.5, weight: "600" } } },
        },
      },
    });
  }

  function renderMaupAblationChart(primaryLi, ablationLi) {
    const canvas = document.getElementById("chart-maup-ablation");
    if (!canvas) return;
    destroyChart("maup");

    const modelOrder = primaryLi.metrics.map((m) => m.model);
    const ablMap = new Map(ablationLi.metrics.map((m) => [m.model, m.r2_cv_mean]));

    charts.maup = new Chart(canvas, {
      type: "bar",
      data: {
        labels: modelOrder.map((n) => n.replace(" (α=10)", "").replace(" (α=0.5)", "")),
        datasets: [
          {
            label: "500m 步行生活圈 (cvs_count_500m)",
            data: primaryLi.metrics.map((m) => m.r2_cv_mean),
            backgroundColor: "#0f766e",
            borderRadius: 5,
          },
          {
            label: "單一里多邊形內 (cvs_count)",
            data: modelOrder.map((m) => ablMap.get(m)),
            backgroundColor: "#fca5a5",
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11.5 } } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: CV R² = ${Number(ctx.raw).toFixed(4)}`,
            },
          },
        },
        scales: {
          x: { grid: { display: false }, ticks: { font: { size: 11 } } },
          y: {
            grid: { color: "#e2e8f0" },
            title: { display: true, text: "5-Fold CV R²", font: { size: 11.5 } },
            suggestedMin: -0.1,
            suggestedMax: 0.55,
          },
        },
      },
    });
  }

  function renderFeatureImportanceChart(fiData) {
    const canvas = document.getElementById("chart-feature-importance");
    if (!canvas || !fiData) return;
    destroyChart("fi");

    const topFeatures = fiData.features.slice(0, 12);
    charts.fi = new Chart(canvas, {
      type: "bar",
      data: {
        labels: topFeatures.map((f) => f.label),
        datasets: [
          {
            label: "Permutation Importance (RMSE 增幅)",
            data: topFeatures.map((f) => f.importance_mean),
            backgroundColor: "#0d9488",
            borderRadius: 5,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const f = topFeatures[ctx.dataIndex];
                return `RMSE 增幅: ${f.importance_mean.toFixed(3)} (±${f.importance_std.toFixed(3)})`;
              },
            },
          },
        },
        scales: {
          x: { grid: { color: "#e2e8f0" }, title: { display: true, text: "平均 RMSE 增幅", font: { size: 11.5 } } },
          y: { grid: { display: false }, ticks: { font: { size: 11 } } },
        },
      },
    });
  }

  function renderPredActualScatter(rows, datasetKey, onPointClick) {
    const canvas = document.getElementById("chart-pred-actual");
    if (!canvas) return;
    destroyChart("predActual");

    const pts = rows.map((r) => ({
      x: Number(r.predicted_cvs_500m),
      y: Number(r.cvs_count_500m),
      res: Number(r.market_gap_residual),
      label: datasetKey === "li_catchment_500m" ? `${r.district}${r.li_name}` : `${r.station_name}站`,
      key: datasetKey === "li_catchment_500m" ? r.li_key : r.station_name,
    }));

    const maxVal = Math.max(
      10,
      Math.ceil(Math.max(...pts.map((p) => Math.max(p.x, p.y))) / 5) * 5
    );

    const gapPts = pts.filter((p) => p.res >= 2);
    const balancedPts = pts.filter((p) => p.res > -2 && p.res < 2);
    const satPts = pts.filter((p) => p.res <= -2);

    charts.predActual = new Chart(canvas, {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "市場缺口 (>= +2)",
            data: gapPts,
            backgroundColor: "rgba(5, 150, 105, 0.72)",
            pointRadius: datasetKey === "li_catchment_500m" ? 4 : 5.5,
          },
          {
            label: "均衡 (-2 ~ +2)",
            data: balancedPts,
            backgroundColor: "rgba(100, 116, 139, 0.55)",
            pointRadius: datasetKey === "li_catchment_500m" ? 3.5 : 5,
          },
          {
            label: "飽和 (<= -2)",
            data: satPts,
            backgroundColor: "rgba(220, 38, 38, 0.7)",
            pointRadius: datasetKey === "li_catchment_500m" ? 4 : 5.5,
          },
          {
            type: "line",
            label: "理想預測線 (y = x)",
            data: [{ x: 0, y: 0 }, { x: maxVal, y: maxVal }],
            borderColor: "#0f172a",
            borderDash: [5, 5],
            borderWidth: 1.5,
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        onClick: (_, elements) => {
          if (!elements.length || !onPointClick) return;
          const el = elements[0];
          const ds = charts.predActual.data.datasets[el.datasetIndex];
          if (!ds || ds.type === "line") return;
          const item = ds.data[el.index];
          if (item && item.key) onPointClick(item.key);
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                if (ctx.dataset.type === "line") return null;
                const d = ctx.raw;
                const sign = d.res > 0 ? "+" : "";
                return `${d.label}｜預測 ${d.x.toFixed(1)} vs 實際 ${d.y}（缺口 ${sign}${d.res.toFixed(1)}）`;
              },
            },
          },
        },
        scales: {
          x: {
            min: 0,
            max: maxVal,
            grid: { color: "#e2e8f0" },
            title: { display: true, text: "OOF 模型預測 500m 門市數", font: { size: 11.5 } },
          },
          y: {
            min: 0,
            max: maxVal,
            grid: { color: "#e2e8f0" },
            title: { display: true, text: "實際 500m 門市數", font: { size: 11.5 } },
          },
        },
      },
    });
  }

  function renderClusterPcaChart(clustersData, activeCluster, onPointClick) {
    const canvas = document.getElementById("chart-cluster-pca");
    if (!canvas) return;
    destroyChart("clusterPca");

    const mcda = window.TaipeiCVS.mcda;
    const profiles = clustersData.cluster_profiles;
    const datasets = profiles.map((p) => {
      const isDimmed = activeCluster !== "ALL" && String(activeCluster) !== String(p.cluster);
      const baseColor = mcda.getClusterColor(p.cluster);
      return {
        label: `${p.label} (${p.li_count})`,
        data: clustersData.lis
          .filter((li) => li.cluster === p.cluster)
          .map((li) => ({
            x: li.pca_x,
            y: li.pca_y,
            li_key: li.li_key,
            name: `${li.district}${li.li_name}`,
            density: li.pop_density,
            age: li.mean_age,
          })),
        backgroundColor: isDimmed ? "rgba(203, 213, 225, 0.35)" : baseColor + "bb",
        borderColor: isDimmed ? "rgba(203, 213, 225, 0.5)" : baseColor,
        pointRadius: isDimmed ? 3 : 4.6,
        pointHoverRadius: 7,
      };
    });

    charts.clusterPca = new Chart(canvas, {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        onClick: (_, elements) => {
          if (!elements.length || !onPointClick) return;
          const el = elements[0];
          const item = charts.clusterPca.data.datasets[el.datasetIndex].data[el.index];
          if (item && item.li_key) onPointClick(item.li_key);
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const d = ctx.raw;
                return `${d.name}｜密度 ${Number(d.density).toLocaleString("zh-TW")}｜均齡 ${d.age}`;
              },
            },
          },
        },
        scales: {
          x: { grid: { color: "#e2e8f0" }, title: { display: true, text: "PC1", font: { size: 11.5 } } },
          y: { grid: { color: "#e2e8f0" }, title: { display: true, text: "PC2", font: { size: 11.5 } } },
        },
      },
    });
  }

  function renderClusterSecondaryChart(clustersData, mode) {
    const canvas = document.getElementById("chart-cluster-secondary");
    if (!canvas) return;
    destroyChart("clusterSecondary");

    const titleEl = document.getElementById("cluster-secondary-title");
    const subEl = document.getElementById("cluster-secondary-sub");

    if (mode === "profile") {
      if (titleEl) titleEl.textContent = "4 類客群人口年齡結構對比 (%)";
      if (subEl) subEl.textContent = "比較各客群之核心消費比、青壯年比、幼年比與高齡比";
      const profiles = clustersData.cluster_profiles;
      charts.clusterSecondary = new Chart(canvas, {
        type: "bar",
        data: {
          labels: profiles.map((p) => p.label),
          datasets: [
            {
              label: "15–64 歲核心消費比",
              data: profiles.map((p) => p.core_15_64_ratio_pct),
              backgroundColor: "#0f766e",
              borderRadius: 4,
            },
            {
              label: "20–39 歲青壯年比",
              data: profiles.map((p) => p.young_adult_ratio_pct),
              backgroundColor: "#4f46e5",
              borderRadius: 4,
            },
            {
              label: "0–14 歲幼年比",
              data: profiles.map((p) => p.youth_ratio_pct),
              backgroundColor: "#0ea5e9",
              borderRadius: 4,
            },
            {
              label: "65+ 歲高齡比",
              data: profiles.map((p) => p.senior_ratio_pct),
              backgroundColor: "#d97706",
              borderRadius: 4,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom", labels: { boxWidth: 11, font: { size: 11 } } } },
          scales: {
            x: { grid: { display: false } },
            y: { grid: { color: "#e2e8f0" }, title: { display: true, text: "佔總人口比例 (%)" } },
          },
        },
      });
      return;
    }

    // Default: K sweep (Elbow Inertia + Silhouette)
    if (titleEl) titleEl.textContent = "K 值評估曲線 (Elbow & Silhouette)";
    if (subEl) subEl.textContent = "綜合考量商業可解釋性與輪廓係數，選定 k=4";
    const sweep = clustersData.k_sweep;
    charts.clusterSecondary = new Chart(canvas, {
      type: "line",
      data: {
        labels: sweep.map((s) => `k=${s.k}`),
        datasets: [
          {
            label: "Inertia (組內平方和)",
            data: sweep.map((s) => s.inertia),
            borderColor: "#4f46e5",
            backgroundColor: "rgba(79, 70, 229, 0.1)",
            yAxisID: "y",
            tension: 0.25,
            pointRadius: sweep.map((s) => (s.k === clustersData.chosen_k ? 7 : 4)),
            pointBackgroundColor: sweep.map((s) => (s.k === clustersData.chosen_k ? "#0f766e" : "#4f46e5")),
          },
          {
            label: "Silhouette 輪廓係數",
            data: sweep.map((s) => s.silhouette),
            borderColor: "#0f766e",
            backgroundColor: "rgba(15, 118, 110, 0.12)",
            yAxisID: "y1",
            tension: 0.25,
            borderDash: [5, 4],
            pointRadius: sweep.map((s) => (s.k === clustersData.chosen_k ? 7 : 4)),
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11.5 } } } },
        scales: {
          x: { grid: { display: false } },
          y: {
            position: "left",
            grid: { color: "#e2e8f0" },
            title: { display: true, text: "Inertia", color: "#4f46e5" },
          },
          y1: {
            position: "right",
            grid: { drawOnChartArea: false },
            title: { display: true, text: "Silhouette", color: "#0f766e" },
            min: 0.15,
            max: 0.42,
          },
        },
      },
    });
  }

  function renderEdaCharts(edaData, auditData, mrtMode) {
    const cvsAudit = auditData.cvs_stores;
    const prev = auditData.geocoding_upgrade_comparison || {
      previous_geocoded: 1588,
      previous_missing: 113,
      previous_unique_pts: 579,
      previous_suspect_stores: 1100,
    };

    // 1. Geocoding Upgrade Grouped Bar (Previous vs New)
    const geoCanvas = document.getElementById("chart-eda-geocoding");
    if (geoCanvas) {
      destroyChart("edaGeo");
      charts.edaGeo = new Chart(geoCanvas, {
        type: "bar",
        data: {
          labels: ["唯一座標點數", "獨立定位門市", "疑路中心(>=3家)", "缺失經緯度"],
          datasets: [
            {
              label: "舊版資料 (1,701家)",
              data: [prev.previous_unique_pts, 206, prev.previous_suspect_stores, prev.previous_missing],
              backgroundColor: "#cbd5e1",
              borderRadius: 5,
            },
            {
              label: `新版精準資料 (${cvsAudit.cleaned_rows}家)`,
              data: [
                cvsAudit.unique_coord_points,
                cvsAudit.coord_group_size_1_stores,
                cvsAudit.coord_suspect_ge3_stores,
                cvsAudit.missing_coord_count,
              ],
              backgroundColor: ["#059669", "#0f766e", "#d97706", "#dc2626"],
              borderRadius: 5,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: "bottom", labels: { boxWidth: 11, font: { size: 11.5 } } },
          },
          scales: {
            x: { grid: { display: false }, ticks: { font: { size: 11 } } },
            y: { grid: { color: "#e2e8f0" }, title: { display: true, text: "家數 / 點數" } },
          },
        },
      });
    }

    // 2. 12-District Commercial Storefront Median Rent
    const rentCanvas = document.getElementById("chart-eda-district-rent");
    if (rentCanvas) {
      destroyChart("edaRent");
      const distRents = edaData.district_rent_summary || [];
      charts.edaRent = new Chart(rentCanvas, {
        type: "bar",
        data: {
          labels: distRents.map((r) => `${r.district} (n=${r.count})`),
          datasets: [
            {
              label: "中位數單坪租金 (元/坪)",
              data: distRents.map((r) => (r.median_rent_ping != null ? r.median_rent_ping : 0)),
              backgroundColor: distRents.map((r) => (r.count === 0 ? "#cbd5e1" : "#d97706")),
              borderRadius: 5,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => {
                  const r = distRents[ctx.dataIndex];
                  if (r.count === 0) return "無本地樣本（已改採鄰區 IDW 推估）";
                  return `中位數 ${Number(r.median_rent_ping).toLocaleString("zh-TW")} 元/坪（均 ${Number(r.mean_rent_ping).toLocaleString("zh-TW")} 元/坪）`;
                },
              },
            },
          },
          scales: {
            x: { grid: { color: "#e2e8f0" }, title: { display: true, text: "中位數單坪租金 (元/坪)" } },
            y: { grid: { display: false }, ticks: { font: { size: 11 } } },
          },
        },
      });
    }

    // 3. District Brand Stacked Bar
    const distCanvas = document.getElementById("chart-eda-district-brands");
    if (distCanvas) {
      destroyChart("edaDist");
      const dists = edaData.district_brands || [];
      charts.edaDist = new Chart(distCanvas, {
        type: "bar",
        data: {
          labels: dists.map((d) => d.district),
          datasets: [
            { label: "7-ELEVEN", data: dists.map((d) => d["7-ELEVEN"]), backgroundColor: "#e11d48" },
            { label: "全家", data: dists.map((d) => d["全家"]), backgroundColor: "#0284c7" },
            { label: "萊爾富", data: dists.map((d) => d["萊爾富"]), backgroundColor: "#d97706" },
            { label: "富達零售", data: dists.map((d) => d["富達零售"]), backgroundColor: "#64748b" },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom", labels: { boxWidth: 11, font: { size: 11.5 } } } },
          scales: {
            x: { stacked: true, grid: { display: false }, ticks: { font: { size: 11 } } },
            y: { stacked: true, grid: { color: "#e2e8f0" }, title: { display: true, text: "門市數 (家)" } },
          },
        },
      });
    }

    renderEdaMrtTop10(edaData, mrtMode || "ridership");
  }

  function renderEdaMrtTop10(edaData, mrtMode) {
    const canvas = document.getElementById("chart-eda-mrt-top10");
    if (!canvas) return;
    destroyChart("edaMrt");

    const titleEl = document.getElementById("eda-mrt-title");
    const isGrowth = mrtMode === "growth";
    const list = isGrowth ? edaData.top_10_growth_stations : edaData.top_10_ridership_stations;
    if (titleEl) {
      titleEl.textContent = isGrowth
        ? "Top 10 台北捷運站（人流平均年增率 %）"
        : "Top 10 台北捷運站（日均進出人次）";
    }

    charts.edaMrt = new Chart(canvas, {
      type: "bar",
      data: {
        labels: list.map((s) => s.station_name),
        datasets: [
          {
            label: isGrowth ? "平均年增率 (%)" : "日均進出人次",
            data: list.map((s) => (isGrowth ? s.avg_growth_rate_pct : Math.round(s.daily_ridership))),
            backgroundColor: isGrowth ? "#059669" : "#4f46e5",
            borderRadius: 5,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: {
            grid: { color: "#e2e8f0" },
            title: { display: true, text: isGrowth ? "年增率 (%)" : "人次 / 日" },
          },
          y: { grid: { display: false }, ticks: { font: { size: 11.5 } } },
        },
      },
    });
  }

  setDefaults();

  window.TaipeiCVS = window.TaipeiCVS || {};
  window.TaipeiCVS.chartsView = {
    renderSelectedLiRadar,
    renderMlModelsChart,
    renderMaupAblationChart,
    renderFeatureImportanceChart,
    renderPredActualScatter,
    renderClusterPcaChart,
    renderClusterSecondaryChart,
    renderEdaCharts,
    renderEdaMrtTop10,
  };
})();
