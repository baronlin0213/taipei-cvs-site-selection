(function () {
  "use strict";

  const TAIPEI_CENTER = [25.055, 121.545];
  const TAIPEI_ZOOM = 12;

  let map = null;
  let geoLayer = null;
  let mrtLayerGroup = null;
  let cvsLayerGroup = null;
  let schoolsLayerGroup = null;
  let rentLayerGroup = null;
  let busLayerGroup = null;
  let pointCanvasRenderer = null;
  let layerByLiKey = new Map();
  let mrtMarkerByName = new Map();

  function formatNumber(n, digits = 0) {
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

  function init(geojsonData, mrtData, cvsData, schoolsData, rentData, busData, callbacks) {
    const mcda = window.TaipeiCVS.mcda;

    map = L.map("leaflet-map", {
      center: TAIPEI_CENTER,
      zoom: TAIPEI_ZOOM,
      minZoom: 10,
      maxZoom: 18,
      preferCanvas: false,
    });

    const nlscGray = L.tileLayer(
      "https://wmts.nlsc.gov.tw/wmts/EMAP01/default/GoogleMapsCompatible/{z}/{y}/{x}",
      {
        maxZoom: 19,
        attribution:
          '資料來源：<a href="https://maps.nlsc.gov.tw/" target="_blank" rel="noopener">國土測繪圖資服務雲</a>',
      }
    );
    const nlscColor = L.tileLayer(
      "https://wmts.nlsc.gov.tw/wmts/EMAP/default/GoogleMapsCompatible/{z}/{y}/{x}",
      {
        maxZoom: 19,
        attribution:
          '資料來源：<a href="https://maps.nlsc.gov.tw/" target="_blank" rel="noopener">國土測繪圖資服務雲</a>',
      }
    );
    const osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors',
    });

    nlscGray.addTo(map);
    L.control
      .layers(
        {
          "臺灣電子地圖（灰階）": nlscGray,
          "臺灣電子地圖（彩色）": nlscColor,
          OpenStreetMap: osm,
        },
        null,
        { position: "topright" }
      )
      .addTo(map);

    layerByLiKey.clear();
    geoLayer = L.geoJSON(geojsonData, {
      style: () => ({
        fillColor: "#cbd5e1",
        weight: 0.9,
        color: "#64748b",
        fillOpacity: 0.72,
      }),
      onEachFeature: (feature, layer) => {
        const key = feature.properties.li_key;
        layerByLiKey.set(key, layer);

        layer.on("mouseover", () => {
          const state = callbacks.getState();
          const row = state.scoreMap.get(key);
          if (!row) return;
          const isSelected = state.selectedLiKey === key;
          if (!isSelected) {
            layer.setStyle({ weight: 2.2, color: "#0f172a" });
          }
          layer.bringToFront();
          const gapSign = row.market_gap_residual > 0 ? "+" : "";
          const html = [
            `<strong>${escapeHtml(row.district)} ${escapeHtml(row.li_name)}</strong>`,
            `綜合評分：<b>${formatNumber(row.site_score, 2)}</b>（第 ${row.site_rank} 名）`,
            `500m門市：${row.cvs_count_500m}｜預測：${formatNumber(row.predicted_cvs_500m, 1)}（缺口 ${gapSign}${formatNumber(row.market_gap_residual, 1)}）`,
            `500m公車：${row.bus_stop_count_500m} 處｜500m學校：${row.school_count_500m} 所`,
            `店面租金：${formatNumber(row.est_rent_per_ping, 0)} 元/坪（${row.is_rent_imputed ? "EB+ML補值" : `EB平滑 n=${row.li_rent_count}・自體${Math.round((row.rent_eb_self_weight || 0) * 100)}%`}）`,
            `客群：${escapeHtml(row.cluster_label)}｜最近捷運：${escapeHtml(row.nearest_mrt_station)}`,
          ].join("<br/>");
          layer.bindTooltip(html, { className: "li-tooltip", sticky: true, direction: "top" }).openTooltip();
        });

        layer.on("mouseout", () => {
          layer.closeTooltip();
          const state = callbacks.getState();
          styleSingleLayer(layer, key, state);
        });

        layer.on("click", () => {
          callbacks.onSelectLi(key);
        });
      },
    }).addTo(map);

    // MRT 73 stations overlay
    mrtLayerGroup = L.layerGroup();
    mrtMarkerByName.clear();
    mrtData.forEach((st) => {
      if (st.lat == null || st.lon == null) return;
      const radius = Math.max(4.5, Math.min(13, 3.8 + Math.sqrt(st.daily_ridership / 2800)));
      const color = mcda.getGrowthColor(st.avg_growth_rate_pct);
      const marker = L.circleMarker([st.lat, st.lon], {
        radius,
        fillColor: color,
        color: "#0f172a",
        weight: 1.4,
        fillOpacity: 0.9,
      });
      const gapSign = st.market_gap_residual > 0 ? "+" : "";
      const rentText =
        st.median_rent_ping != null
          ? `${formatNumber(st.median_rent_ping, 0)} 元/坪（n=${st.rent_tx_count}）`
          : `${formatNumber(st.est_rent_per_ping, 0)} 元/坪（鄰區推估）`;
      const popupHtml = [
        `<div style="font-size:12.5px;line-height:1.5;min-width:205px">`,
        `<strong>捷運 ${escapeHtml(st.station_name)}站</strong>（${escapeHtml(st.district)}）<br/>`,
        `日均進出：<b>${formatNumber(st.daily_ridership, 0)}</b> 人次<br/>`,
        `年均成長率：<b>${st.avg_growth_rate_pct > 0 ? "+" : ""}${formatNumber(st.avg_growth_rate_pct, 2)}%</b><br/>`,
        `出入口數：${st.exit_count} 處｜500m 公車：${st.bus_stop_count_500m || 0} 處｜500m 學校：${st.school_count_500m || 0} 所<br/>`,
        `周邊租金：${rentText}<br/>`,
        `500m 門市 / 預測：${st.cvs_count_500m} / ${formatNumber(st.predicted_cvs_500m, 1)}（缺口 ${gapSign}${formatNumber(st.market_gap_residual, 1)}）`,
        `</div>`,
      ].join("");
      marker.bindPopup(popupHtml);
      marker.bindTooltip(`${st.station_name} (${formatNumber(st.daily_ridership / 1000, 1)}k/日)`, {
        className: "li-tooltip",
        direction: "top",
      });
      marker.addTo(mrtLayerGroup);
      mrtMarkerByName.set(st.station_name, marker);
    });
    mrtLayerGroup.addTo(map);

    // Canvas renderer for high-density point overlays
    pointCanvasRenderer = L.canvas({ padding: 0.5 });

    // CVS points overlay
    cvsLayerGroup = L.layerGroup();
    const brands = cvsData.brands || ["7-ELEVEN", "全家", "萊爾富", "富達零售"];
    const brandColors = mcda.BRAND_COLORS;
    cvsData.points.forEach((pt) => {
      const [lon, lat, brandIdx, district, address, , groupSize] = pt;
      const brand = brands[brandIdx] || "其他";
      const color = brandColors[brandIdx] || "#64748b";
      const marker = L.circleMarker([lat, lon], {
        renderer: pointCanvasRenderer,
        radius: 3.1,
        fillColor: color,
        color: "#ffffff",
        weight: 0.6,
        fillOpacity: 0.88,
      });
      marker.bindPopup(
        `<div style="font-size:12px;line-height:1.45;min-width:190px">` +
          `<strong>${escapeHtml(brand)}</strong>（${escapeHtml(district)}）<br/>` +
          `${escapeHtml(address)}<br/>` +
          `<span style="color:#065f46;font-size:11px">精準門牌定位（同點店數：${groupSize}）</span></div>`
      );
      marker.addTo(cvsLayerGroup);
    });

    // Schools 283 points overlay
    schoolsLayerGroup = L.layerGroup();
    const schTypes = schoolsData.types || ["國小", "國中", "高中職", "特教學校", "市立大專校院"];
    const schColors = mcda.SCHOOL_TYPE_COLORS;
    schoolsData.points.forEach((pt) => {
      const [lon, lat, typeIdx, district, schoolName, address] = pt;
      const sType = schTypes[typeIdx] || "學校";
      const color = schColors[typeIdx] || "#2563eb";
      const marker = L.circleMarker([lat, lon], {
        renderer: pointCanvasRenderer,
        radius: 4.5,
        fillColor: color,
        color: "#ffffff",
        weight: 1.0,
        fillOpacity: 0.9,
      });
      marker.bindPopup(
        `<div style="font-size:12px;line-height:1.45;min-width:185px">` +
          `<span style="color:${color};font-weight:700">[${escapeHtml(sType)}]</span> <strong>${escapeHtml(schoolName)}</strong><br/>` +
          `${escapeHtml(district)}｜${escapeHtml(address)}</div>`
      );
      marker.addTo(schoolsLayerGroup);
    });

    // Commercial rent 272 points overlay
    rentLayerGroup = L.layerGroup();
    rentData.points.forEach((pt) => {
      const [lon, lat, district, address, rentSqm, rentPing] = pt;
      const color = mcda.getRentColor(rentPing);
      const radius = Math.max(4.0, Math.min(8.5, 3.2 + Math.sqrt(rentPing / 450)));
      const marker = L.circleMarker([lat, lon], {
        renderer: pointCanvasRenderer,
        radius,
        fillColor: color,
        color: "#0f172a",
        weight: 0.8,
        fillOpacity: 0.86,
      });
      marker.bindPopup(
        `<div style="font-size:12px;line-height:1.45;min-width:195px">` +
          `<strong>商業店面租金實價</strong>（${escapeHtml(district)}）<br/>` +
          `單坪租金：<b>${formatNumber(rentPing, 0)} 元/坪</b>（${formatNumber(rentSqm, 0)} 元/m²）<br/>` +
          `${escapeHtml(address)}</div>`
      );
      marker.addTo(rentLayerGroup);
    });

    // Taipei bus stops 3,407 points overlay (Canvas rendered for smoothness)
    busLayerGroup = L.layerGroup();
    (busData && busData.points ? busData.points : []).forEach((pt) => {
      const [lon, lat, stopId, district, name] = pt;
      const marker = L.circleMarker([lat, lon], {
        renderer: pointCanvasRenderer,
        radius: 2.3,
        fillColor: "#0284c7",
        color: "#ffffff",
        weight: 0.4,
        fillOpacity: 0.78,
      });
      marker.bindPopup(
        `<div style="font-size:12px;line-height:1.45;min-width:165px">` +
          `<strong>公車站牌：${escapeHtml(name)}</strong><br/>` +
          `站牌代碼：${escapeHtml(stopId)}｜${escapeHtml(district)}</div>`
      );
      marker.addTo(busLayerGroup);
    });
  }

  function getFillColor(row, colorMode) {
    const mcda = window.TaipeiCVS.mcda;
    if (colorMode === "gap") return mcda.getGapColor(row.market_gap_residual);
    if (colorMode === "rent") return mcda.getRentColor(row.est_rent_per_ping);
    if (colorMode === "schools") return mcda.getSchoolColor(row.school_count_500m);
    if (colorMode === "bus") return mcda.getBusColor(row.bus_stop_count_500m);
    if (colorMode === "cluster") return mcda.getClusterColor(row.cluster);
    if (colorMode === "cvs_density") return mcda.getCvsDensityColor(row.cvs_count_500m);
    if (colorMode === "pop_density") return mcda.getPopDensityColor(row.pop_density);
    return mcda.getMcdaColor(row.site_score);
  }

  function styleSingleLayer(layer, key, state) {
    const row = state.scoreMap.get(key);
    if (!row) return;
    const isMatched = state.filteredKeySet.has(key);
    const isSelected = state.selectedLiKey === key;

    if (!isMatched) {
      layer.setStyle({
        fillColor: "#e2e8f0",
        fillOpacity: 0.25,
        color: "#cbd5e1",
        weight: 0.5,
      });
      return;
    }

    layer.setStyle({
      fillColor: getFillColor(row, state.colorMode),
      fillOpacity: isSelected ? 0.92 : 0.78,
      color: isSelected ? "#0f172a" : "#ffffff",
      weight: isSelected ? 2.8 : 0.9,
    });
    if (isSelected) {
      layer.bringToFront();
    }
  }

  function updateChoropleth(state) {
    if (!geoLayer) return;
    layerByLiKey.forEach((layer, key) => {
      styleSingleLayer(layer, key, state);
    });
    updateLegend(state.colorMode, state.clusterProfiles);
  }

  function toggleLayerGroup(group, show) {
    if (!map || !group) return;
    if (show) {
      if (!map.hasLayer(group)) group.addTo(map);
    } else if (map.hasLayer(group)) {
      map.removeLayer(group);
    }
  }

  function setOverlays(showMrt, showCvs, showSchools, showRent, showBus) {
    toggleLayerGroup(mrtLayerGroup, showMrt);
    toggleLayerGroup(cvsLayerGroup, showCvs);
    toggleLayerGroup(schoolsLayerGroup, showSchools);
    toggleLayerGroup(rentLayerGroup, showRent);
    toggleLayerGroup(busLayerGroup, showBus);
  }

  function updateLegend(colorMode, clusterProfiles) {
    const el = document.getElementById("map-legend");
    if (!el) return;
    let html = "";

    if (colorMode === "mcda") {
      html = [
        `<div class="legend-title">模型綜合選址評分（鎖定）</div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#0f766e"></span><span>&ge; 64（首選熱區）</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#0d9488"></span><span>58 – 63.9</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#2dd4bf"></span><span>52 – 57.9</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#99f6e4"></span><span>46 – 51.9</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#fde68a"></span><span>40 – 45.9</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#fed7aa"></span><span>&lt; 40</span></div>`,
      ].join("");
    } else if (colorMode === "gap") {
      html = [
        `<div class="legend-title">ML 市場缺口殘差 (店)</div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#047857"></span><span>&ge; +10（高度潛力）</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#10b981"></span><span>+5 – +9.9</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#6ee7b7"></span><span>+2 – +4.9</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#f1f5f9"></span><span>-2 – +2（均衡）</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#fca5a5"></span><span>-5 – -2</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#ef4444"></span><span>-10 – -5</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#b91c1c"></span><span>&le; -10（紅海飽和）</span></div>`,
      ].join("");
    } else if (colorMode === "rent") {
      html = [
        `<div class="legend-title">估算店面租金 (元/坪)</div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#991b1b"></span><span>&ge; 4,000（高租區）</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#dc2626"></span><span>3,200 – 3,999</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#f97316"></span><span>2,600 – 3,199</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#facc15"></span><span>2,100 – 2,599</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#6ee7b7"></span><span>1,600 – 2,099</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#059669"></span><span>&lt; 1,600（親民）</span></div>`,
      ].join("");
    } else if (colorMode === "schools") {
      html = [
        `<div class="legend-title">500m 各級學校數</div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#4c1d95"></span><span>&ge; 5 所</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#6d28d9"></span><span>4 所</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#8b5cf6"></span><span>3 所</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#c4b5fd"></span><span>2 所</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#e0e7ff"></span><span>1 所</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#f8fafc"></span><span>0 所</span></div>`,
      ].join("");
    } else if (colorMode === "bus") {
      html = [
        `<div class="legend-title">500m 公車站牌數 (處)</div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#0c4a6e"></span><span>&ge; 32 處</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#0369a1"></span><span>25 – 31 處</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#0284c7"></span><span>18 – 24 處</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#38bdf8"></span><span>12 – 17 處</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#bae6fd"></span><span>6 – 11 處</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#f1f5f9"></span><span>0 – 5 處</span></div>`,
      ].join("");
    } else if (colorMode === "cluster") {
      const rows = (clusterProfiles || []).map((p) => {
        const c = window.TaipeiCVS.mcda.getClusterColor(p.cluster);
        return `<div class="legend-row"><span class="legend-dot" style="background:${c}"></span><span>${escapeHtml(p.label)} (${p.li_count})</span></div>`;
      });
      html = `<div class="legend-title">K-Means 客群 (k=4)</div>` + rows.join("");
    } else if (colorMode === "cvs_density") {
      html = [
        `<div class="legend-title">500m 門市數 (家)</div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#991b1b"></span><span>&ge; 25</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#dc2626"></span><span>18 – 24</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#f97316"></span><span>12 – 17</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#facc15"></span><span>7 – 11</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#bae6fd"></span><span>3 – 6</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#f1f5f9"></span><span>0 – 2</span></div>`,
      ].join("");
    } else if (colorMode === "pop_density") {
      html = [
        `<div class="legend-title">人口密度 (人/km²)</div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#312e81"></span><span>&ge; 50,000</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#4f46e5"></span><span>35,000 – 49,999</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#6366f1"></span><span>25,000 – 34,999</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#a5b4fc"></span><span>15,000 – 24,999</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#e0e7ff"></span><span>8,000 – 14,999</span></div>`,
        `<div class="legend-row"><span class="legend-swatch" style="background:#f8fafc"></span><span>&lt; 8,000</span></div>`,
      ].join("");
    }

    el.innerHTML = html;
  }

  function flyToLi(liKey) {
    if (!map) return;
    const layer = layerByLiKey.get(liKey);
    if (!layer) return;
    map.invalidateSize({ animate: false });
    const bounds = layer.getBounds();
    map.fitBounds(bounds, { maxZoom: 15, padding: [48, 48] });
  }

  function flyToMrt(stationName) {
    if (!map) return;
    const marker = mrtMarkerByName.get(stationName);
    if (!marker) return;
    if (!map.hasLayer(mrtLayerGroup)) {
      mrtLayerGroup.addTo(map);
      const chk = document.getElementById("toggle-mrt");
      if (chk) chk.checked = true;
    }
    map.invalidateSize({ animate: false });
    map.flyTo(marker.getLatLng(), 15, { duration: 0.7 });
    marker.openPopup();
  }

  function fitTaipei() {
    if (!map) return;
    map.setView(TAIPEI_CENTER, TAIPEI_ZOOM);
  }

  function invalidateSize() {
    if (map) {
      setTimeout(() => map.invalidateSize(), 60);
    }
  }

  window.TaipeiCVS = window.TaipeiCVS || {};
  window.TaipeiCVS.mapView = {
    init,
    updateChoropleth,
    setOverlays,
    flyToLi,
    flyToMrt,
    fitTaipei,
    invalidateSize,
  };
})();
