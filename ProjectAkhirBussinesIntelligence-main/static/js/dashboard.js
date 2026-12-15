const OCEAN_900 = '#082f49';
const OCEAN_700 = '#0369a1';
const OCEAN_600 = '#0284c7';
const OCEAN_500 = '#0ea5e9';
const OCEAN_300 = '#7dd3fc';
const OCEAN_200 = '#bae6fd';
const CORAL = '#e11d48';

Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
Chart.defaults.color = '#475569';

const charts = {};
let edaLoaded = false;
let modelLoaded = false;
let explorerLoaded = false;
let allCoefficients = [];
let usesLogModel = false;

let expState = { page: 1, totalPages: 1 };

function fmtRp(val) {
  const num = Number(val);
  if (Math.abs(num) >= 1e9) return `Rp ${(num / 1e9).toFixed(2)} miliar`;
  return `Rp ${(num / 1e6).toFixed(0)} juta`;
}

function makeChart(id, config) {
  if (charts[id]) charts[id].destroy();
  const ctx = document.getElementById(id).getContext('2d');
  charts[id] = new Chart(ctx, config);
}

// Navigation
const tabTitles = {
  overview: 'Ringkasan Eksekutif',
  estimator: 'Estimator Harga Rumah (Live)',
  eda: 'Eksplorasi Data (EDA)',
  model: 'Evaluasi & Diagnostik Model',
  coefficients: 'Koefisien & Faktor Pengaruh',
  explorer: 'Eksplorasi Data Rumah & Ekspor CSV',
};

document.querySelectorAll('.nav-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll('.nav-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    document.getElementById(`tab-${tab}`).classList.add('active');
    document.getElementById('topbar-title').textContent = tabTitles[tab] || 'Dashboard';
    document.getElementById('sidebar').classList.remove('open');

    if (tab === 'eda' && !edaLoaded) loadEDA();
    if ((tab === 'model' || tab === 'coefficients') && !modelLoaded) loadModelDetails();
    if (tab === 'explorer' && !explorerLoaded) {
      loadOutputs();
      loadHouses();
    }
  });
});

document.getElementById('menuToggle').addEventListener('click', () => {
  document.getElementById('sidebar').classList.toggle('open');
});

// 1. Load Overview & Estimator Options
async function loadOverview() {
  const res = await fetch('/api/overview');
  const data = await res.json();
  const k = data.kpis;
  usesLogModel = k.uses_log;

  document.getElementById('sidebar-best-model').textContent = k.best_model;
  document.getElementById('sidebar-data-info').textContent = `${k.clean_rows.toLocaleString('id-ID')} rumah (${k.train_rows}/${k.test_rows})`;
  document.getElementById('topbar-r2').textContent = `R² Testing: ${k.r2_testing}`;

  const cities = data.per_kota;

  // Cleaning log
  document.getElementById('cleaning-log-body').innerHTML = data.cleaning_log
    .map((r) => `
      <tr>
        <td><strong>${r.Tahap}</strong></td>
        <td>${r.Jumlah_Baris.toLocaleString('id-ID')}</td>
        <td><span class="badge ${r.Baris_Dihapus > 0 ? 'badge-amber' : 'badge-teal'}">-${r.Baris_Dihapus.toLocaleString('id-ID')}</span></td>
      </tr>
    `).join('');

  // Insights
  const topCity = cities[0];
  const lowCity = cities[cities.length - 1];
  document.getElementById('overview-insights').innerHTML = `
    <div class="insight-item"><strong>Wilayah Termahal vs Terjangkau:</strong> <strong>${topCity.city}</strong> memiliki median harga tertinggi sebesar <strong>${fmtRp(topCity.Median_Harga)}</strong> (${topCity.Jumlah} unit), sedangkan <strong>${lowCity.city}</strong> terendah sebesar <strong>${fmtRp(lowCity.Median_Harga)}</strong>.</div>
    <div class="insight-item"><strong>Performa Model Terpilih:</strong> <strong>${k.best_model}</strong> mampu menjelaskan <strong>${(k.r2_testing * 100).toFixed(1)}%</strong> variasi harga rumah pada data testing (659 unit) dengan MAE <strong>${k.mae_testing_fmt}</strong>.</div>
    <div class="insight-item"><strong>Kualitas Data:</strong> Dari 3.553 iklan properti mentah, sebanyak <strong>${(k.raw_rows - k.clean_rows).toLocaleString('id-ID')}</strong> baris duplikat/kosong/outlier ekstrem (persentil 1–99) dibersihkan sehingga menyisakan <strong>${k.clean_rows.toLocaleString('id-ID')}</strong> baris valid.</div>
    <div class="insight-item"><strong>Ketimpangan Distribusi:</strong> Rata-rata harga (${k.mean_price_fmt}) lebih dari 2× lipat median (${k.median_price_fmt}), menandakan adanya properti mewah berharga tinggi yang menarik rata-rata ke atas.</div>
  `;

  // Populate Estimator, Power BI Slicers & Explorer dropdowns
  const kat = data.options.categorical;
  fillSelect('in-city', kat.city || []);
  fillSelect('in-certificate', kat.certificate || []);
  fillSelect('in-furnishing', kat.furnishing || []);

  const appendOpts = (id, items) => {
    const el = document.getElementById(id);
    items.forEach((v) => {
      const opt = document.createElement('option');
      opt.value = v;
      opt.textContent = v;
      el.appendChild(opt);
    });
  };
  appendOpts('pbi-city', kat.city || []);
  appendOpts('pbi-cert', kat.certificate || []);
  appendOpts('pbi-furn', kat.furnishing || []);

  const expCity = document.getElementById('exp-city');
  (kat.city || []).forEach((c) => {
    const opt = document.createElement('option');
    opt.value = c;
    opt.textContent = c;
    expCity.appendChild(opt);
  });

  // Trigger initial Power BI canvas & prediction
  loadPowerBICanvas();
  runPredict();
}

function getPbiFilters() {
  const sizeVal = document.getElementById('pbi-size').value;
  let min_building = '';
  let max_building = '';
  if (sizeVal !== 'all') {
    const [lo, hi] = sizeVal.split('-');
    min_building = lo;
    max_building = hi;
  }
  return {
    city: document.getElementById('pbi-city').value,
    split: document.getElementById('pbi-split').value,
    certificate: document.getElementById('pbi-cert').value,
    furnishing: document.getElementById('pbi-furn').value,
    size: sizeVal,
    min_building,
    max_building,
  };
}

function renderFilterChips(f) {
  const chips = [];
  if (f.city !== 'Semua') chips.push({ key: 'pbi-city', def: 'Semua', label: `Kota: ${f.city}` });
  if (f.split !== 'Semua') chips.push({ key: 'pbi-split', def: 'Semua', label: `Split: ${f.split}` });
  if (f.certificate !== 'Semua') chips.push({ key: 'pbi-cert', def: 'Semua', label: `Sertifikat: ${f.certificate}` });
  if (f.furnishing !== 'Semua') chips.push({ key: 'pbi-furn', def: 'Semua', label: `Perabot: ${f.furnishing}` });
  if (f.size !== 'all') chips.push({ key: 'pbi-size', def: 'all', label: `Luas Bangunan: ${f.size} m²` });

  const el = document.getElementById('pbi-chips');
  if (chips.length === 0) {
    el.innerHTML = '<span style="font-size:11.5px;color:#64748b;">Tidak ada filter aktif (menampilkan seluruh data Jabodetabek).</span>';
    return;
  }
  el.innerHTML = chips.map((c) => `
    <button type="button" class="filter-chip" onclick="clearSingleSlicer('${c.key}','${c.def}')">
      ${c.label} <span>✕</span>
    </button>
  `).join('');
}

window.clearSingleSlicer = (id, defVal) => {
  document.getElementById(id).value = defVal;
  loadPowerBICanvas();
};

window.toggleCityCrossFilter = (cityName) => {
  const el = document.getElementById('pbi-city');
  el.value = el.value === cityName ? 'Semua' : cityName;
  loadPowerBICanvas();
};

async function loadPowerBICanvas() {
  const f = getPbiFilters();
  renderFilterChips(f);

  const qs = new URLSearchParams();
  if (f.city !== 'Semua') qs.set('city', f.city);
  if (f.split !== 'Semua') qs.set('split', f.split);
  if (f.certificate !== 'Semua') qs.set('certificate', f.certificate);
  if (f.furnishing !== 'Semua') qs.set('furnishing', f.furnishing);
  if (f.min_building) qs.set('min_building', f.min_building);
  if (f.max_building) qs.set('max_building', f.max_building);

  const res = await fetch(`/api/powerbi?${qs.toString()}`);
  const d = await res.json();
  const k = d.kpis;
  const deltaSign = k.delta_vs_global_pct >= 0 ? '+' : '';

  document.getElementById('overview-kpis').innerHTML = `
    <div class="kpi-card highlight">
      <div class="kpi-label">Unit Terfilter</div>
      <div class="kpi-value">${k.total_units.toLocaleString('id-ID')}</div>
      <div class="kpi-sub">${k.share_pct}% dari total dataset</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Median Harga Terfilter</div>
      <div class="kpi-value">${k.median_price_fmt}</div>
      <div class="kpi-sub">${deltaSign}${k.delta_vs_global_pct}% vs median Jabodetabek</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Median Harga / m² (LB)</div>
      <div class="kpi-value">${k.price_per_m2_fmt}</div>
      <div class="kpi-sub">Rata-rata: ${k.mean_price_fmt}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">R² (Subset Terfilter)</div>
      <div class="kpi-value">${(k.r2 * 100).toFixed(1)}%</div>
      <div class="kpi-sub">Skor R² = ${k.r2}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">MAE (Subset Terfilter)</div>
      <div class="kpi-value">${k.mae_fmt}</div>
      <div class="kpi-sub">Rata-rata error absolut</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">MAPE (Subset Terfilter)</div>
      <div class="kpi-value">${k.mape}%</div>
      <div class="kpi-sub">Persentase error rata-rata</div>
    </div>
  `;

  if (d.empty) {
    document.getElementById('pbi-matrix-body').innerHTML =
      '<tr><td colspan="5" style="text-align:center;color:#64748b;">Tidak ada data yang cocok dengan kombinasi filter ini.</td></tr>';
    return;
  }

  // 1. Certificate Donut
  const palette = [OCEAN_900, OCEAN_600, OCEAN_500, OCEAN_300, '#94a3b8'];
  makeChart('chartPbiCert', {
    type: 'doughnut',
    data: {
      labels: d.by_certificate.map((c) => c.certificate),
      datasets: [{
        data: d.by_certificate.map((c) => c.Jumlah),
        backgroundColor: palette,
        borderWidth: 2,
        borderColor: '#ffffff',
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '62%',
      plugins: { legend: { position: 'bottom' } },
    },
  });

  // 2. Clickable City Bar Chart
  const cities = d.by_city;
  makeChart('chartCityPrice', {
    type: 'bar',
    data: {
      labels: cities.map((c) => c.city),
      datasets: [
        {
          label: 'Median Harga (Miliar Rp)',
          data: cities.map((c) => +(c.Median_Harga / 1e9).toFixed(2)),
          backgroundColor: cities.map((c) => (f.city === 'Semua' || f.city === c.city ? OCEAN_600 : OCEAN_200)),
          borderRadius: 6,
        },
        {
          label: 'Rata-rata Harga (Miliar Rp)',
          data: cities.map((c) => +(c.Rata2_Harga / 1e9).toFixed(2)),
          backgroundColor: OCEAN_300,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      onClick: (_, elements) => {
        if (elements.length > 0) {
          const idx = elements[0].index;
          toggleCityCrossFilter(cities[idx].city);
        }
      },
      plugins: { legend: { position: 'top' } },
      scales: { y: { beginAtZero: true, title: { display: true, text: 'Miliar Rp' } } },
    },
  });

  // 3. Bedrooms Column Chart
  makeChart('chartPbiBed', {
    type: 'bar',
    data: {
      labels: d.by_bedrooms.map((b) => b.label),
      datasets: [{
        label: 'Median Harga (Miliar Rp)',
        data: d.by_bedrooms.map((b) => +(b.Median_Harga / 1e9).toFixed(2)),
        backgroundColor: OCEAN_700,
        borderRadius: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, title: { display: true, text: 'Miliar Rp' } } },
    },
  });

  // 4. Power BI Matrix Table with Inline Data Bars
  document.getElementById('pbi-matrix-body').innerHTML = cities.map((c) => {
    const activeCls = f.city === c.city ? 'matrix-row-active' : '';
    const mapeVal = Number(c.MAPE || 0).toFixed(1);
    const mapeCls = mapeVal <= 40 ? 'badge-teal' : mapeVal <= 65 ? 'badge-amber' : 'badge-red';
    return `
      <tr class="matrix-row-clickable ${activeCls}" onclick="toggleCityCrossFilter('${c.city}')">
        <td><strong>${c.city}</strong></td>
        <td>${c.Jumlah.toLocaleString('id-ID')} <small style="color:#64748b;">(${c['Share_%']}%)</small></td>
        <td>
          <div class="data-bar-wrap">
            <span style="min-width:95px;font-weight:700;">${c.Median_Fmt}</span>
            <div class="data-bar-track"><div class="data-bar-fill" style="width:${c['Bar_%']}%"></div></div>
          </div>
        </td>
        <td>${Math.round(c.Median_LB)} m²</td>
        <td><span class="badge ${mapeCls}">${mapeVal}%</span></td>
      </tr>
    `;
  }).join('');

  // 5. Filtered Actual vs Predicted Scatter
  const maxS = Math.max(1, ...d.scatter.map((p) => Math.max(p.x, p.y)));
  makeChart('chartPbiScatter', {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Properti Terfilter',
          data: d.scatter,
          backgroundColor: 'rgba(2, 132, 199, 0.48)',
          pointRadius: 3.5,
        },
        {
          label: 'Garis Ideal (y = x)',
          type: 'line',
          data: [{ x: 0, y: 0 }, { x: maxS, y: maxS }],
          borderColor: CORAL,
          borderDash: [5, 4],
          pointRadius: 0,
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: 'Aktual (Miliar Rp)' } },
        y: { title: { display: true, text: 'Estimasi (Miliar Rp)' } },
      },
    },
  });

  // 6. Top 8 Factors Horizontal Bar
  const tf = [...d.top_factors].reverse();
  makeChart('chartPbiFactors', {
    type: 'bar',
    data: {
      labels: tf.map((x) => x.Fitur),
      datasets: [{
        label: 'Beta Terstandar',
        data: tf.map((x) => x.Beta_Terstandar),
        backgroundColor: tf.map((x) => (x.Beta_Terstandar >= 0 ? OCEAN_600 : CORAL)),
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: 'Beta Terstandar' } } },
    },
  });
}

['pbi-city', 'pbi-split', 'pbi-cert', 'pbi-furn', 'pbi-size'].forEach((id) => {
  document.getElementById(id).addEventListener('change', loadPowerBICanvas);
});

document.getElementById('btn-reset-slicers').addEventListener('click', () => {
  document.getElementById('pbi-city').value = 'Semua';
  document.getElementById('pbi-split').value = 'Semua';
  document.getElementById('pbi-cert').value = 'Semua';
  document.getElementById('pbi-furn').value = 'Semua';
  document.getElementById('pbi-size').value = 'all';
  loadPowerBICanvas();
});

function fillSelect(id, options) {
  const el = document.getElementById(id);
  el.innerHTML = options.map((o) => `<option value="${o}">${o}</option>`).join('');
}

// 2. Estimator & What-If
const presets = {
  depok: { city: 'Depok', land_size_m2: 90, building_size_m2: 70, bedrooms: 3, bathrooms: 2, floors: 1, carports: 1, garages: 0, maid_bedrooms: 0, electricity: 2200 },
  jaksel: { city: 'Jakarta Selatan', land_size_m2: 200, building_size_m2: 220, bedrooms: 4, bathrooms: 4, floors: 2, carports: 2, garages: 1, maid_bedrooms: 1, electricity: 4400 },
  tangerang: { city: 'Tangerang', land_size_m2: 120, building_size_m2: 110, bedrooms: 3, bathrooms: 3, floors: 2, carports: 2, garages: 0, maid_bedrooms: 0, electricity: 2200 },
  bekasi: { city: 'Bekasi', land_size_m2: 72, building_size_m2: 45, bedrooms: 2, bathrooms: 1, floors: 1, carports: 1, garages: 0, maid_bedrooms: 0, electricity: 1300 },
};

document.querySelectorAll('.preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = presets[btn.dataset.preset];
    if (!p) return;
    if ([...document.getElementById('in-city').options].some((o) => o.value === p.city)) {
      document.getElementById('in-city').value = p.city;
    }
    document.getElementById('in-land').value = p.land_size_m2;
    document.getElementById('in-building').value = p.building_size_m2;
    document.getElementById('in-bedrooms').value = p.bedrooms;
    document.getElementById('in-bathrooms').value = p.bathrooms;
    document.getElementById('in-floors').value = p.floors;
    document.getElementById('in-carports').value = p.carports;
    document.getElementById('in-garages').value = p.garages;
    document.getElementById('in-maid-bed').value = p.maid_bedrooms;
    document.getElementById('in-electricity').value = p.electricity;
    syncSliderLabels();
    runPredict();
  });
});

function syncSliderLabels() {
  document.getElementById('lbl-land').textContent = `${document.getElementById('in-land').value} m²`;
  document.getElementById('lbl-building').textContent = `${document.getElementById('in-building').value} m²`;
  document.getElementById('lbl-bedrooms').textContent = document.getElementById('in-bedrooms').value;
  document.getElementById('lbl-bathrooms').textContent = document.getElementById('in-bathrooms').value;
  document.getElementById('lbl-floors').textContent = document.getElementById('in-floors').value;
  document.getElementById('lbl-carports').textContent = document.getElementById('in-carports').value;
}

let predictTimer = null;
document.getElementById('estimator-form').addEventListener('input', () => {
  syncSliderLabels();
  clearTimeout(predictTimer);
  predictTimer = setTimeout(runPredict, 150);
});

async function runPredict() {
  const form = document.getElementById('estimator-form');
  const fd = new FormData(form);
  const payload = Object.fromEntries(fd.entries());

  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const d = await res.json();

  document.getElementById('res-price').textContent = d.predicted_fmt;
  document.getElementById('res-range').textContent = `Rentang Kepercayaan 80%: ${d.low_fmt} s/d ${d.high_fmt}`;
  document.getElementById('res-per-building').textContent = `${d.price_per_m2_building_fmt}/m²`;
  document.getElementById('res-per-land').textContent = `${d.price_per_m2_land_fmt}/m²`;

  const diff = d['diff_vs_city_median_%'];
  const diffSign = diff >= 0 ? '+' : '';
  document.getElementById('res-vs-city').textContent = `${diffSign}${diff}% (${d.city_median_fmt})`;

  // What-If chart
  makeChart('chartWhatIf', {
    type: 'line',
    data: {
      labels: d.whatif_building.map((w) => `${w.size} m²`),
      datasets: [{
        label: 'Estimasi Harga (Miliar Rp)',
        data: d.whatif_building.map((w) => w.price_billion),
        borderColor: OCEAN_600,
        backgroundColor: 'rgba(2, 132, 199, 0.12)',
        fill: true,
        tension: 0.25,
        pointRadius: 3,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { title: { display: true, text: 'Miliar Rp' } } },
    },
  });

  // Contributions table
  document.getElementById('contrib-body').innerHTML = d.contributions.map((c) => {
    const valStr = usesLogModel
      ? `${c.pengaruh_persen >= 0 ? '+' : ''}${c.pengaruh_persen}%`
      : `${c.kontribusi_log_atau_rp >= 0 ? '+' : ''}${fmtRp(c.kontribusi_log_atau_rp)}`;
    const badgeCls = c.kontribusi_log_atau_rp >= 0 ? 'badge-blue' : 'badge-red';
    return `
      <tr>
        <td><strong>${c.fitur}</strong></td>
        <td>${c.nilai_input}</td>
        <td>${usesLogModel ? c.koefisien : fmtRp(c.koefisien)}</td>
        <td><span class="badge ${badgeCls}">${valStr}</span></td>
      </tr>
    `;
  }).join('');
}

// 3. Load EDA
async function loadEDA() {
  edaLoaded = true;
  const res = await fetch('/api/eda');
  const d = await res.json();

  document.getElementById('eda-skew-price').textContent = `Skewness harga: ${d.hist_price.skewness} (condong kanan)`;
  document.getElementById('eda-skew-log').textContent = `Skewness log(harga): ${d.hist_log_price.skewness} (lebih simetris)`;
  document.getElementById('eda-corr-land').textContent = `Korelasi Pearson r = ${d.corr_land}`;
  document.getElementById('eda-corr-building').textContent = `Korelasi Pearson r = ${d.corr_building}`;

  makeChart('chartHistPrice', {
    type: 'bar',
    data: {
      labels: d.hist_price.labels,
      datasets: [{ label: 'Jumlah Rumah', data: d.hist_price.counts, backgroundColor: OCEAN_500, borderRadius: 3 }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  makeChart('chartHistLog', {
    type: 'bar',
    data: {
      labels: d.hist_log_price.labels,
      datasets: [{ label: 'Jumlah Rumah', data: d.hist_log_price.counts, backgroundColor: OCEAN_900, borderRadius: 3 }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  makeChart('chartScatterLand', {
    type: 'scatter',
    data: {
      datasets: [{
        label: 'Rumah',
        data: d.scatter_land,
        backgroundColor: 'rgba(2, 132, 199, 0.45)',
        pointRadius: 3.5,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: 'Luas Tanah (m²)' } },
        y: { title: { display: true, text: 'Harga (Miliar Rp)' } },
      },
    },
  });

  makeChart('chartScatterBuilding', {
    type: 'scatter',
    data: {
      datasets: [{
        label: 'Rumah',
        data: d.scatter_building,
        backgroundColor: 'rgba(3, 105, 161, 0.45)',
        pointRadius: 3.5,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: 'Luas Bangunan (m²)' } },
        y: { title: { display: true, text: 'Harga (Miliar Rp)' } },
      },
    },
  });

  // Correlation Matrix Table
  const labels = d.correlation.labels;
  const mat = d.correlation.matrix;
  let html = '<thead><tr><th>Variabel</th>' + labels.map((l) => `<th>${l.replace('_m2', '').replace('_in_rp', '')}</th>`).join('') + '</tr></thead><tbody>';
  mat.forEach((row, i) => {
    html += `<tr><th style="text-align:left; background:#f0f9ff;">${labels[i]}</th>`;
    row.forEach((val) => {
      const alpha = Math.min(0.85, Math.abs(val) * 0.85);
      const bg = val >= 0 ? `rgba(2, 132, 199, ${alpha})` : `rgba(225, 29, 72, ${alpha})`;
      const fg = Math.abs(val) > 0.48 ? '#ffffff' : '#0f172a';
      html += `<td style="background:${bg}; color:${fg}; font-weight:600;">${val.toFixed(2)}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody>';
  document.getElementById('corr-matrix-table').innerHTML = html;
}

// 4. Load Model Details & Coefficients
async function loadModelDetails() {
  modelLoaded = true;
  const res = await fetch('/api/model');
  const d = await res.json();

  document.getElementById('cv-summary-text').textContent =
    `5-Fold CV R² Model A: ${d.cv.model_A_mean} (±${d.cv.model_A_std}) | Model B (log): ${d.cv.model_B_mean} (±${d.cv.model_B_std})`;

  document.getElementById('eval-table-body').innerHTML = d.evaluasi.map((r) => {
    const isBest = r.Model === d.best_name && r.Data === 'Testing';
    return `
      <tr style="${isBest ? 'background:#e0f2fe; font-weight:700;' : ''}">
        <td>${r.Model} ${isBest ? '<span class="badge badge-blue">Terpilih</span>' : ''}</td>
        <td><span class="badge ${r.Data === 'Testing' ? 'badge-teal' : 'badge-amber'}">${r.Data}</span></td>
        <td>${fmtRp(r.MAE)}</td>
        <td>${fmtRp(r.RMSE)}</td>
        <td>${r['MAPE_%'].toFixed(2)}%</td>
        <td>${r.R2.toFixed(4)}</td>
      </tr>
    `;
  }).join('');

  // Actual vs Pred
  const maxVal = Math.max(...d.actual_vs_pred.map((p) => Math.max(p.x, p.y)));
  makeChart('chartActualPred', {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Data Testing',
          data: d.actual_vs_pred,
          backgroundColor: 'rgba(2, 132, 199, 0.48)',
          pointRadius: 3.5,
        },
        {
          label: 'Garis Ideal (y = x)',
          type: 'line',
          data: [{ x: 0, y: 0 }, { x: maxVal, y: maxVal }],
          borderColor: CORAL,
          borderDash: [6, 4],
          pointRadius: 0,
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: 'Harga Aktual (Miliar Rp)' } },
        y: { title: { display: true, text: 'Harga Estimasi (Miliar Rp)' } },
      },
    },
  });

  // Residual Hist
  document.getElementById('resid-bias-text').textContent = `Rata-rata residual testing (bias): ${d.residual_hist.bias_fmt}`;
  makeChart('chartResidHist', {
    type: 'bar',
    data: {
      labels: d.residual_hist.labels,
      datasets: [{ label: 'Frekuensi', data: d.residual_hist.counts, backgroundColor: OCEAN_900, borderRadius: 3 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: 'Residual (Miliar Rp)' } } },
    },
  });

  // Residual vs Fitted
  document.getElementById('diag-hetero-text').textContent =
    `Korelasi |residual| dengan fitted: ${d.diagnostics.corr_abs_resid_fitted} (indikasi heteroskedastisitas)`;
  makeChart('chartResidFitted', {
    type: 'scatter',
    data: {
      datasets: [{
        label: 'Residual',
        data: d.diagnostics.resid_vs_fitted,
        backgroundColor: 'rgba(2, 132, 199, 0.42)',
        pointRadius: 3,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: 'Nilai Fitted' } },
        y: { title: { display: true, text: 'Residual' } },
      },
    },
  });

  // Q-Q Plot
  document.getElementById('diag-norm-text').textContent =
    `Skewness: ${d.diagnostics.skewness_resid} | Excess Kurtosis: ${d.diagnostics.kurtosis_resid}`;
  const qqPts = d.diagnostics.qq_points;
  const minQ = qqPts[0]?.x ?? -3;
  const maxQ = qqPts[qqPts.length - 1]?.x ?? 3;
  const { slope, intercept } = d.diagnostics.qq_line;
  makeChart('chartQQ', {
    type: 'scatter',
    data: {
      datasets: [
        { label: 'Kuantil Residual', data: qqPts, backgroundColor: OCEAN_600, pointRadius: 3 },
        {
          label: 'Garis Normal',
          type: 'line',
          data: [{ x: minQ, y: slope * minQ + intercept }, { x: maxQ, y: slope * maxQ + intercept }],
          borderColor: CORAL,
          pointRadius: 0,
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: 'Kuantil Teoritis Normal' } },
        y: { title: { display: true, text: 'Kuantil Residual Terurut' } },
      },
    },
  });

  // Coefficients Chart & Table
  allCoefficients = d.coefficients;
  const top12 = allCoefficients.slice(0, 12).reverse();
  makeChart('chartCoefs', {
    type: 'bar',
    data: {
      labels: top12.map((c) => c.Fitur),
      datasets: [{
        label: 'Beta Terstandar',
        data: top12.map((c) => c.Beta_Terstandar),
        backgroundColor: top12.map((c) => (c.Beta_Terstandar >= 0 ? OCEAN_600 : CORAL)),
        borderRadius: 5,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: 'Koefisien Terstandar (Beta)' } } },
    },
  });

  if (d.ols_summary && d.ols_summary.r2_train !== undefined) {
    document.getElementById('ols-summary-desc').textContent =
      `Intercept: ${d.uses_log ? d.intercept : fmtRp(d.intercept)} | R² Training: ${d.ols_summary.r2_train} | Adj. R²: ${d.ols_summary.adj_r2_train}`;
  }
  renderCoefficientsTable('');
}

function renderCoefficientsTable(query) {
  const q = query.toLowerCase();
  const filtered = allCoefficients.filter((c) => c.Fitur.toLowerCase().includes(q));
  document.getElementById('coef-table-body').innerHTML = filtered.map((c) => {
    const pval = c.p_value !== null && c.p_value !== undefined ? Number(c.p_value) : null;
    let sigBadge = '-';
    if (pval !== null) {
      const stars = pval < 0.001 ? '***' : pval < 0.01 ? '**' : pval < 0.05 ? '*' : 'ns';
      const cls = pval < 0.05 ? 'badge-teal' : 'badge-amber';
      sigBadge = `${pval.toExponential(2)} <span class="badge ${cls}">${stars}</span>`;
    }
    const vif = c.VIF !== null && c.VIF !== undefined ? Number(c.VIF) : null;
    let vifBadge = '-';
    if (vif !== null) {
      const vCls = vif > 10 ? 'badge-red' : vif > 5 ? 'badge-amber' : 'badge-teal';
      vifBadge = `<span class="badge ${vCls}">${vif.toFixed(2)}</span>`;
    }
    return `
      <tr>
        <td><strong>${c.Fitur}</strong></td>
        <td>${usesLogModel ? c.Koefisien.toFixed(4) : fmtRp(c.Koefisien)}</td>
        <td><strong>${c.Beta_Terstandar.toFixed(4)}</strong></td>
        <td><span class="badge ${c.Arah === 'Positif' ? 'badge-blue' : 'badge-red'}">${c.Arah}</span></td>
        <td>${sigBadge}</td>
        <td>${vifBadge}</td>
      </tr>
    `;
  }).join('');
}

document.getElementById('coef-search').addEventListener('input', (e) => {
  renderCoefficientsTable(e.target.value);
});

// 5. Explorer & Exports
async function loadOutputs() {
  const res = await fetch('/api/outputs');
  const d = await res.json();
  document.getElementById('export-list').innerHTML = d.files.map((f) => `
    <div class="export-card">
      <div>
        <div class="fname">${f.name}</div>
        <div class="fsize">${f.size_kb} KB</div>
      </div>
      <a href="/api/export/${f.name}" class="btn-outline">Unduh</a>
    </div>
  `).join('');
}

async function loadHouses() {
  explorerLoaded = true;
  const city = document.getElementById('exp-city').value;
  const split = document.getElementById('exp-split').value;
  const sort_by = document.getElementById('exp-sort').value;
  const search = document.getElementById('exp-search').value;

  const qs = new URLSearchParams({
    city, split, sort_by, sort_dir: 'desc', search, page: expState.page, per_page: 12,
  });
  const res = await fetch(`/api/houses?${qs.toString()}`);
  const d = await res.json();

  expState.page = d.page;
  expState.totalPages = d.total_pages;
  document.getElementById('exp-page-info').textContent =
    `Menampilkan halaman ${d.page} dari ${d.total_pages} (${d.total.toLocaleString('id-ID')} rumah)`;

  document.getElementById('explorer-body').innerHTML = d.rows.map((r) => `
    <tr>
      <td style="max-width:250px;"><strong>${r.title}</strong></td>
      <td>${r.city}<br><small style="color:#64748b;">${r.district}</small></td>
      <td>${r.land_size_m2 ?? '-'} / ${r.building_size_m2 ?? '-'}</td>
      <td>${r.bedrooms ?? '-'} / ${r.bathrooms ?? '-'}</td>
      <td><span class="badge ${r.split === 'Testing' ? 'badge-teal' : 'badge-blue'}">${r.split}</span></td>
      <td><strong>${r.actual_fmt}</strong></td>
      <td>${r.predicted_fmt}</td>
      <td><span class="badge ${r['ape_%'] <= 25 ? 'badge-teal' : r['ape_%'] <= 50 ? 'badge-amber' : 'badge-red'}">${r['ape_%']}%</span></td>
    </tr>
  `).join('');
}

['exp-city', 'exp-split', 'exp-sort'].forEach((id) => {
  document.getElementById(id).addEventListener('change', () => {
    expState.page = 1;
    loadHouses();
  });
});

let expTimer = null;
document.getElementById('exp-search').addEventListener('input', () => {
  clearTimeout(expTimer);
  expTimer = setTimeout(() => {
    expState.page = 1;
    loadHouses();
  }, 250);
});

document.getElementById('exp-prev').addEventListener('click', () => {
  if (expState.page > 1) {
    expState.page -= 1;
    loadHouses();
  }
});

document.getElementById('exp-next').addEventListener('click', () => {
  if (expState.page < expState.totalPages) {
    expState.page += 1;
    loadHouses();
  }
});

// Init
loadOverview();
