/* HI-AWSM front-end helpers: CSRF-aware fetch, chart builders, small utilities. */
(function () {
  const csrf = () => (document.querySelector('meta[name="csrf-token"]') || {}).content || '';
  window.HI = {
    csrfFetch(url, opts = {}) {
      opts.headers = Object.assign({ 'X-CSRFToken': csrf() }, opts.headers || {});
      opts.credentials = 'same-origin';
      return fetch(url, opts);
    },
    colors: { navy: '#1F2A5C', purple: '#6D3FC8', teal: '#2A9D8F', blue: '#3E6FD8', low: '#2E9E5B', med: '#E69A0C', high: '#C0392B', grey: '#9AA3C4', pink: '#D0508A' },
    palette: ['#6D3FC8', '#3E6FD8', '#2A9D8F', '#E69A0C', '#C0392B', '#D0508A', '#1F2A5C', '#8E9AE6'],
    chart(id, cfg) {
      const el = document.getElementById(id);
      if (!el || typeof Chart === 'undefined') return null;
      Chart.defaults.font.family = '"Segoe UI", system-ui, sans-serif';
      return new Chart(el, cfg);
    },
    bar(id, labels, datasets, opts = {}) {
      return this.chart(id, { type: 'bar', data: { labels, datasets }, options: Object.assign({ responsive: true, maintainAspectRatio: false, plugins: { legend: { display: datasets.length > 1 } }, scales: { y: { beginAtZero: true } } }, opts) });
    },
    line(id, labels, datasets, opts = {}) {
      return this.chart(id, { type: 'line', data: { labels, datasets }, options: Object.assign({ responsive: true, maintainAspectRatio: false, tension: .3 }, opts) });
    },
    doughnut(id, labels, data, colors) {
      return this.chart(id, { type: 'doughnut', data: { labels, datasets: [{ data, backgroundColor: colors || this.palette }] }, options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom' } } } });
    },
    riskColor(rg) { return rg < 0.2 ? '#2E9E5B' : rg < 0.5 ? '#E69A0C' : '#C0392B'; },
    fmt(v, d = 3) { return (v === null || v === undefined) ? '-' : Number(v).toFixed(d); },
    map(id, center, zoom) {
      if (typeof L === 'undefined') return null;
      const m = L.map(id).setView(center || [22.5, 79], zoom || 5);
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 18, attribution: '&copy; OpenStreetMap contributors' }).addTo(m);
      return m;
    }
  };
  document.addEventListener('DOMContentLoaded', function () {
    (window.__q || []).forEach(fn => { try { fn(); } catch (e) { console.error(e); } });
    window.onReady = fn => fn();
    const t = document.getElementById('sidebarToggle'), s = document.querySelector('.sidebar');
    if (t && s) t.addEventListener('click', () => s.classList.toggle('open'));
    document.querySelectorAll('.alert-auto').forEach(a => setTimeout(() => { a.classList.remove('show'); }, 8000));
  });
})();
