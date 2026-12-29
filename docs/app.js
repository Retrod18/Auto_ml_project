import { T, $, $$, bars, scene, load, esc } from './lib.js';

const SAMPLES = {
  Wine: { file: 'samples/wine.csv', target: 'cultivar', about: '178 Italian wines, 13 lab measurements. Which of three grape varieties is it?' },
  'California homes': { file: 'samples/california.csv', target: 'MedHouseVal', about: 'A sample of 608 districts from the California Housing project. What are homes worth?' },
};
const METRIC = { accuracy: 'Accuracy on held-back rows', r2_score: 'R² on held-back rows', silhouette_score: 'Silhouette score' };
const nice = (n) => n.replace(/^XGB/, 'XGBoost ').replace(/([a-z])([A-Z])/g, '$1 $2').replace(/ (Classifier|Regressor)$/, '').replace('KNeighbors', 'K-nearest neighbours').replace('SVC', 'Support vectors').replace('SVR', 'Support vectors').trim();

/* A small CSV reader for the preview; the pipeline itself reads the file with pandas. */
function parse(text) {
  const rows = [[]]; let cell = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += c; } else if (c === '"') q = true;
    else if (c === ',') { rows.at(-1).push(cell); cell = ''; } else if (c === '\n') { rows.at(-1).push(cell.replace(/\r$/, '')); cell = ''; rows.push([]); } else cell += c;
  }
  if (cell || rows.at(-1).length) rows.at(-1).push(cell); else rows.pop();
  return rows;
}
let csv = '', report = '', busy = false, worker;
const state = (t, c = '') => { $('#state').textContent = t; $('#state').className = `status ${c}`; };

function setData(text, target, about) {
  csv = text.replace(/^\ufeff/, '');
  const rows = parse(csv), head = rows[0] || [];
  if (head.length < 2 || rows.length < 11) { state('That file needs a header row, at least two columns and ten rows.', 'wait'); return false; }
  $('#target').innerHTML = `<option value="">No target: find groups</option>${head.map((h) => `<option>${esc(h)}</option>`).join('')}`;
  $('#target').value = target ?? head.at(-1);
  $('#tablesub').textContent = `${about} ${rows.length - 1} rows, showing the first 40.`;
  $('#table').innerHTML = `<thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.slice(1, 41).map((r) => `<tr>${r.map((v) => `<td class="num">${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody>`;
  return true;
}
function show(o, when) {
  const ok = Object.entries(o.scores).filter(([, v]) => typeof v === 'number').sort((a, b) => b[1] - a[1]);
  const bad = Object.entries(o.scores).filter(([, v]) => typeof v !== 'number');
  const pct = o.metric === 'accuracy', f = (v) => (pct ? `${(v * 100).toFixed(1)}%` : v.toFixed(3));
  $('#boardtitle').textContent = `Leaderboard for ${o.name}`;
  $('#boardsub').textContent = `${METRIC[o.metric] || 'Score'}. ${when}`;
  const ties = ok.filter(([, v]) => v === ok[0]?.[1]).length;
  $('#best').textContent = ok.length ? (ties > 1 ? `${ties} models tie at ${f(ok[0][1])}` : `${nice(ok[0][0])}, ${f(ok[0][1])}`) : 'No model could be scored';
  bars($('#board'), [...ok.map(([k, v]) => ({ label: nice(k), value: Math.max(0, v), text: f(v), color: v === ok[0][1] ? 'var(--a)' : 'var(--b)' })), ...bad.map(([k, v]) => ({ label: nice(k), value: 0, text: 'no score', tip: v }))], { max: pct ? 1 : undefined });
  $('#facts').innerHTML = [['Task', o.problem], ['Rows', o.shape[0].toLocaleString('en')], ['Columns', o.shape[1]], ['Models', Object.keys(o.scores).length]].map(([a, b]) => `<div><dt>${a}</dt><dd>${esc(b)}</dd></div>`).join('');
  const seen = new Set(), pairs = Object.entries(o.corr).filter(([, v]) => !seen.has(v) && seen.add(v));
  bars($('#corr'), pairs.map(([k, v]) => ({ label: k.replace(/[()']/g, '').replace(/,\s*| & /g, ' and '), value: v, text: v.toFixed(2) })), { max: 1 });
  $('#plotpanel').hidden = !o.heatmap;
  if (o.heatmap) $('#plot').src = o.heatmap.startsWith('data:') ? o.heatmap : `data:image/png;base64,${o.heatmap}`;
  report = o.report || ''; $('#report').hidden = !report;
}
let name = 'Wine';
async function sample(n) {
  const s = SAMPLES[n]; name = n;
  $$('#samples .chip').forEach((c) => c.setAttribute('aria-pressed', String(c.textContent === n)));
  setData(await (await fetch(s.file)).text(), s.target, s.about);
}
$('#samples').innerHTML = Object.keys(SAMPLES).map((n) => `<button type="button" class="chip" aria-pressed="false">${n}</button>`).join('');
$('#samples').addEventListener('click', (e) => { if (SAMPLES[e.target.textContent] && !busy) sample(e.target.textContent); });
$('#file').addEventListener('change', async () => {
  const f = $('#file').files[0]; if (!f || busy) return;
  if (f.size > 8e6) return state('Please choose a CSV under 8 MB.', 'wait');
  if (setData(await f.text(), null, `${f.name}.`)) { name = f.name; $$('#samples .chip').forEach((c) => c.setAttribute('aria-pressed', 'false')); state('File ready. Choose the column to predict, then run.'); }
  $('#file').value = '';
});
$('#filelabel').addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('#file').click(); } });
$('#run').addEventListener('click', () => {
  if (busy || !csv) return;
  busy = true; $('#run').disabled = true; $('#run').textContent = 'Running';
  const free = () => { busy = false; $('#run').disabled = false; $('#run').textContent = 'Run the pipeline'; };
  worker ??= new Worker('worker.js');
  worker.onerror = () => { state('Python could not start here. Check your connection and try again.', 'wait'); worker = undefined; free(); };
  worker.onmessage = ({ data }) => {
    if (data.type === 'state') return state(data.text, 'wait');
    free();
    if (data.type === 'error') return state(`The run stopped: ${data.text}`, 'wait');
    show({ ...data.out, name }, 'Just now, in your browser.');
    state(`Done in ${data.seconds.toFixed(1)} seconds`, 'live');
    globalThis.lastRun = data.out;
  };
  state('Starting', 'wait');
  worker.postMessage({ csv, target: $('#target').value });
});
$('#report').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([report], { type: 'text/html' })); a.download = 'automl_pipeline_report.html'; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
});

/* ── hero: the wine table's rows leave their grid and settle into three groups ── */
await sample('Wine');
const rows = parse(csv).slice(1).map((r) => r.map(Number));
const span = (c) => { const v = rows.map((r) => r[c]); return [Math.min(...v), Math.max(...v)]; };
const sx = span(6), sy = span(12), COL = [T.accent, T.ink, T.b];
const dots = rows.map((r, i) => ({ u: (r[6] - sx[0]) / (sx[1] - sx[0]), v: 1 - (r[12] - sy[0]) / (sy[1] - sy[0]), c: COL[r[13]], i: (i * 67) % 178, x: 0, y: 0 }));
scene($('#scene'), (g, s) => {
  const wide = s.w > 800, bx = wide ? s.w * 0.56 : 20, by = wide ? s.h * 0.14 : 84, bw = wide ? s.w * 0.4 : s.w - 40, bh = wide ? s.h * 0.68 : s.h * 0.42;
  const cyc = (s.t % 12) / 12, auto = cyc < 0.12 ? 0 : cyc < 0.3 ? (cyc - 0.12) / 0.18 : cyc < 0.88 ? 1 : 1 - (cyc - 0.88) / 0.12;
  const goal = s.inside ? Math.min(1, Math.max(0, (s.px - bx) / (bw * 0.7))) : s.t < 0.02 ? 1 : auto, k = goal * goal * (3 - 2 * goal);
  const cols = 18, cw = bw / cols, ch = bh / 10;
  for (const d of dots) {
    const gx = bx + (d.i % cols + 0.5) * cw, gy = by + (Math.floor(d.i / cols) + 0.5) * ch, tx = bx + d.u * bw, ty = by + d.v * bh;
    const X = gx + (tx - gx) * k, Y = gy + (ty - gy) * k, r = wide ? 7 : 4.5;
    g.globalAlpha = 0.55 + 0.45 * k; g.fillStyle = k < 0.15 ? T.neutral : d.c;
    const w = r + (cw * 0.36 - r) * (1 - k), h = r + (ch * 0.16 - r) * (1 - k);
    g.beginPath(); g.roundRect(X - w, Y - h, w * 2, h * 2, Math.min(w, h)); g.fill();
  }
  g.globalAlpha = 1;
});
try { show({ ...(await load('result.json')), name: 'Wine' }, '36 of the 178 wines were held back. From a saved run.'); } catch { $('#boardsub').textContent = 'Press Run to train the models.'; }
