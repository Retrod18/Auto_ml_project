/* Runs the project's own Python files in the browser, off the main thread. */
const V = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
const FILES = ['data_ingestion', 'data_processing', 'eda', 'feature_engineering', 'model_selection', 'model_training_evaluation', 'pipeline'];
const say = (text) => postMessage({ type: 'state', text });
let booting;

async function boot() {
  say('Downloading Python');
  importScripts(`${V}pyodide.js`);
  const py = await loadPyodide({ indexURL: V });
  say('Loading pandas and scikit-learn');
  await py.loadPackage(['pandas', 'scikit-learn', 'matplotlib', 'micropip']);
  say('Loading XGBoost and charts');
  await py.loadPackage('xgboost');
  await py.runPythonAsync("import micropip\nawait micropip.install('seaborn', deps=False)");
  for (const f of FILES) {
    const r = await fetch(`py/${f}.py`);
    if (!r.ok) throw new Error(`Could not load ${f}.py`);
    py.FS.writeFile(`/home/pyodide/${f}.py`, await r.text());
  }
  await py.runPythonAsync(`
import warnings, json, math, os
warnings.filterwarnings('ignore')
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi': 60, 'savefig.dpi': 60})  # screen-sized charts keep the browser quick
from pipeline import run_pipeline, generate_html_report

def go(path, target):
    plt.close('all')
    r = run_pipeline(path, target or None)
    if 'error' in r:
        return json.dumps({'error': r['error']})
    scores, metric = {}, None
    te = r['training_evaluation']
    reports = next((v for v in te.values() if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values())), te)
    for name, rep in reports.items():
        key, val = next(iter(rep.items()))
        ok = isinstance(val, (int, float)) and math.isfinite(val)
        if ok: metric = key
        scores[name] = float(val) if ok else str(val)[:160]
    ins = r['eda']['insights']
    return json.dumps({
        'problem': r['problem_type'], 'metric': metric, 'scores': scores,
        'shape': list(r['processing']['cleaned_shape']),
        'corr': {str(k): float(v) for k, v in ins.get('strongest_correlations', {}).items()},
        'heatmap': r['eda']['plots'].get('correlation_heatmap'),
        'report': generate_html_report(r)}, default=str)
`);
  return py;
}

onmessage = async ({ data }) => {
  try {
    const py = await (booting ??= boot());
    say('Cleaning, exploring and training. This can take a minute');
    py.FS.writeFile('/home/pyodide/data.csv', data.csv);
    const go = py.globals.get('go');
    const t = performance.now(), out = JSON.parse(go('/home/pyodide/data.csv', data.target));
    go.destroy();
    if (out.error) throw new Error(out.error);
    postMessage({ type: 'done', out, seconds: (performance.now() - t) / 1000 });
  } catch (e) {
    if (!self.loadPyodide) booting = undefined;
    postMessage({ type: 'error', text: String(e.message || e).trim().split('\n').pop().slice(0, 260) });
  }
};
