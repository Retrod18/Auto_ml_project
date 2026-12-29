/* Small helpers: DOM, hero canvas, tooltips, bars and sliders. No dependencies. */
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const T = Object.fromEntries(['bg', 'panel', 'raise', 'ink', 'muted', 'accent', 'accent-ink', 'a', 'b', 'neutral', 'font'].map((k) => [k.replace('-i', 'I'), cssVar(`--${k}`)]));
export const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
export const load = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
};

/* A hero canvas. draw(ctx, state) runs only while the hero is on screen; with reduced motion
   it runs only in answer to the pointer, never on its own. */
export function scene(canvas, draw) {
  const ctx = canvas.getContext('2d');
  const st = { w: 0, h: 0, t: 0, px: -1e4, py: -1e4, inside: false };
  let seen = true, raf = 0, last = 0;
  const paint = () => { ctx.clearRect(0, 0, st.w, st.h); draw(ctx, st); };
  const size = () => {
    const d = Math.min(devicePixelRatio || 1, 2), r = canvas.getBoundingClientRect();
    st.w = r.width; st.h = r.height;
    canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d);
    ctx.setTransform(d, 0, 0, d, 0, 0);
    paint();
  };
  const tick = (now) => {
    raf = 0;
    st.t += Math.min(0.05, (now - last) / 1000 || 0); last = now;
    paint();
    if (seen && !calm && !document.hidden) raf = requestAnimationFrame(tick);
  };
  const wake = () => { if (!raf && seen) { last = performance.now(); raf = requestAnimationFrame(tick); } };
  const hero = canvas.parentElement;
  hero.addEventListener('pointermove', (e) => {
    const r = canvas.getBoundingClientRect();
    st.px = e.clientX - r.left; st.py = e.clientY - r.top; st.inside = true;
    wake();
  });
  hero.addEventListener('pointerleave', () => { st.inside = false; st.px = st.py = -1e4; wake(); });
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; wake(); }).observe(canvas);
  document.addEventListener('visibilitychange', wake);
  addEventListener('resize', size);
  size(); wake();
  return { redraw: wake, state: st };
}

const tipEl = document.createElement('div');
tipEl.className = 'tip';
tipEl.setAttribute('aria-hidden', 'true');
document.body.append(tipEl);
export const tip = {
  show(html, x, y) {
    tipEl.innerHTML = html;
    tipEl.classList.add('on');
    const r = tipEl.getBoundingClientRect();
    tipEl.style.left = `${clamp(x + 14, 8, innerWidth - r.width - 8)}px`;
    tipEl.style.top = `${y - r.height - 12 < 8 ? y + 18 : y - r.height - 12}px`;
  },
  hide() { tipEl.classList.remove('on'); },
};
document.addEventListener('pointermove', (e) => {
  const el = e.target.closest?.('[data-tip]');
  if (el) tip.show(esc(el.dataset.tip), e.clientX, e.clientY);
  else if (!e.target.closest?.('canvas')) tip.hide();
});

/* rows: {label, value, text, color, tip}. Values share one scale; `diverge` puts zero in the middle. */
export function bars(el, rows, { max, diverge = false } = {}) {
  const m = max ?? Math.max(1e-9, ...rows.map((r) => Math.abs(r.value)));
  el.classList.add('bars');
  el.classList.toggle('div', diverge);
  el.innerHTML = rows.map((r) => {
    const k = clamp(Math.abs(r.value) / m, 0, 1) * (diverge ? 50 : 100);
    const pos = diverge ? `left:${r.value < 0 ? 50 - k : 50}%;border-radius:${r.value < 0 ? '4px 0 0 4px' : '0 4px 4px 0'};` : '';
    const col = r.color ?? (diverge && r.value < 0 ? 'var(--b)' : 'var(--a)');
    return `<li${r.tip ? ` data-tip="${esc(r.tip)}"` : ''}><span>${esc(r.label)}</span><span class="track"><i style="${pos}width:${k}%;background:${col}"></i></span><span class="val">${esc(r.text ?? r.value)}</span></li>`;
  }).join('');
}

/* Keep each range input's <output> in step with its value. */
export const slider = (id, label, min, max, step, value, unit = '') =>
  `<div class="field"><label for="${id}">${esc(label)}<output for="${id}" data-unit="${esc(unit)}">${value}${esc(unit)}</output></label><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"></div>`;
export const syncOut = (input) => {
  const o = $(`output[for="${input.id}"]`);
  if (o) o.textContent = (input.dataset.pre || '') + (Number(input.value) * (input.dataset.times || 1)).toLocaleString('en') + (o.dataset.unit || '');
};
document.addEventListener('input', (e) => { if (e.target.type === 'range') syncOut(e.target); });
