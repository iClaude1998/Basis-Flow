// Interactive figure: the teacher trajectory and its global temporal representation.
// Data: traj.js (window.BF_TRAJ), written by tools/dump_teacher_trajectory.py.
(function () {
  'use strict';
  const D = window.BF_TRAJ;
  const root = document.getElementById('traj');
  if (!D || !root) return;

  const n = D.times.length;                       // states: steps + 1
  const TICKS = [0, 10, 25, 40, D.steps];         // the steps shown in the paper's overview figure
  const $ = id => document.getElementById(id);
  const canvas = $('trajCanvas'), tLabel = $('trajT'), svg = $('trajSvg'), range = $('trajRange');
  const fieldsRow = $('trajFields'), playBtn = $('trajPlay');
  const tex = (el, src, display) => {                // KaTeX, with a plain-text fallback
    if (window.katex) katex.render(src, el, { displayMode: !!display, throwOnError: false });
    else el.textContent = src;
  };
  root.querySelectorAll('[data-tex]').forEach(el => tex(el, el.dataset.tex, el.hasAttribute('data-display')));
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  };

  // All frames come in two sprite sheets, fetched when the figure nears the viewport: a small one
  // (128 px frames) that arrives first, so the picture follows the slider at once, and a sharp one
  // (512 px) that replaces it.  Painting is a crop of an already decoded sheet: never a network wait.
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  const SP = D.sprite;
  const sheets = { lo: null, hi: null };           // decoded Image per quality, null until ready
  let want = 0, started = false;
  function fetchSheet(q, then) {
    const im = new Image();
    im.src = `img/traj/${D.uid}/${SP[q].file}`;
    im.decode().then(() => { sheets[q] = im; paint(want); if (then) then(); }, () => { if (then) then(); });
  }
  function load() {                                // the small sheet first, then the sharp one, so they
    if (started) return;                           // do not share the bandwidth
    started = true;
    fetchSheet('lo', () => fetchSheet('hi'));
  }
  const ready = () => !!(sheets.hi || sheets.lo);
  function paint(i) {
    want = i;
    const q = sheets.hi ? 'hi' : sheets.lo ? 'lo' : null;
    if (!q) return;
    const s = SP[q].size;
    ctx.drawImage(sheets[q], (i % SP.cols) * s, Math.floor(i / SP.cols) * s, s, s, 0, 0, canvas.width, canvas.height);
    canvas.dataset.frame = String(i);
    canvas.dataset.quality = q;
  }
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); load(); } },
                                        { rootMargin: '1500px 0px' });
    io.observe(root);
  } else {
    load();
  }

  // ── trajectory plot: 2-D PCA of the teacher states; the reconstruction on the same axes
  const W = 460, H = 440, PAD = 46;
  const all = D.xy.concat(D.xy_rec);
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const map = ([u, v]) => [PAD + (u - x0) / (x1 - x0 || 1) * (W - 2 * PAD), H - PAD - (v - y0) / (y1 - y0 || 1) * (H - 2 * PAD)];
  const pT = D.xy.map(map), pR = D.xy_rec.map(map);
  svg.append(el('text', { x: W - 10, y: H - 10, 'text-anchor': 'end', class: 'axis' }, 'PC 1'),
             el('text', { x: 10, y: 18, class: 'axis' }, 'PC 2'));
  const pathT = el('polyline', { class: 'path', points: '' });
  const pathR = el('polyline', { class: 'rec', points: '' });
  svg.append(pathT, pathR);
  const marks = TICKS.map((s, m) => {
    const [cx, cy] = pT[s];
    const last = m === TICKS.length - 1;
    const g = el('g', { opacity: 0 });
    g.append(el('circle', { cx, cy, r: last ? 6.5 : 5, class: last ? 'end' : 'anchor' }));
    const below = cy < H / 2;
    g.append(el('text', { x: cx, y: below ? cy + 21 : cy - 12, 'text-anchor': 'middle', class: 'anchor-label' },
      last ? 'image' : `step ${s}`));
    svg.append(g);
    return g;
  });
  const headDot = el('circle', { r: 6, class: 'head' });
  svg.append(headDot);

  // ── the global representation: one v0 and a1..a4 for the whole trajectory
  const fields = [];
  for (let k = 0; k < 5; k++) {
    const f = document.createElement('figure');
    f.className = 'traj-field';
    const im = document.createElement('img');
    im.src = `img/traj/${D.uid}/field_${k}.webp`;
    im.alt = k ? `coefficient field a${k}` : 'initial velocity v0';
    const cap = document.createElement('figcaption');
    tex(cap, k ? `\\mathbf{a}_${k}` : '\\mathbf{v}_0');
    const bar = document.createElement('div');
    bar.className = 'traj-bar';
    const fill = document.createElement('span');
    bar.append(fill);
    const val = document.createElement('span');
    val.className = 'traj-val';
    const lab = document.createElement('span');
    tex(lab, k ? `\\phi_${k}(t) =` : '\\times\\, 1');
    const num = document.createElement('span');
    num.className = 'num';
    val.append(lab, ' ', num);
    f.append(im, cap, bar, val);
    fieldsRow.append(f);
    fields.push({ fill, num });
  }

  // ── slider ticks
  range.max = String(n - 1);
  const ticks = $('trajTicks');
  TICKS.forEach((s, m) => {
    const d = document.createElement('div');
    d.className = 'traj-tick' + (m === 0 ? ' first' : m === TICKS.length - 1 ? ' last' : '');
    d.style.left = (s / (n - 1) * 100) + '%';
    d.innerHTML = m === TICKS.length - 1 ? `<b>image</b><span class="tt"><br><i>t</i> = 0</span>`
                                         : `<b><span class="tw">step </span>${s}</b><span class="tt"><br><i>t</i> = ${D.times[s].toFixed(2)}</span>`;
    ticks.append(d);
  });
  $('trajCaption').textContent = `“${D.prompt}”`;

  function render(i) {
    paint(i);
    canvas.setAttribute('aria-label', `Teacher state at step ${i} of ${D.steps}, decoded`);
    tLabel.textContent = `step ${i} · t = ${D.times[i].toFixed(2)}`;
    pathT.setAttribute('points', i ? pT.slice(0, i + 1).map(p => p.join(',')).join(' ') : '');
    pathR.setAttribute('points', i ? pR.slice(0, i + 1).map(p => p.join(',')).join(' ') : '');
    marks.forEach((g, m) => g.setAttribute('opacity', i >= TICKS[m] ? 1 : 0));
    headDot.setAttribute('cx', pT[i][0]);
    headDot.setAttribute('cy', pT[i][1]);
    const w = [1, ...D.phi[i]];
    fields.forEach((f, k) => {
      f.fill.className = w[k] >= 0 ? 'pos' : 'neg';
      f.fill.style.height = Math.min(Math.abs(w[k]) / 2, 1) * 50 + '%';       // full half-height at |weight| >= 2
      if (k) f.num.textContent = (w[k] < 0 ? '−' : '') + Math.abs(w[k]).toFixed(2);
    });
  }

  let timer = null;
  function stop() { clearInterval(timer); timer = null; playBtn.innerHTML = '&#9654;'; playBtn.setAttribute('aria-label', 'Play'); }
  playBtn.addEventListener('click', () => {
    load();
    if (timer) return stop();
    if (Number(range.value) >= n - 1) range.value = '0';
    playBtn.innerHTML = '&#10073;&#10073;';
    playBtn.setAttribute('aria-label', 'Pause');
    timer = setInterval(() => {
      if (!ready()) return;                        // the slider never runs ahead of the picture
      const i = Number(range.value) + 1;
      if (i > n - 1) return stop();
      range.value = String(i);
      render(i);
    }, 110);
  });
  let queued = false;                              // one render per animation frame while dragging
  range.addEventListener('input', () => {
    load();
    if (timer) stop();
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; render(Number(range.value)); });
  });
  render(0);
})();
