// Carousels: arrows page through the slides (wrapping around), dots show and pick the page.
// Without this script the track still scrolls sideways (swipe / shift + wheel).
document.querySelectorAll('[data-carousel]').forEach(function (box) {
  var track = box.querySelector('.track');
  var slides = track.children;
  var dots = box.querySelector('.dots');
  var prev = box.querySelector('.prev');
  var next = box.querySelector('.next');
  var target = 0;        // page the carousel is at or moving to
  var moving = false;    // true while a scroll we started is still running
  var settle;

  function slideStep() { return slides.length > 1 ? slides[1].offsetLeft - slides[0].offsetLeft : track.clientWidth; }
  function perPage() { return Math.max(1, Math.round((track.clientWidth + 10) / slideStep())); }
  function pageCount() { return Math.ceil(slides.length / perPage()); }
  function pageAtScroll() {
    if (track.scrollLeft >= track.scrollWidth - track.clientWidth - 2) return pageCount() - 1;
    return Math.round(track.scrollLeft / (perPage() * slideStep()));
  }
  function mark() {
    Array.prototype.forEach.call(dots.children, function (d, j) { d.setAttribute('aria-current', String(j === target)); });
  }
  function go(i) {
    var n = pageCount();
    target = ((i % n) + n) % n;
    moving = true;
    track.scrollTo({ left: target * perPage() * slideStep() });
    mark();
  }
  function drawDots() {
    dots.replaceChildren();
    for (var i = 0; i < pageCount(); i++) {
      var d = document.createElement('button');
      d.type = 'button';
      d.setAttribute('aria-label', 'Go to page ' + (i + 1) + ' of ' + pageCount());
      d.addEventListener('click', go.bind(null, i));
      dots.appendChild(d);
    }
    mark();
  }

  prev.hidden = next.hidden = false;
  prev.addEventListener('click', function () { go(target - 1); });
  next.addEventListener('click', function () { go(target + 1); });
  // once scrolling has stopped (ours or the user's swipe), take the page from the position
  track.addEventListener('scroll', function () {
    clearTimeout(settle);
    settle = setTimeout(function () { moving = false; target = pageAtScroll(); mark(); }, 150);
    if (!moving) { target = pageAtScroll(); mark(); }
  });
  var lastPages = pageCount();
  window.addEventListener('resize', function () {
    if (pageCount() !== lastPages) { lastPages = pageCount(); target = Math.min(target, lastPages - 1); drawDots(); }
  });
  drawDots();
});

// Comparison viewer (from the first version of the page): prompt sets as tabs, prompts as a
// thumbnail rail, the teacher and one student under a draggable divider. Data: data.js (window.BF).
(function () {
  'use strict';
  const BF = window.BF;
  const $ = (sel) => document.querySelector(sel);
  if (!BF || !$('#viewer')) return;

  /** HTML element with attributes and children (strings become text nodes). */
  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === 'class') e.className = attrs[k];
      else if (k === 'text') e.textContent = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    e.append(...kids);
    return e;
  }

  const sets = BF.sets;
  const state = { set: 0, row: 0, method: 'basisflow' };
  const tabs = $('#setTabs'), rail = $('#rail'), tiles = $('#tiles');
  const cmp = $('#cmp'), imgA = $('#cmpA'), imgB = $('#cmpB'), range = $('#cmpRange');
  const src = (kind, set, uid, method) => `img/${kind}/${set.id}/${uid}/${method}.webp`;
  const cur = () => ({ set: sets[state.set], row: sets[state.set].rows[state.row] });

  function updateCompare() {
    const { set, row } = cur();
    const meta = set.methods.find(x => x.key === state.method);
    $('#cmpTagB').textContent = `${meta.label} · ${meta.steps}`;
    let pending = 0;
    const done = () => { if (--pending <= 0) cmp.classList.remove('loading'); };
    for (const [img, key, label] of [[imgA, 'teacher', 'Teacher, 50 steps'], [imgB, state.method, `${meta.label}, ${meta.steps}`]]) {
      const url = src('full', set, row.uid, key);
      img.alt = `${label}: ${row.prompt}`;
      if (img.getAttribute('src') === url) continue;
      pending++;
      img.onload = img.onerror = done;
      img.src = url;
    }
    if (pending) cmp.classList.add('loading');
    for (const t of tiles.children) t.setAttribute('aria-pressed', String(t.dataset.key === state.method));
  }

  function renderRow() {
    const { set, row } = cur();
    $('#rowCat').textContent = `${set.label} · ${row.category}`;
    $('#rowPrompt').textContent = row.prompt;
    tiles.replaceChildren(...set.methods.filter(x => x.key !== 'teacher').map(x => {
      const b = h('button', { type: 'button', class: 'tile' + (x.key === 'basisflow' ? ' ours' : ''), 'data-key': x.key, 'aria-pressed': 'false' },
        h('img', { src: src('thumb', set, row.uid, x.key), width: 384, height: 384, loading: 'lazy', decoding: 'async', alt: '' }),
        h('span', { class: 'tile-b' },
          h('span', { class: 'tile-n', text: x.label }),
          h('span', { class: 'tile-v', text: 'LPIPS-T ' + row.lpips[x.key].toFixed(3) })));
      b.addEventListener('click', () => { state.method = x.key; updateCompare(); });
      return b;
    }));
    [...rail.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === state.row)));
    updateCompare();
  }

  function renderSet() {
    const set = sets[state.set];
    if (!set.methods.some(x => x.key === state.method)) state.method = 'basisflow';
    [...tabs.children].forEach((b, i) => b.setAttribute('aria-selected', String(i === state.set)));
    rail.replaceChildren(...set.rows.map((row, i) => {
      const b = h('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': row.prompt, title: row.prompt },
        h('img', { src: src('thumb', set, row.uid, 'basisflow'), width: 384, height: 384, loading: 'lazy', decoding: 'async', alt: '' }));
      b.addEventListener('click', () => { state.row = i; renderRow(); });
      return b;
    }));
    renderRow();
  }

  tabs.append(...sets.map((set, i) => {
    const b = h('button', { type: 'button', role: 'tab', 'aria-selected': 'false', text: set.label });
    b.addEventListener('click', () => { state.set = i; state.row = 0; renderSet(); });
    return b;
  }));

  // divider: pointer drag on the image, arrow keys through the hidden range input
  const setPos = p => {
    p = Math.max(0, Math.min(100, p));
    cmp.style.setProperty('--pos', p + '%');
    range.value = String(Math.round(p));
  };
  const fromPointer = e => { const r = cmp.getBoundingClientRect(); setPos((e.clientX - r.left) / r.width * 100); };
  let dragging = false;
  cmp.addEventListener('pointerdown', e => {
    if (e.button) return;
    dragging = true;
    try { cmp.setPointerCapture(e.pointerId); } catch (err) { /* synthetic pointer */ }
    fromPointer(e);
  });
  cmp.addEventListener('pointermove', e => { if (dragging) fromPointer(e); });
  for (const type of ['pointerup', 'pointercancel']) cmp.addEventListener(type, () => { dragging = false; });
  range.addEventListener('input', () => setPos(Number(range.value)));

  renderSet();
})();
