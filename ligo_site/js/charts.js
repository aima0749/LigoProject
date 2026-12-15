/* Tiny dependency-free SVG chart helpers */
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  function el(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function tooltip(box) {
    let t = box.querySelector('.tip');
    if (!t) { t = document.createElement('div'); t.className = 'tip'; box.appendChild(t); }
    return {
      show(evt, html) {
        t.innerHTML = html; t.style.opacity = 1;
        const r = box.getBoundingClientRect();
        let x = evt.clientX - r.left + 14, y = evt.clientY - r.top - 12;
        if (x + t.offsetWidth > r.width) x = evt.clientX - r.left - t.offsetWidth - 14;
        t.style.left = Math.max(0, x) + 'px'; t.style.top = Math.max(0, y) + 'px';
      },
      hide() { t.style.opacity = 0; }
    };
  }

  function start(box, W, H) {
    box.querySelectorAll('svg').forEach(s => s.remove());
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' });
    box.insertBefore(svg, box.firstChild);
    return svg;
  }

  function niceTicks(min, max, n) {
    const step = (max - min) / n; const out = [];
    for (let i = 0; i <= n; i++) out.push(min + step * i);
    return out;
  }

  /* Horizontal grouped bars with CI whiskers.
     opts: groups [{label, bars:[{name,v,lo,hi,color,tip}]}], domain [a,b], fmt, ticks */
  function hbars(box, opts) {
    const g = opts.groups, per = g[0].bars.length;
    const rowH = 15, gap = 22, padL = opts.padL || 150, padR = opts.W ? 44 : 56, padT = 8, padB = 30;
    const W = opts.W || 760;
    const gh = per * rowH;
    const H = padT + g.length * (gh + gap) - gap + padB;
    const svg = start(box, W, H), tip = tooltip(box);
    const [a, b] = opts.domain, x = v => padL + (v - a) / (b - a) * (W - padL - padR);
    const grid = el('g', { class: 'grid' }, svg);
    niceTicks(a, b, opts.ticks || 5).forEach(t => {
      el('line', { x1: x(t), x2: x(t), y1: padT, y2: H - padB + 4 }, grid);
      el('text', { x: x(t), y: H - 8, 'text-anchor': 'middle' }, svg, opts.fmtAxis ? opts.fmtAxis(t) : t.toFixed(2));
    });
    g.forEach((grp, gi) => {
      const y0 = padT + gi * (gh + gap);
      el('text', { x: padL - 12, y: y0 + gh / 2 + 4, 'text-anchor': 'end', class: 'lbl' }, svg, grp.label);
      grp.bars.forEach((bar, bi) => {
        const y = y0 + bi * rowH;
        const r = el('rect', { x: padL, y: y + 1, height: rowH - 3, width: 0, rx: 4, fill: bar.color, opacity: .92 }, svg);
        requestAnimationFrame(() => { r.style.transition = 'width .7s cubic-bezier(.2,.8,.2,1)'; r.setAttribute('width', Math.max(1.5, x(bar.v) - padL)); });
        if (bar.lo != null && bar.hi != null) {
          const cy = y + rowH / 2;
          el('line', { x1: x(bar.lo), x2: x(bar.hi), y1: cy, y2: cy, stroke: cssv('--text'), 'stroke-width': 1.4, opacity: .8 }, svg);
          [bar.lo, bar.hi].forEach(e => el('line', { x1: x(e), x2: x(e), y1: cy - 3.5, y2: cy + 3.5, stroke: cssv('--text'), 'stroke-width': 1.4, opacity: .8 }, svg));
        }
        el('text', { x: x(bar.hi != null ? bar.hi : bar.v) + 8, y: y + rowH / 2 + 4, style: 'font-size:11px' }, svg, (opts.fmt || (v => v.toFixed(3)))(bar.v));
        const hit = el('rect', { x: padL, y, width: W - padL, height: rowH, fill: 'transparent' }, svg);
        hit.addEventListener('mousemove', e => tip.show(e, bar.tip || `<b>${grp.label}</b>${bar.name}: ${(opts.fmt || (v => v.toFixed(3)))(bar.v)}`));
        hit.addEventListener('mouseleave', tip.hide);
      });
    });
  }

  /* Vertical grouped bars: cats [{label, bars:[{v,lo,hi,color,tip}]}] */
  function vbars(box, opts) {
    const cats = opts.cats, W = 760, H = 340, padL = 52, padR = 10, padT = 14, padB = 40;
    const svg = start(box, W, H), tip = tooltip(box);
    const max = opts.max, y = v => H - padB - v / max * (H - padT - padB);
    const grid = el('g', { class: 'grid' }, svg);
    niceTicks(0, max, 4).forEach(t => {
      el('line', { x1: padL, x2: W - padR, y1: y(t), y2: y(t) }, grid);
      el('text', { x: padL - 8, y: y(t) + 4, 'text-anchor': 'end' }, svg, opts.fmtAxis(t));
    });
    const cw = (W - padL - padR) / cats.length;
    cats.forEach((c, ci) => {
      const n = c.bars.length, bw = Math.min(26, (cw - 24) / n), start0 = padL + ci * cw + (cw - n * bw) / 2;
      el('text', { x: padL + ci * cw + cw / 2, y: H - 14, 'text-anchor': 'middle', class: 'lbl' }, svg, c.label);
      c.bars.forEach((b, bi) => {
        const bx = start0 + bi * bw, top = y(b.v);
        const r = el('rect', { x: bx + 1, y: H - padB, width: bw - 2, height: 0, rx: 3, fill: b.color, opacity: .92 }, svg);
        requestAnimationFrame(() => { r.style.transition = 'all .7s cubic-bezier(.2,.8,.2,1)'; r.setAttribute('y', top); r.setAttribute('height', Math.max(1.5, H - padB - top)); });
        if (b.lo != null) {
          const cx = bx + bw / 2;
          el('line', { x1: cx, x2: cx, y1: y(b.lo), y2: y(b.hi), stroke: cssv('--text'), 'stroke-width': 1.3, opacity: .75 }, svg);
          [b.lo, b.hi].forEach(e => el('line', { x1: cx - 3, x2: cx + 3, y1: y(e), y2: y(e), stroke: cssv('--text'), 'stroke-width': 1.3, opacity: .75 }, svg));
        }
        const hit = el('rect', { x: bx, y: padT, width: bw, height: H - padT - padB, fill: 'transparent' }, svg);
        hit.addEventListener('mousemove', e => tip.show(e, b.tip));
        hit.addEventListener('mouseleave', tip.hide);
      });
    });
  }

  /* Line chart: xs [0,20,30], series [{name,color,ys}] */
  function lines(box, opts) {
    const W = 760, H = 340, padL = 52, padR = 24, padT = 14, padB = 44;
    const svg = start(box, W, H), tip = tooltip(box);
    const [xa, xb] = opts.xdom, x = v => padL + (v - xa) / (xb - xa) * (W - padL - padR), y = v => H - padB - v * (H - padT - padB);
    const grid = el('g', { class: 'grid' }, svg);
    [0, .25, .5, .75, 1].forEach(t => {
      el('line', { x1: padL, x2: W - padR, y1: y(t), y2: y(t) }, grid);
      el('text', { x: padL - 8, y: y(t) + 4, 'text-anchor': 'end' }, svg, Math.round(t * 100) + '%');
    });
    opts.xs.forEach(v => {
      el('text', { x: x(v), y: H - 22, 'text-anchor': 'middle' }, svg, v === 0 ? '0 (no signal)' : v);
    });
    el('text', { x: (padL + W - padR) / 2, y: H - 4, 'text-anchor': 'middle' }, svg, 'Proxy SNR');
    opts.series.forEach(s => {
      const d = s.ys.map((v, i) => `${i ? 'L' : 'M'}${x(opts.xs[i])},${y(v)}`).join(' ');
      const p = el('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2.6, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
      const len = p.getTotalLength ? p.getTotalLength() : 600;
      p.style.strokeDasharray = len; p.style.strokeDashoffset = len;
      requestAnimationFrame(() => { p.style.transition = 'stroke-dashoffset .9s ease'; p.style.strokeDashoffset = 0; });
      s.ys.forEach((v, i) => {
        const c = el('circle', { cx: x(opts.xs[i]), cy: y(v), r: 5, fill: s.color, stroke: cssv('--card'), 'stroke-width': 2 }, svg);
        c.addEventListener('mousemove', e => tip.show(e, `<b>${s.name}</b>SNR ${opts.xs[i]}: ${(v * 100).toFixed(1)}% flagged`));
        c.addEventListener('mouseleave', tip.hide);
      });
    });
  }

  window.Charts = { hbars, vbars, lines };
})();
