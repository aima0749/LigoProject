/* Illustrative toy "autoencoder" used by the hero console and the playground.
   Not output from the trained models. */
(function () {
  const N = 512, SEG = 32;
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const gauss = () => { let u = 0, v = 0; while (!u) u = Math.random(); v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };

  function quiet(n) {            // coloured (AR(1)) noise, roughly unit variance
    const phi = .9, s = Math.sqrt(1 - phi * phi), x = new Float32Array(n); let p = gauss();
    for (let i = 0; i < n; i++) { p = phi * p + s * gauss(); x[i] = p; }
    return x;
  }
  function recon(x, w = 9) {     // the toy "autoencoder": keeps only smooth, quiet-like structure
    const n = x.length, y = new Float32Array(n), h = w >> 1;
    for (let i = 0; i < n; i++) { let a = 0, c = 0; for (let k = -h; k <= h; k++) { const j = Math.min(n - 1, Math.max(0, i + k)); a += x[j]; c++; } y[i] = a / c; }
    return y;
  }
  function score(x, y) {         // "max" aggregation of segment-wise reconstruction error
    let best = 0, at = 0;
    for (let s = 0; s + SEG <= x.length; s += SEG / 2) {
      let e = 0; for (let i = s; i < s + SEG; i++) { const d = x[i] - y[i]; e += d * d; }
      e /= SEG; if (e > best) { best = e; at = s; }
    }
    return { v: best, at };
  }
  function inject(x, kind, amp, pos) {
    const n = x.length;
    if (kind === 'blip') {
      const c = pos, w = 9, f = .16;
      for (let i = 0; i < n; i++) { const t = i - c; x[i] += amp * .9 * Math.exp(-t * t / (2 * w * w)) * Math.sin(2 * Math.PI * f * t); }
    } else if (kind === 'chirp') {
      const end = Math.min(n - 20, pos + 90), L = 150, st = end - L;
      for (let i = Math.max(0, st); i < end; i++) { const u = (i - st) / L, ph = 2 * Math.PI * (.05 * (i - st) + .5 * .0016 * (i - st) * (i - st) / 1); x[i] += amp * .55 * (.25 + u * u * 1.4) * Math.sin(ph); }
    } else if (kind === 'scatter') {
      for (let i = 0; i < n; i++) { const t = (i - pos) / 110; x[i] += amp * .8 * Math.exp(-t * t) * Math.sin(2 * Math.PI * i / 70); }
    }
    return x;
  }
  // calibrate the alarm level: 99th percentile of quiet scores
  const cal = []; for (let i = 0; i < 300; i++) { const q = quiet(N); cal.push(score(q, recon(q)).v); }
  cal.sort((a, b) => a - b); const THR0 = cal[Math.floor(cal.length * .99)];

  function setupCanvas(c) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), r = c.getBoundingClientRect();
    c.width = Math.max(1, r.width * dpr); c.height = Math.max(1, r.height * dpr);
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); return { g, w: r.width, h: r.height };
  }
  function path(g, arr, x0, w, y0, sc, from = 0, to = arr.length) {
    g.beginPath();
    for (let i = from; i < to; i++) { const x = x0 + (i / (arr.length - 1)) * w, y = y0 - arr[i] * sc; i === from ? g.moveTo(x, y) : g.lineTo(x, y); }
  }

  /* ---------------- Playground ---------------- */
  const pc = document.getElementById('pg-canvas');
  if (pc) {
    let kind = 'none', amp = 3, thrMul = 1, base = quiet(N), pos = 260, x, y, sc;
    const el = id => document.getElementById(id);
    const HINT = {
      none: '', blip: 'A short, sharp burst: the smooth reconstruction cannot follow it.',
      chirp: 'Rising frequency and amplitude, like a compact-binary merger proxy.',
      scatter: 'Slow structure is rebuilt almost perfectly, so it is easy to miss. Real low-frequency glitches behave the same way.'
    };
    function compute() {
      x = Float32Array.from(base);
      if (kind !== 'none') inject(x, kind, amp, pos);
      y = recon(x); sc = score(x, y);
    }
    function draw() {
      const { g, w, h } = setupCanvas(pc);
      const cText = css('--muted'), cLine = css('--line2'), c1 = css('--a2'), c2 = css('--a4'), cb = css('--bad');
      g.clearRect(0, 0, w, h);
      const padL = 14, W = w - padL * 2, top = h * .34, resY = h * .86;
      g.strokeStyle = cLine; g.lineWidth = 1; g.globalAlpha = .5;
      [top, resY].forEach(yy => { g.beginPath(); g.moveTo(padL, yy); g.lineTo(padL + W, yy); g.stroke(); }); g.globalAlpha = 1;
      const m = Math.max(4, ...x.map(Math.abs)), s1 = (h * .30) / m;
      // flagged segment shading
      const segX = padL + sc.at / (N - 1) * W, segW = SEG / (N - 1) * W, flagged = sc.v / THR0 > thrMul && kind !== 'none' || sc.v / THR0 > thrMul;
      if (flagged) { g.fillStyle = cb; g.globalAlpha = .12; g.fillRect(segX, 8, segW, h - 16); g.globalAlpha = 1; }
      path(g, x, padL, W, top, s1); g.strokeStyle = c1; g.lineWidth = 1.6; g.stroke();
      path(g, y, padL, W, top, s1); g.strokeStyle = c2; g.lineWidth = 2.2; g.setLineDash([5, 4]); g.stroke(); g.setLineDash([]);
      const res = x.map((v, i) => Math.abs(v - y[i]));
      g.beginPath(); g.moveTo(padL, resY);
      for (let i = 0; i < N; i++) g.lineTo(padL + i / (N - 1) * W, resY - Math.min(res[i] * (h * .1), h * .16));
      g.lineTo(padL + W, resY); g.closePath(); g.fillStyle = cb; g.globalAlpha = .35; g.fill(); g.globalAlpha = 1;
      g.fillStyle = cText; g.font = '11px ui-monospace,monospace'; g.fillText('strain', padL, 16); g.fillText('residual', padL, resY - 52);
      // UI
      const v = sc.v / THR0, vmax = 2.5;
      el('pg-score-v').textContent = v.toFixed(2);
      el('pg-bar').style.width = Math.min(100, v / vmax * 100) + '%';
      el('pg-mark').style.left = (Math.min(vmax, thrMul) / vmax * 100) + '%';
      const vd = el('pg-verdict'), hit = v > thrMul;
      vd.textContent = hit ? 'ALARM · flagged' : 'Below alarm level'; vd.className = 'verdict ' + (hit ? 'hit' : 'ok');
      let hint = el('pg-hint'); if (!hint) { hint = document.createElement('p'); hint.id = 'pg-hint'; hint.style.cssText = 'font-size:12.5px;color:var(--dim);margin:10px 0 0'; vd.after(hint); }
      hint.textContent = HINT[kind];
    }
    const refresh = () => { compute(); draw(); };
    el('pg-kind').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; document.querySelectorAll('#pg-kind .opt').forEach(o => o.classList.remove('on')); b.classList.add('on'); kind = b.dataset.k; refresh(); });
    el('pg-amp').addEventListener('input', e => { amp = +e.target.value; el('pg-amp-v').textContent = amp.toFixed(1); refresh(); });
    el('pg-thr').addEventListener('input', e => { thrMul = +e.target.value; el('pg-thr-v').textContent = thrMul.toFixed(2) + '×'; draw(); });
    el('pg-new').addEventListener('click', () => { base = quiet(N); pos = 120 + Math.floor(Math.random() * 280); refresh(); });
    addEventListener('resize', draw);
    window.addEventListener('themechange', draw);
    refresh();
  }

  /* ---------------- Hero console ---------------- */
  const hc = document.getElementById('hero-canvas');
  if (hc) {
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let buf = Array.from(quiet(N)), t = 0, nextGlitch = 120, pending = null, state = { v: .3, alarm: false };
    const sEl = document.getElementById('c-score'), tEl = document.getElementById('c-thr'), stEl = document.getElementById('c-state');
    tEl.textContent = '1.00';
    function step() {
      // push one new sample (continue the AR process)
      const last = buf[buf.length - 1], phi = .9, s = Math.sqrt(1 - phi * phi);
      let nx = phi * last + s * gauss();
      if (pending && pending.i < pending.len) { nx += pending.f(pending.i++); } else pending = null;
      buf.push(nx); buf.shift(); t++;
      if (t >= nextGlitch) {
        const kinds = [() => { const a = 3 + Math.random() * 3; return { len: 30, i: 0, f: i => a * .9 * Math.exp(-((i - 15) ** 2) / 70) * Math.sin(2 * Math.PI * .16 * (i - 15)) }; },
          () => { const a = 3 + Math.random() * 2; return { len: 70, i: 0, f: i => { const u = i / 70; return a * .5 * (.25 + u * u * 1.4) * Math.sin(2 * Math.PI * (.05 * i + .5 * .0016 * i * i * 2)); } }; }];
        pending = kinds[Math.random() < .6 ? 0 : 1](); t = 0; nextGlitch = 260 + Math.floor(Math.random() * 200);
      }
    }
    function draw() {
      const { g, w, h } = setupCanvas(hc);
      const x = Float32Array.from(buf), y = recon(x), sc = score(x, y), v = sc.v / THR0;
      g.clearRect(0, 0, w, h);
      const mid = h * .5, m = Math.max(4, ...x.map(Math.abs)), s1 = (h * .38) / m;
      g.strokeStyle = css('--line2'); g.globalAlpha = .4; g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke(); g.globalAlpha = 1;
      const alarm = v > 1;
      if (alarm) { const sx = sc.at / (N - 1) * w, sw = SEG / (N - 1) * w; g.fillStyle = css('--bad'); g.globalAlpha = .14; g.fillRect(sx, 0, sw, h); g.globalAlpha = 1; }
      path(g, x, 0, w, mid, s1); g.strokeStyle = css('--a2'); g.lineWidth = 1.6; g.stroke();
      path(g, y, 0, w, mid, s1); g.strokeStyle = css('--a4'); g.lineWidth = 1.6; g.setLineDash([4, 4]); g.stroke(); g.setLineDash([]);
      state.v = v; state.alarm = alarm;
      sEl.textContent = v.toFixed(2); stEl.textContent = alarm ? 'ALARM' : 'QUIET'; stEl.className = alarm ? 'alarm' : 'okc';
    }
    let raf, tick = 0;
    function loop() { if (!document.hidden) { for (let k = 0; k < 2; k++) step(); if (++tick % 2 === 0) draw(); } raf = requestAnimationFrame(loop); }
    draw();
    if (!reduce) loop();
    addEventListener('resize', draw);
    window.addEventListener('themechange', draw);
  }
})();
