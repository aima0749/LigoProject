(function () {
  const D = window.LIGO_DATA;
  const $ = s => document.querySelector(s);
  const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';

  const M = {
    'dense-max':   { name: 'Dense AE (max)',        color: '#14b8a6' },
    'conv-max':    { name: 'Conv1D AE (max)',       color: '#3b82f6' },
    'cnn':         { name: 'Picture CNN',           color: '#8b5cf6' },
    'simple':      { name: 'Simple picture',        color: '#f59e0b' },
    'energy-max':  { name: 'Strain energy (max)',   color: '#f43f5e' },
    'dense-top5':  { name: 'Dense AE (top-5)',      color: '#84cc16' },
    'conv-top5':   { name: 'Conv1D AE (top-5)',     color: '#06b6d4' },
    'energy-top5': { name: 'Strain energy (top-5)', color: '#ec4899' }
  };
  const MAIN = ['dense-max', 'conv-max', 'cnn', 'simple', 'energy-max'];
  const ALL8 = ['dense-max', 'conv-max', 'dense-top5', 'conv-top5', 'energy-max', 'energy-top5', 'simple', 'cnn'];
  const get = (arr, f) => arr.find(f);

  function legend(id, keys, hidden, onToggle) {
    const box = $(id); box.innerHTML = '';
    keys.forEach(k => {
      const b = document.createElement('button');
      b.className = hidden.has(k) ? 'off' : '';
      b.innerHTML = `<i style="background:${M[k].color}"></i>${M[k].name}`;
      b.onclick = () => { hidden.has(k) ? hidden.delete(k) : hidden.add(k); onToggle(); };
      box.appendChild(b);
    });
  }
  function seg(id, cb) {
    const box = $(id);
    box.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      box.querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on');
      cb(b.dataset.v || b.dataset.m);
    });
  }

  /* ---------- Splits ---------- */
  function drawSplits() {
    const cols = ['#14b8a6', '#3b82f6', '#8b5cf6', '#f59e0b', '#f43f5e', '#84cc16', '#ec4899'];
    Charts.hbars($('#chart-splits'), {
      groups: D.splits.map((s, i) => ({ label: s[0], bars: [{ name: 'rows', v: s[1], color: cols[i], tip: `<b>${s[0]}</b>${s[1].toLocaleString()} rows` }] })),
      domain: [0, 8000], padL: 140, ticks: 4, fmt: v => v.toLocaleString(), fmtAxis: v => (v / 1000) + 'k'
    });
  }

  /* ---------- Main AUROC ---------- */
  let resMode = 'auroc';
  const resHidden = new Set();
  function drawRes() {
    const keys = MAIN.filter(k => !resHidden.has(k)), periods = ['O3a', 'O3b'], isA = resMode === 'auroc';
    $('#res-title').textContent = isA ? 'AUROC by method' : 'Main in-band glitches flagged at the frozen alarm';
    $('#res-sub').textContent = isA ? 'Higher is better · 0.5 is chance' : 'Fraction of glitches caught · each method uses its own validation alarm';
    Charts.hbars($('#chart-auroc'), {
      groups: keys.map(k => ({
        label: M[k].name,
        bars: periods.map(p => {
          const r = get(D.auroc, x => x.method === k && x.period === p);
          const v = isA ? r.auroc : r.flagged, lo = isA ? r.lo : r.flo, hi = isA ? r.hi : r.fhi;
          return { name: p, v, lo, hi, color: M[k].color,
            tip: `<b>${M[k].name} · ${p}</b>${isA ? 'AUROC' : 'Flagged'}: ${isA ? v.toFixed(3) : pct(v)}<br>95% CI: ${isA ? lo.toFixed(3) + '–' + hi.toFixed(3) : pct(lo) + '–' + pct(hi)}<br>${r.n_glitch} glitches · ${r.n_quiet} quiet` };
        })
      })),
      domain: isA ? [0.8, 1] : [0.4, 1], ticks: isA ? 4 : 6, fmt: isA ? v => v.toFixed(3) : v => pct(v, 0), fmtAxis: isA ? v => v.toFixed(2) : v => pct(v, 0), padL: 150
    });
    document.querySelectorAll('#chart-auroc rect[opacity]').forEach((r, i) => { if (i % 2 === 1) r.setAttribute('opacity', .5); });
    legend('#leg-auroc', MAIN, resHidden, drawRes);
    const note = document.createElement('span'); note.style.marginLeft = 'auto'; note.textContent = 'Solid = O3a · faded = O3b'; $('#leg-auroc').appendChild(note);
  }
  seg('#res-seg', m => { resMode = m; drawRes(); });

  /* ---------- Leaderboard ---------- */
  let lbPeriod = 'O3b';
  function leaderboard() {
    const rows = MAIN.map(k => ({ k, r: get(D.auroc, x => x.method === k && x.period === lbPeriod) })).sort((a, b) => b.r.auroc - a.r.auroc);
    let h = '<thead><tr><th>#</th><th>Method</th><th class="num">AUROC</th><th class="num">Flagged</th></tr></thead><tbody>';
    rows.forEach((o, i) => {
      const r = o.r, w = Math.max(0, (r.auroc - .8) / .2 * 100);
      h += `<tr><td class="${i === 0 ? 'best' : ''}">${i + 1}</td>
        <td><span class="mdot" style="background:${M[o.k].color}"></span>${M[o.k].name}
          <div style="height:5px;border-radius:5px;background:var(--surface2);margin-top:7px;max-width:220px"><div style="height:100%;width:${w}%;border-radius:5px;background:${M[o.k].color}"></div></div></td>
        <td class="num ${i === 0 ? 'best' : ''}">${r.auroc.toFixed(3)}<br><small style="color:var(--dim)">${r.lo.toFixed(3)}–${r.hi.toFixed(3)}</small></td>
        <td class="num">${pct(r.flagged)}</td></tr>`;
    });
    $('#tbl-main').innerHTML = h + '</tbody>';
  }
  seg('#lb-seg', v => { lbPeriod = v; leaderboard(); });

  /* ---------- Heatmap ---------- */
  function heatmap() {
    const cols = [['O3a', 'main', 'O3a · main'], ['O3a', 'low', 'O3a · low'], ['O3b', 'main', 'O3b · main'], ['O3b', 'low', 'O3b · low']];
    const box = $('#heat'); box.style.gridTemplateColumns = '124px repeat(4,1fr)';
    let h = '<div></div>' + cols.map(c => `<div class="h">${c[2]}</div>`).join('');
    ALL8.forEach(k => {
      h += `<div class="r"><span class="mdot" style="background:${M[k].color}"></span>${M[k].name}</div>`;
      cols.forEach(c => {
        const r = get(D.groups, x => x.method === k && x.period === c[0] && x.group === c[1]);
        const t = Math.max(0, Math.min(1, (r.auroc - .5) / .5)), hue = 8 + t * 168, l = 40 - t * 4;
        h += `<div class="c" style="background:hsl(${hue} 68% ${l}%)" title="${M[k].name} · ${c[2]} · n=${r.n}">${r.auroc.toFixed(2)}</div>`;
      });
    });
    box.innerHTML = h;
  }

  /* ---------- FAR ---------- */
  const farHidden = new Set();
  function drawFar() {
    const keys = MAIN.filter(k => !farHidden.has(k)), per = ['O3a test', 'O3b test', 'O3b matched', 'O4a'];
    Charts.vbars($('#chart-far'), {
      max: 0.12, fmtAxis: v => pct(v, 0),
      cats: per.map(p => ({ label: p, bars: keys.map(k => {
        const r = get(D.far, x => x.method === k && x.period === p);
        return { v: r.v, lo: r.lo, hi: r.hi, color: M[k].color, tip: `<b>${M[k].name} · ${p}</b>False alarms: ${pct(r.v, 2)}<br>95% CI: ${pct(r.lo, 2)}–${pct(r.hi, 2)}` };
      }) }))
    });
    legend('#leg-far', MAIN, farHidden, drawFar);
  }
  function drawReset() {
    const ks = ['dense-max', 'conv-max', 'energy-max'];
    Charts.hbars($('#chart-reset'), {
      groups: ks.map(k => { const r = get(D.reset, x => x.method === k); return { label: M[k].name, bars: [
        { name: 'Frozen', v: r.frozen, color: M[k].color, tip: `<b>${M[k].name}</b>Frozen alarm: ${pct(r.frozen, 2)}` },
        { name: 'Reset', v: r.reset, lo: r.lo, hi: r.hi, color: M[k].color, tip: `<b>${M[k].name}</b>Reset alarm: ${pct(r.reset, 2)}<br>95% CI ${pct(r.lo, 2)}–${pct(r.hi, 2)}` }] }; }),
      domain: [0, 0.07], ticks: 7, fmt: v => pct(v, 1), fmtAxis: v => pct(v, 0), padL: 120, W: 480
    });
    document.querySelectorAll('#chart-reset rect[opacity]').forEach((r, i) => { if (i % 2 === 1) r.setAttribute('opacity', .5); });
  }
  function drawAdapt() {
    const cols = ['#f43f5e', '#f59e0b', '#14b8a6'];
    Charts.hbars($('#chart-adapt'), {
      groups: D.adapt.map((r, i) => ({ label: r.label.replace('frozen_', '').replace('_o3', ' O3').replace(' / ', ' · '), bars: [{ name: r.label, v: r.v, lo: r.lo, hi: r.hi, color: cols[i], tip: `<b>${r.label}</b>FAR: ${pct(r.v, 2)}<br>95% CI ${pct(r.lo, 2)}–${pct(r.hi, 2)}` }] })),
      domain: [0, 0.12], ticks: 6, fmt: v => pct(v, 1), fmtAxis: v => pct(v, 0), padL: 120, W: 480
    });
  }
  function driftTables() {
    let h = '<thead><tr><th>Model</th><th class="num">Val AUROC</th><th class="num">O4a FAR (95% CI)</th></tr></thead><tbody>';
    D.seeds.forEach(s => h += `<tr><td>${s.model}</td><td class="num">${s.auroc.toFixed(3)}</td><td class="num">${pct(s.far, 2)} (${pct(s.lo, 1)}–${pct(s.hi, 1)})</td></tr>`);
    $('#tbl-seeds').innerHTML = h + '</tbody>';
    h = '<thead><tr><th>Class mix</th><th class="num">O3a</th><th class="num">O3b</th></tr></thead><tbody>';
    D.mix.filter(m => m.method === 'dense-max').forEach(m => h += `<tr><td>${m.mix.replace(/_/g, ' ')}</td><td class="num">${m.o3a.toFixed(2)}</td><td class="num">${m.o3b.toFixed(2)}</td></tr>`);
    $('#tbl-mix').innerHTML = h + '</tbody>';
  }

  /* ---------- Injection ---------- */
  let wf = 'BBH', per = 'O3b matched';
  const injHidden = new Set();
  const INJ = ['dense-max', 'conv-max', 'energy-max', 'dense-top5'];
  function drawInj() {
    const rows = INJ.filter(k => !injHidden.has(k)).map(k => {
      const r = get(D.injection, x => x.method === k && x.wf === wf && x.period === per);
      return { name: M[k].name, color: M[k].color, ys: r.snr };
    });
    Charts.lines($('#chart-inj'), { xs: [0, 20, 30], xdom: [-2, 32], series: rows });
    legend('#leg-inj', INJ, injHidden, drawInj);
    const d = get(D.injection, x => x.method === 'dense-max' && x.wf === wf && x.period === per).snr;
    const e = get(D.injection, x => x.method === 'energy-max' && x.wf === wf && x.period === per).snr;
    $('#inj-take').innerHTML = `<b>${wf} on ${per}:</b> Dense AE (max) flags ${pct(d[2], 0)} at proxy SNR 30 against a zero-signal baseline of ${pct(d[0], 1)}. Strain energy (max) flags ${pct(e[2], 0)} against ${pct(e[0], 1)}.`;
  }
  seg('#inj-wf', v => { wf = v; drawInj(); });
  seg('#inj-per', v => { per = v; drawInj(); });

  /* ---------- Gallery ---------- */
  const FIGS = [
    ['01_auroc_o3a_o3b', 'AUROC on O3a and O3b', 'Main in-band comparison', 'main'],
    ['02_group_auroc_heatmap', 'AUROC by glitch group', 'Where each method works', 'main'],
    ['03_false_alarm_periods', 'False alarms across periods', 'Quiet-background drift', 'drift'],
    ['04_o4a_alarm_reset', 'O4a alarm reset', 'Frozen vs. reset alarm', 'drift'],
    ['05_class_mix_drift', 'Class-mix drift', 'With and without Scattered_Light', 'drift'],
    ['06_realistic_injection_curves', 'Simulated injection curves', 'BNS, NSBH and BBH response', 'inj'],
    ['07_rho50', 'Proxy SNR for 50% flagged', 'Lower means more sensitive', 'inj'],
    ['08_seed_robustness', 'Seed robustness', 'Three dense-model seeds', 'post'],
    ['09_adaptation_far', 'O4a adaptation FAR', 'Post-hoc adaptation', 'post'],
    ['09b_adaptation_sensitivity', 'Adaptation sensitivity', 'Post-hoc', 'post'],
    ['10_validation_examples', 'Validation examples', 'Quiet and glitch windows', 'main'],
    ['adapted_injection', 'Adapted injection response', 'From the adaptation evaluator', 'post']
  ];
  function gallery(filter = 'all') {
    const g = $('#gallery'); g.innerHTML = '';
    FIGS.filter(f => filter === 'all' || f[3] === filter).forEach(f => {
      const d = document.createElement('div'); d.className = 'fig';
      d.innerHTML = `<div class="im"><img loading="lazy" src="assets/figures/${f[0]}.png" alt="${f[1]}"></div><div class="cap"><b>${f[1]}</b><span>${f[2]}</span></div>`;
      d.onclick = () => { const lb = $('#lightbox'); lb.querySelector('img').src = `assets/figures/${f[0]}.png`; lb.querySelector('p').textContent = f[1] + ' — ' + f[2]; lb.classList.add('open'); };
      g.appendChild(d);
    });
  }
  seg('#fig-filter', v => gallery(v));
  $('#lightbox').onclick = () => $('#lightbox').classList.remove('open');
  document.addEventListener('keydown', e => { if (e.key === 'Escape') $('#lightbox').classList.remove('open'); });

  /* ---------- Marquee ---------- */
  (function () {
    const items = ['GWOSC', 'Gravity Spy', 'Hanford H1', 'PyTorch', 'Autoencoders', 'O3a', 'O3b', 'O4a', 'Ripple waveforms', 'Bootstrap CIs', 'scikit-learn', 'NumPy · SciPy'];
    const t = $('#marquee'); t.innerHTML = items.concat(items).map(s => `<span>${s}</span>`).join('');
  })();

  /* ---------- Counters ---------- */
  function counters() {
    document.querySelectorAll('[data-count]').forEach(el => {
      const to = parseFloat(el.dataset.count), dec = +el.dataset.dec, t0 = performance.now(), dur = 1400;
      if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      (function f(now) { const p = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - p, 3), v = to * e;
        el.textContent = dec ? v.toFixed(dec) : Math.round(v).toLocaleString(); if (p < 1) requestAnimationFrame(f); })(t0);
    });
  }

  /* ---------- UI ---------- */
  function ui() {
    $('#menu').onclick = () => $('#links').classList.toggle('open');
    $('#links').onclick = () => $('#links').classList.remove('open');
    const root = document.documentElement;
    $('#theme').onclick = () => {
      root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light';
      try { localStorage.setItem('theme', root.dataset.theme); } catch (e) {}
      redraw(); window.dispatchEvent(new Event('themechange'));
    };
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: .08 });
    document.querySelectorAll('.reveal').forEach(n => io.observe(n));
    const secs = [...document.querySelectorAll('section[id]')], links = [...document.querySelectorAll('.links a')];
    const bar = $('#progress'), top = $('#totop');
    function onScroll() {
      let cur = ''; secs.forEach(s => { if (s.getBoundingClientRect().top < 140) cur = s.id; });
      links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + cur));
      const h = document.documentElement; bar.style.width = (scrollY / (h.scrollHeight - innerHeight) * 100) + '%';
      top.classList.toggle('show', scrollY > 700);
    }
    addEventListener('scroll', onScroll, { passive: true }); onScroll();
    top.onclick = () => scrollTo({ top: 0, behavior: 'smooth' });
  }

  function redraw() { drawSplits(); drawRes(); drawFar(); drawReset(); drawAdapt(); drawInj(); }
  leaderboard(); heatmap(); driftTables(); gallery(); redraw(); ui(); counters();
})();
