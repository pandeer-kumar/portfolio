(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const ease = t => 1 - Math.pow(1 - t, 3);
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const vh = () => window.innerHeight;
  const pinProgress = el => { const r = el.getBoundingClientRect(); const t = r.height - vh(); return t <= 0 ? 0 : clamp(-r.top / t); };

  /* ---------- Hero network canvas ---------- */
  const cv = document.getElementById('net'), ctx = cv.getContext('2d');
  let W, H, nodes = [], colA, colB, mouse = {x: -999, y: -999};
  function readColors(){ colA = css('--accent') || '#2B55F5'; colB = css('--ink-2') || '#525A69'; }
  function size(){
    const dpr = Math.min(2, devicePixelRatio || 1);
    W = cv.clientWidth; H = cv.clientHeight; cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.round(clamp(W * H / 16000, 24, 80));
    nodes = Array.from({length: n}, () => ({x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .25, vy: (Math.random() - .5) * .25, r: Math.random() < .12 ? 2.6 : 1.4}));
  }
  function drawNet(){
    ctx.clearRect(0, 0, W, H);
    const d2 = 140 * 140;
    for (const p of nodes){
      if (!reduce){ p.x += p.vx; p.y += p.vy; if (p.x < 0 || p.x > W) p.vx *= -1; if (p.y < 0 || p.y > H) p.vy *= -1; }
    }
    for (let i = 0; i < nodes.length; i++){
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++){
        const b = nodes[j], dx = a.x - b.x, dy = a.y - b.y, d = dx * dx + dy * dy;
        if (d < d2){ ctx.globalAlpha = (1 - d / d2) * .22; ctx.strokeStyle = colB; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); }
      }
      const md = (a.x - mouse.x) ** 2 + (a.y - mouse.y) ** 2;
      if (md < 180 * 180){ ctx.globalAlpha = (1 - md / (180 * 180)) * .7; ctx.strokeStyle = colA; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(mouse.x, mouse.y); ctx.stroke(); }
    }
    for (const p of nodes){ ctx.globalAlpha = p.r > 2 ? .9 : .45; ctx.fillStyle = p.r > 2 ? colA : colB; ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, 7); ctx.fill(); }
    ctx.globalAlpha = 1;
  }
  const hero = document.querySelector('.hero');
  hero.addEventListener('pointermove', e => { const r = cv.getBoundingClientRect(); mouse.x = e.clientX - r.left; mouse.y = e.clientY - r.top; });
  hero.addEventListener('pointerleave', () => { mouse.x = mouse.y = -999; });
  readColors(); size();
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', readColors);
  new MutationObserver(readColors).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});

  /* ---------- KPI count-up ---------- */
  const kpis = [...document.querySelectorAll('[data-count]')];
  if (!reduce){
    const t0 = performance.now();
    const tick = now => {
      const t = ease(clamp((now - t0 - 250) / 1400));
      kpis.forEach(k => { k.textContent = (k.dataset.prefix || '') + Math.round(+k.dataset.count * t) + (k.dataset.suffix || ''); });
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /* ---------- Statement words ---------- */
  const st = document.getElementById('statement');
  const hlWords = new Set(['failure', 'modes.', 'slow,', 'allowed', '3am', 'platform']);
  st.innerHTML = st.textContent.split(' ').map(w => `<span class="w${hlWords.has(w) ? ' hl' : ''}">${w}</span>`).join(' ');
  const words = [...st.querySelectorAll('.w')];

  /* ---------- Pulse diagram ---------- */
  const pulse = document.getElementById('pulse');
  const steps = [...document.querySelectorAll('#steps .step')];
  const rails = [...document.querySelectorAll('#rail b')];
  const draws = [...document.querySelectorAll('#draws .draw')];
  const litNodes = [...document.querySelectorAll('#diagram .node')];
  const pktG = document.getElementById('pkts');
  draws.forEach(p => { p.style.strokeDasharray = 1; p.style.strokeDashoffset = 1; });
  const pkts = draws.map((p, i) => {
    const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    c.setAttribute('r', 4.5); c.setAttribute('class', 'pkt'); c.style.opacity = 0; pktG.appendChild(c);
    return {c, p, len: p.getTotalLength(), off: i * .23, dir: i === 4 ? 1 : 1};
  });
  let curStep = -1;

  /* ---------- CSO ---------- */
  const cso = document.getElementById('cso'), bigNum = document.getElementById('bigNum'), big = document.getElementById('big');
  const flow = [...document.querySelectorAll('#flow li')], csoStage = document.getElementById('csoStage');

  /* ---------- TPAAS pipeline grid ---------- */
  const pipe = document.getElementById('pipe'), grid = document.getElementById('pipeGrid');
  const envs = ['dev', 'QA', 'prod'], stages = ['Build', 'Deploy', 'Approve', 'Monitor'];
  grid.innerHTML = '<div></div>' + stages.map(s => `<div class="hd mono">${s}</div>`).join('') +
    envs.map(e => `<div class="env">${e}</div>` + stages.map(s => `<div class="cell" data-cell><i></i>${s === 'Approve' && e === 'dev' ? 'Auto' : s === 'Approve' ? 'Gate' : s === 'Build' ? 'Artifact' : s === 'Deploy' ? 'K8s' : 'Live logs'}</div>`).join('')).join('');
  const cells = [...grid.querySelectorAll('[data-cell]')];

  /* ---------- Horizontal gallery ---------- */
  const builds = document.getElementById('builds'), track = document.getElementById('track');
  let galleryPinned = false;
  function layoutGallery(){
    const narrow = innerWidth < 760 || reduce;
    galleryPinned = !narrow;
    builds.classList.toggle('gallery-static', narrow);
    if (narrow){ builds.style.height = ''; track.style.transform = ''; builds.querySelector('.pin').style.position = 'relative'; builds.querySelector('.pin').style.height = 'auto'; builds.querySelector('.pin').style.paddingBlock = '90px'; return; }
    const pin = builds.querySelector('.pin'); pin.style.position = ''; pin.style.height = ''; pin.style.paddingBlock = '';
    const extra = track.scrollWidth - innerWidth;
    builds.style.height = (vh() + Math.max(0, extra) * 1.1) + 'px';
  }

  /* ---------- Reveal ---------- */
  const reveals = [...document.querySelectorAll('.reveal')];
  if (!reduce){
    reveals.forEach(el => { if (el.getBoundingClientRect().top > vh()) el.classList.add('pre'); });
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting){ e.target.classList.remove('pre'); io.unobserve(e.target); } }), {rootMargin: '0px 0px -12% 0px'});
    reveals.forEach(el => io.observe(el));
  }

  /* ---------- Frame loop ---------- */
  const heroInner = document.getElementById('heroInner');
  function frame(now){
    // hero recede
    const hr = hero.getBoundingClientRect();
    if (hr.bottom > 0){
      drawNet();
      if (!reduce){ const p = clamp(-hr.top / hr.height); heroInner.style.transform = `translateY(${p * 80}px) scale(${1 - p * .08})`; heroInner.style.opacity = 1 - p * .75; }
    }
    // statement
    const sr = st.getBoundingClientRect();
    if (sr.top < vh() && sr.bottom > 0){
      const p = reduce ? 1 : clamp((vh() * .85 - sr.top) / (sr.height + vh() * .35));
      const n = p * words.length;
      words.forEach((w, i) => { w.style.opacity = reduce ? 1 : (.16 + .84 * clamp(n - i)); });
    }
    // pulse
    const pr = pulse.getBoundingClientRect();
    if (pr.top < vh() && pr.bottom > 0){
      const p = reduce ? 1 : pinProgress(pulse);
      const s = Math.min(3, Math.floor(p * 4.0001));
      if (s !== curStep){ steps.forEach((el, i) => el.classList.toggle('on', i === s)); curStep = s; }
      rails.forEach((b, i) => { b.style.transform = `scaleX(${clamp(p * 4 - i)})`; });
      draws.forEach(d => { const k = +d.dataset.step; const local = k === 0 ? clamp(p * 4 / .8) : clamp((p * 4 - k) / .7); d.style.strokeDashoffset = 1 - local; d._done = local; });
      litNodes.forEach(g => g.classList.toggle('lit', p * 4 >= +g.dataset.lit + (g.dataset.lit === '0' ? 0 : .35)));
      pkts.forEach(k => {
        if ((k.p._done || 0) < 1 || reduce){ k.c.style.opacity = 0; return; }
        const t = ((now / 1600) + k.off) % 1, pt = k.p.getPointAtLength(t * k.len);
        k.c.setAttribute('cx', pt.x); k.c.setAttribute('cy', pt.y); k.c.style.opacity = Math.sin(t * Math.PI);
      });
    }
    // cso
    const cr = cso.getBoundingClientRect();
    if (cr.top < vh() && cr.bottom > 0){
      const p = reduce ? 1 : pinProgress(cso);
      const a = ease(clamp(p / .4));
      bigNum.textContent = '£' + Math.round(220 * a) + 'K';
      big.style.transform = `scale(${.72 + .28 * a})`;
      const lit = Math.floor(clamp((p - .4) / .55) * 7.0001);
      flow.forEach((li, i) => li.classList.toggle('on', i < lit));
      csoStage.textContent = lit === 0 ? 'Pipeline idle' : lit >= 7 ? 'Saving recorded ✓' : 'Running · ' + flow[lit - 1].textContent;
    }
    // tpaas
    const tr = pipe.getBoundingClientRect();
    if (tr.top < vh() && tr.bottom > 0){
      const p = reduce ? 1 : clamp((vh() * .9 - tr.top) / (tr.height + vh() * .35));
      const order = [0,1,2,3, 4,5,6,7, 8,9,10,11]; // row by row: dev, QA, prod
      const n = p * (order.length + 1);
      cells.forEach((c, i) => { c.classList.toggle('done', i < Math.floor(n)); c.classList.toggle('run', i === Math.floor(n) && n < order.length); });
    }
    // gallery
    if (galleryPinned){
      const p = pinProgress(builds);
      const extra = Math.max(0, track.scrollWidth - innerWidth);
      track.style.transform = `translate3d(${-p * extra}px,0,0)`;
    }
    requestAnimationFrame(frame);
  }
  layoutGallery();
  let rT; addEventListener('resize', () => { clearTimeout(rT); rT = setTimeout(() => { size(); layoutGallery(); }, 120); });
  requestAnimationFrame(frame);

  /* ---------- Copy email ---------- */
  const btn = document.getElementById('copyMail'), lab = document.getElementById('copied'), mail = document.getElementById('mailText');
  btn.addEventListener('click', () => {
    const done = () => { lab.textContent = 'Copied'; setTimeout(() => lab.textContent = 'Copy', 1800); };
    try {
      navigator.clipboard.writeText(mail.textContent).then(done, () => { const r = document.createRange(); r.selectNodeContents(mail); getSelection().removeAllRanges(); getSelection().addRange(r); lab.textContent = 'Selected'; });
    } catch (e) { const r = document.createRange(); r.selectNodeContents(mail); getSelection().removeAllRanges(); getSelection().addRange(r); }
  });
})();
