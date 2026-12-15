// Blog pages: /blog/ lists posts from manifest.json; /blog/read.html?s=<post dir> renders one
// post (a single markdown page) with a table of contents, reading progress and Mermaid diagrams.
(() => {
  'use strict';
  // Site root, derived from this script's URL (<root>/assets/blog.js), so the pages work
  // at the domain root (the container) and under a subpath (GitHub Pages: /portfolio/site/).
  const ROOT = new URL('..', document.currentScript.src).pathname;
  const MANIFEST = `${ROOT}blog/manifest.json`;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const href = (dir) => `${ROOT}blog/read.html?s=${encodeURIComponent(dir)}`;
  const fmtDate = (d) => new Date(`${d}T00:00:00Z`).toLocaleDateString('en-GB', {day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC'});
  const slug = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  const tags = (p) => `<div class="tags">${p.tags.map((t) => `<span>${esc(t)}</span>`).join('')}</div>`;
  const meta = (p) => `<span class="mono">${esc(p.domain)}</span><span class="dot"></span><span>${esc(p.format)}</span><span class="dot"></span><span>${esc(p.readTime)} read</span>`;

  async function manifest() {
    const r = await fetch(MANIFEST, {cache: 'no-cache'});
    if (!r.ok) throw new Error(`manifest: HTTP ${r.status}`);
    return (await r.json()).posts;
  }

  // ---------- List page ----------
  // Each domain gets its own hue, so tiles from one topic share a colour.
  const HUES = {
    'Agents and harnesses': 225, 'Inference and serving': 28, 'Model architecture': 275,
    'Retrieval and knowledge': 160, 'Security and guardrails': 350, 'Evaluation and benchmarks': 48,
    'Training and post-training': 200, 'Reasoning and test-time compute': 300, 'AI infrastructure': 15,
    'Multimodal': 185, 'Alignment and interpretability': 125, 'Production case studies': 250,
  };
  function hue(d) {
    if (d in HUES) return HUES[d];
    let h = 0;
    for (const c of d) h = (h * 31 + c.charCodeAt(0)) % 360;
    return h;
  }
  function tile(p) {
    return `<li><a class="tile" href="${href(p.dir)}" style="--h:${hue(p.domain)}">
      <div class="band"><span class="mono">${esc(p.domain)}</span><span class="fmt">${esc(p.format)}</span></div>
      <div class="tile-body">
        <h2>${esc(p.title)}</h2>
        <p>${esc(p.hook)}</p>
        ${tags(p)}
      </div>
      <div class="tile-foot"><span>${esc(p.readTime)} read</span><time datetime="${p.date}">${fmtDate(p.date)}</time></div>
    </a></li>`;
  }

  async function listPage() {
    const el = $('posts');
    let posts;
    try { posts = await manifest(); } catch (e) {
      el.innerHTML = `<p class="muted">Could not load the list (${esc(e.message)}).</p>`;
      return;
    }
    if (!posts.length) { el.innerHTML = '<p class="muted">Nothing published yet.</p>'; return; }
    const domains = [...new Set(posts.map((p) => p.domain))].sort();
    const filters = $('filters');
    filters.innerHTML = ['All', ...domains].map((d, i) =>
      `<button type="button" data-d="${esc(d)}" aria-pressed="${i === 0}">${esc(d)}</button>`).join('');
    // Search matches every word of the query against the title, hook, domain, format, tags
    // and section headings, so "kv cache eviction" finds posts that mention all three.
    const norm = (t) => t.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, ' ');
    const hay = new Map(posts.map((p) => [p, norm([p.title, p.hook, p.domain, p.format, ...p.tags, ...(p.sections || [])].join(' '))]));
    const q = $('q');
    let domain = 'All';
    const draw = () => {
      const words = norm(q.value).split(' ').filter(Boolean);
      const list = posts.filter((p) => (domain === 'All' || p.domain === domain)
        && words.every((w) => hay.get(p).includes(w)));
      el.innerHTML = list.length ? `<ol class="tiles">${list.map(tile).join('')}</ol>`
        : `<p class="muted">No articles match${q.value.trim() ? ` “${esc(q.value.trim())}”` : ''}${domain !== 'All' ? ` in ${esc(domain)}` : ''}.</p>`;
      const n = list.length, all = posts.length;
      $('count').textContent = n === all ? `${all} ${all === 1 ? 'article' : 'articles'}` : `${n} of ${all} articles`;
      const u = new URL(location.href);
      if (q.value.trim()) u.searchParams.set('q', q.value.trim()); else u.searchParams.delete('q');
      history.replaceState(null, '', u);
    };
    filters.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      filters.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      domain = b.dataset.d;
      draw();
    });
    q.value = new URLSearchParams(location.search).get('q') || '';
    q.addEventListener('input', draw);
    q.addEventListener('keydown', (e) => { if (e.key === 'Escape') { q.value = ''; draw(); } });
    document.addEventListener('keydown', (e) => {
      if (e.key === '/' && document.activeElement !== q && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) {
        e.preventDefault(); q.focus();
      }
    });
    draw();
  }

  // ---------- Article page ----------
  function externalLinks(root) {
    root.querySelectorAll('a[href]').forEach((a) => {
      if (/^https?:/.test(a.getAttribute('href'))) { a.target = '_blank'; a.rel = 'noopener'; }
    });
  }

  // Headings get stable ids and a hover anchor; returns the h2/h3 list for the contents.
  function anchorHeadings(root) {
    const seen = new Map();
    return [...root.querySelectorAll('h2, h3')].map((h) => {
      let id = slug(h.textContent) || 'section';
      const n = seen.get(id) || 0;
      seen.set(id, n + 1);
      if (n) id += `-${n + 1}`;
      h.id = id;
      h.dataset.label = h.textContent.trim();
      h.insertAdjacentHTML('beforeend', ` <a class="anchor" href="#${id}" aria-label="Link to this section">#</a>`);
      return h;
    });
  }

  // Diagrams and their italic caption line become one figure; "What to remember" quotes become
  // callouts; tables scroll on their own; code blocks get a language label and a copy button.
  function shape(root) {
    root.querySelectorAll('pre > code.language-mermaid').forEach((code) => {
      const fig = document.createElement('figure');
      fig.className = 'diagram';
      const pre = document.createElement('pre');
      pre.className = 'mermaid';
      pre.textContent = code.textContent;
      fig.appendChild(pre);
      const host = code.parentElement;
      const cap = host.nextElementSibling;
      host.replaceWith(fig);
      if (cap && cap.tagName === 'P' && cap.children.length === 1 && cap.firstElementChild.tagName === 'EM'
          && cap.textContent.trim() === cap.firstElementChild.textContent.trim()) {
        const fc = document.createElement('figcaption');
        fc.innerHTML = cap.firstElementChild.innerHTML;
        fig.appendChild(fc);
        cap.remove();
      }
    });
    root.querySelectorAll('blockquote').forEach((q) => {
      if (/^what to remember/i.test(q.textContent.trim())) q.classList.add('remember');
    });
    root.querySelectorAll('table').forEach((t) => {
      const w = document.createElement('div');
      w.className = 'table-wrap';
      t.replaceWith(w);
      w.appendChild(t);
    });
    root.querySelectorAll('pre > code').forEach((code) => {
      const pre = code.parentElement;
      const lang = (/language-(\w+)/.exec(code.className) || [])[1] || 'text';
      const box = document.createElement('div');
      box.className = 'code';
      box.innerHTML = `<div class="code-bar"><span>${esc(lang)}</span><button type="button">Copy</button></div>`;
      box.querySelector('button').addEventListener('click', async (e) => {
        try { await navigator.clipboard.writeText(code.textContent); e.target.textContent = 'Copied'; }
        catch { e.target.textContent = 'Select and copy'; }
        setTimeout(() => { e.target.textContent = 'Copy'; }, 1600);
      });
      pre.replaceWith(box);
      box.appendChild(pre);
    });
  }

  function buildToc(heads) {
    const items = [];
    let cur = null;
    for (const h of heads) {
      const link = `<a href="#${h.id}" data-id="${h.id}">${esc(h.dataset.label)}</a>`;
      if (h.tagName === 'H2') { cur = {link, kids: []}; items.push(cur); }
      else if (cur) cur.kids.push(`<li>${link}</li>`);
    }
    const toc = $('toc');
    toc.innerHTML = `<details open><summary>On this page</summary><ol>${items.map((i) =>
      `<li>${i.link}${i.kids.length ? `<ol>${i.kids.join('')}</ol>` : ''}</li>`).join('')}</ol></details>`;
    const narrow = matchMedia('(max-width: 1080px)');
    const fit = () => { toc.querySelector('details').open = !narrow.matches; };
    fit();
    narrow.addEventListener('change', fit);
    toc.addEventListener('click', (e) => { if (e.target.closest('a') && narrow.matches) toc.querySelector('details').open = false; });

    // Highlight the section being read and open its sub-list; drive the progress bar.
    const links = new Map([...toc.querySelectorAll('a')].map((a) => [a.dataset.id, a]));
    let active = null;
    const setActive = (id) => {
      const a = links.get(id);
      if (!a || a === active) return;
      active?.removeAttribute('aria-current');
      toc.querySelectorAll('li.open').forEach((li) => li.classList.remove('open'));
      a.setAttribute('aria-current', 'true');
      a.parentElement.classList.add('open');
      a.parentElement.parentElement.closest('li')?.classList.add('open');
      active = a;
    };
    const onScroll = () => {
      let id = heads[0]?.id;
      for (const h of heads) { if (h.getBoundingClientRect().top < 120) id = h.id; else break; }
      setActive(id);
      const art = $('article').getBoundingClientRect();
      const done = Math.min(1, Math.max(0, -art.top / Math.max(1, art.height - innerHeight)));
      $('progress').style.transform = `scaleX(${done})`;
    };
    addEventListener('scroll', onScroll, {passive: true});
    onScroll();
  }

  async function renderMermaid(root) {
    const nodes = [...root.querySelectorAll('pre.mermaid')];
    window.__mermaidErrors = [];
    if (!nodes.length) { window.__mermaidDone = true; return; }
    await new Promise((ok, fail) => {
      const s = document.createElement('script');
      s.src = `${ROOT}assets/vendor/mermaid.min.js`;
      s.onload = ok; s.onerror = () => fail(new Error('mermaid failed to load'));
      document.head.appendChild(s);
    });
    const dark = matchMedia('(prefers-color-scheme: dark)').matches;
    window.mermaid.initialize({startOnLoad: false, securityLevel: 'strict', theme: dark ? 'dark' : 'neutral',
      fontFamily: 'Geist, Helvetica Neue, Arial, sans-serif', flowchart: {htmlLabels: false}});
    for (const n of nodes) {
      try { await window.mermaid.run({nodes: [n]}); }
      catch (e) { window.__mermaidErrors.push(String(e && e.message || e)); n.classList.add('mermaid-error'); }
    }
    window.__mermaidDone = true;
  }

  async function readPage() {
    const art = $('article');
    const q = new URLSearchParams(location.search);
    try {
      const posts = await manifest();
      const p = posts.find((x) => x.dir === q.get('s'));
      if (!p) throw new Error('not found');
      const r = await fetch(`${ROOT}blog/${p.dir}/index.md`, {cache: 'no-cache'});
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const md = (await r.text()).replace(/^---\n[\s\S]*?\n---\n/, '');
      document.title = `${p.title} · Writing`;
      $('head').innerHTML = `
        <a class="crumb" href="${ROOT}blog/">← All writing</a>
        <div class="meta">${meta(p)}</div>
        <h1>${esc(p.title)}</h1>
        <p class="lede">${esc(p.hook)}</p>
        <div class="byline"><time datetime="${p.date}">${fmtDate(p.date)}</time>${tags(p)}</div>
        ${p.aiGenerated ? '<p class="ai-note">Researched and written by an AI model. Sources are listed at the end; check them before relying on a claim.</p>' : ''}`;
      art.innerHTML = window.marked.parse(md);
      shape(art);
      externalLinks(art);
      const heads = anchorHeadings(art);
      buildToc(heads);

      const others = posts.filter((x) => x.dir !== p.dir).slice(0, 3);
      $('more').innerHTML = others.length ? `<h2 class="mono">More writing</h2><div class="more-grid">${others.map((o) =>
        `<a href="${href(o.dir)}"><div class="meta">${meta(o)}</div><h3>${esc(o.title)}</h3></a>`).join('')}</div>` : '';

      // Old chapter links (&c=02-...) land on the matching part of the single page.
      const c = /^(\d{2})-/.exec(q.get('c') || '');
      const target = location.hash ? document.getElementById(decodeURIComponent(location.hash.slice(1)))
        : c ? heads.find((h) => h.tagName === 'H2' && h.dataset.label.startsWith(`Part ${Number(c[1])}:`)) : null;
      await renderMermaid(art);
      target?.scrollIntoView();
    } catch (e) {
      art.innerHTML = `<p class="muted">Could not load this page (${esc(e.message)}). <a href="${ROOT}blog/">Back to the list</a>.</p>`;
      window.__mermaidDone = true;
    }
  }

  if ($('posts')) listPage();
  if ($('article')) readPage();
})();
