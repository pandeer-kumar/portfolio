// Blog pages: /blog/ lists series from manifest.json; /blog/read.html?s=<series dir>&c=<file>
// renders one markdown file (the series overview when c is absent) and its Mermaid diagrams.
(() => {
  'use strict';
  // Site root, derived from this script's URL (<root>/assets/blog.js), so the pages work
  // at the domain root (the container) and under a subpath (GitHub Pages: /portfolio/).
  const ROOT = new URL('..', document.currentScript.src).pathname;
  const MANIFEST = `${ROOT}blog/manifest.json`;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const href = (s, c) => `${ROOT}blog/read.html?s=${encodeURIComponent(s)}${c ? `&c=${encodeURIComponent(c)}` : ''}`;
  const fmtDate = (d) => new Date(`${d}T00:00:00Z`).toLocaleDateString('en-GB', {day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC'});

  async function manifest() {
    const r = await fetch(MANIFEST, {cache: 'no-cache'});
    if (!r.ok) throw new Error(`manifest: HTTP ${r.status}`);
    return r.json();
  }

  function tile(s) {
    return `<a class="tile" href="${href(s.dir)}">
      <span class="mono">${esc(s.domain)} · ${esc(s.format)} · ${esc(s.chapters)} chapters · ${esc(s.readTime)}</span>
      <h2>${esc(s.title)}</h2>
      <p>${esc(s.hook)}</p>
      <div class="tags">${s.tags.map((t) => `<span>${esc(t)}</span>`).join('')}</div>
      <span class="meta">${fmtDate(s.date)}${s.aiGenerated ? ' · AI-generated' : ''}</span>
    </a>`;
  }

  async function listPage() {
    const el = $('tiles');
    try {
      const {series} = await manifest();
      el.innerHTML = series.length ? series.map(tile).join('') : '<p class="muted">Nothing published yet.</p>';
    } catch (e) {
      el.innerHTML = `<p class="muted">Could not load the list (${esc(e.message)}).</p>`;
    }
  }

  // Markdown links between files of a series (01-foo.md, index.md) become reader URLs.
  function rewriteLinks(root, dir) {
    root.querySelectorAll('a[href]').forEach((a) => {
      const h = a.getAttribute('href');
      const m = /^(?:\.\/)?([a-z0-9-]+)\.md(#.*)?$/.exec(h);
      if (m) a.setAttribute('href', href(dir, m[1] === 'index' ? '' : m[1]) + (m[2] || ''));
      else if (/^https?:/.test(h)) { a.target = '_blank'; a.rel = 'noopener'; }
    });
  }

  async function renderMermaid(root) {
    const blocks = [...root.querySelectorAll('pre > code.language-mermaid')];
    if (!blocks.length) return;
    const nodes = blocks.map((code) => {
      const pre = document.createElement('pre');
      pre.className = 'mermaid';
      pre.textContent = code.textContent;
      code.parentElement.replaceWith(pre);
      return pre;
    });
    await new Promise((ok, fail) => {
      const s = document.createElement('script');
      s.src = `${ROOT}assets/vendor/mermaid.min.js`;
      s.onload = ok; s.onerror = () => fail(new Error('mermaid failed to load'));
      document.head.appendChild(s);
    });
    const dark = matchMedia('(prefers-color-scheme: dark)').matches;
    window.mermaid.initialize({startOnLoad: false, securityLevel: 'strict', theme: dark ? 'dark' : 'neutral',
      fontFamily: 'Geist, Helvetica Neue, Arial, sans-serif', flowchart: {htmlLabels: false}});
    window.__mermaidErrors = [];
    for (const n of nodes) {
      try { await window.mermaid.run({nodes: [n]}); }
      catch (e) { window.__mermaidErrors.push(String(e && e.message || e)); n.classList.add('mermaid-error'); }
    }
    window.__mermaidDone = true;
  }

  async function readPage() {
    const art = $('article');
    const q = new URLSearchParams(location.search);
    const dir = q.get('s');
    const file = q.get('c') || '';
    try {
      const {series} = await manifest();
      const s = series.find((x) => x.dir === dir);
      const ch = s && (file ? s.chapterList.find((c) => c.file === file) : {file: 'index', title: s.title});
      if (!ch) throw new Error('not found');
      const r = await fetch(`${ROOT}blog/${s.dir}/${ch.file}.md`, {cache: 'no-cache'});
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const md = (await r.text()).replace(/^---\n[\s\S]*?\n---\n/, '');
      const idx = s.chapterList.findIndex((c) => c.file === ch.file);
      document.title = `${ch.title} · Writing`;

      const head = file
        ? `<span class="mono">Chapter ${idx + 1} of ${s.chapterList.length} · ${esc(ch.readTime)}</span><h1>${esc(ch.title)}</h1>`
        : `<span class="mono">${esc(s.domain)} · ${esc(s.format)} · ${esc(s.chapters)} chapters · ${esc(s.readTime)} · ${fmtDate(s.date)}</span><h1>${esc(s.title)}</h1><p class="lede">${esc(s.hook)}</p>`;
      const note = s.aiGenerated
        ? '<p class="ai-note">AI-generated: researched and written by an AI model. Check the sources at the end of each chapter before relying on a claim.</p>' : '';
      const prev = idx > 0 ? s.chapterList[idx - 1] : (idx === 0 ? {file: '', title: 'Overview'} : null);
      const next = idx < s.chapterList.length - 1 ? s.chapterList[idx + 1] : null;
      const pager = `<nav class="pager" aria-label="Chapter navigation">
        ${prev ? `<a href="${href(s.dir, prev.file)}"><span class="mono">Previous</span>${esc(prev.title)}</a>` : '<span></span>'}
        ${next ? `<a class="next" href="${href(s.dir, next.file)}"><span class="mono">${idx < 0 ? 'Start reading' : 'Next'}</span>${esc(next.title)}</a>` : ''}
      </nav>`;

      art.innerHTML = `<header class="post-head">${head}${note}</header><div class="md">${window.marked.parse(md)}</div>${pager}`;
      rewriteLinks(art, s.dir);
      $('toc').innerHTML = `<a class="series" href="${href(s.dir)}">${esc(s.title)}</a><ol>${s.chapterList.map((c) =>
        `<li><a href="${href(s.dir, c.file)}"${c.file === ch.file ? ' aria-current="page"' : ''}>${esc(c.title)}</a></li>`).join('')}</ol>`;
      if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
      await renderMermaid(art);
    } catch (e) {
      art.innerHTML = `<p class="muted">Could not load this page (${esc(e.message)}). <a href="${ROOT}blog/">Back to the list</a>.</p>`;
    }
  }

  if ($('tiles')) listPage();
  if ($('article')) readPage();
})();
