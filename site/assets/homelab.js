// Home lab page: builds the table of contents from the article's headings and renders the
// Mermaid diagrams already written in the page (no markdown, no manifest).
(() => {
  'use strict';
  const ROOT = new URL('..', document.currentScript.src).pathname;
  const art = document.getElementById('article');
  const slug = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');

  // Table of contents from h2 headings, with the current section highlighted while scrolling.
  const heads = [...art.querySelectorAll('h2')];
  heads.forEach((h) => { if (!h.id) h.id = slug(h.textContent); });
  const toc = document.getElementById('toc');
  toc.innerHTML = `<details open><summary>On this page</summary><ol>${heads.map((h) =>
    `<li><a href="#${h.id}" data-id="${h.id}">${h.textContent}</a></li>`).join('')}</ol></details>`;
  const narrow = matchMedia('(max-width:1080px)');
  const fit = () => { toc.querySelector('details').open = !narrow.matches; };
  fit(); narrow.addEventListener('change', fit);
  const links = new Map([...toc.querySelectorAll('a')].map((a) => [a.dataset.id, a]));
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      links.forEach((a) => a.removeAttribute('aria-current'));
      const a = links.get(e.target.id);
      if (a) a.setAttribute('aria-current', 'true');
    });
  }, {rootMargin: '-15% 0px -75% 0px'});
  heads.forEach((h) => spy.observe(h));

  // Diagrams.
  (async () => {
    const nodes = [...art.querySelectorAll('pre.mermaid')];
    window.__mermaidErrors = [];
    try {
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
    } catch (e) { window.__mermaidErrors.push(String(e && e.message || e)); }
    window.__mermaidDone = true;
  })();
})();
