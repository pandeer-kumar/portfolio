#!/usr/bin/env python3
"""Validate the blog series under site/blog/ and write site/blog/manifest.json.

Each series is a folder site/blog/<yyyy-mm-dd>-<slug>/ holding index.md (the tile)
and 01-<slug>.md, 02-<slug>.md, ... (the chapters). The pages in site/blog/ read
manifest.json to list series and to find chapters, so run this after adding or
editing a series:

    python3 scripts/build-blog.py           # validate and rewrite the manifest
    python3 scripts/build-blog.py --check   # validate; fail if the manifest is stale (CI)

Standard library only, so it runs anywhere Python 3.9+ does.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOG = ROOT / "site" / "blog"
MANIFEST = BLOG / "manifest.json"

SERIES_KEYS = ["title", "hook", "domain", "format", "tags", "chapters", "readTime", "date", "aiGenerated"]
CHAPTER_KEYS = ["title", "series", "order", "readTime", "aiGenerated"]
DOMAINS = {
    "Model architecture", "Training and post-training", "Reasoning and test-time compute",
    "Inference and serving", "Agents and harnesses", "Retrieval and knowledge",
    "Evaluation and benchmarks", "Security and guardrails", "Alignment and interpretability",
    "Multimodal", "AI infrastructure", "Production case studies",
}
FORMATS = {"deep-dive", "paper", "case-study", "build", "landscape", "benchmark"}
REQUIRED_SECTIONS = ["Trade-offs and limitations", "Common misconceptions or mistakes", "Sources"]
SERIES_DIR = re.compile(r"^(\d{4}-\d{2}-\d{2})-([a-z0-9]+(?:-[a-z0-9]+)*)$")
CHAPTER_FILE = re.compile(r"^(\d{2})-([a-z0-9]+(?:-[a-z0-9]+)*)\.md$")
READ_TIME = re.compile(r"^\d+ min$")
# Flowchart edges: -->, ---, -.->, ==>, with optional |label| right after the arrow.
EDGE = re.compile(r"(?:--+>|-\.+->|==+>|---)(\|[^|]*\|)?")


def parse_value(raw: str):
    raw = raw.strip()
    if raw.startswith('"') and raw.endswith('"') and len(raw) >= 2:
        return json.loads(raw)
    if raw.startswith("[") and raw.endswith("]"):
        return [parse_value(p) for p in raw[1:-1].split(",") if p.strip()]
    if raw in ("true", "false"):
        return raw == "true"
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    return raw


def split_frontmatter(text: str, where: str, errors: list[str]):
    if not text.startswith("---\n"):
        errors.append(f"{where}: missing frontmatter")
        return [], text
    end = text.find("\n---\n", 4)
    if end < 0:
        errors.append(f"{where}: unterminated frontmatter")
        return [], text
    pairs = []
    for line in text[4:end].splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            errors.append(f"{where}: bad frontmatter line {line!r}")
            continue
        pairs.append((key.strip(), parse_value(value)))
    return pairs, text[end + 5:]


def check_keys(pairs, expected, where, errors):
    keys = [k for k, _ in pairs]
    if keys != expected:
        errors.append(f"{where}: frontmatter keys {keys} must be exactly {expected} in that order")
    return dict(pairs)


def check_body(body: str, where: str, errors: list[str], chapter: bool) -> int:
    lines = body.splitlines()
    blocks, i = 0, 0
    while i < len(lines):
        if lines[i].strip() == "```mermaid":
            start, i = i, i + 1
            src = []
            while i < len(lines) and lines[i].strip() != "```":
                src.append(lines[i])
                i += 1
            blocks += 1
            check_mermaid(src, f"{where}:{start + 1}", errors)
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if not nxt.startswith("*"):
                errors.append(f"{where}:{start + 1}: diagram needs an italic caption line right after it")
        i += 1
    if chapter:
        if blocks < 2:
            errors.append(f"{where}: needs at least 2 mermaid diagrams, has {blocks}")
        headings = [l[3:].strip() for l in lines if l.startswith("## ")]
        if headings[-3:] != REQUIRED_SECTIONS:
            errors.append(f"{where}: must end with sections {REQUIRED_SECTIONS}, ends with {headings[-3:]}")
    elif blocks < 1:
        errors.append(f"{where}: overview needs a mermaid diagram")
    # Words outside code blocks.
    prose = re.sub(r"```.*?```", "", body, flags=re.S)
    return len(re.findall(r"\b\w[\w'-]*\b", prose))


def check_mermaid(src: list[str], where: str, errors: list[str]) -> None:
    if not src:
        errors.append(f"{where}: empty diagram")
        return
    kind = src[0].split()[0]
    if kind in ("flowchart", "graph"):
        nodes = set()
        for line in src[1:]:
            line = line.strip()
            if not line or line.startswith(("%%", "classDef", "class ", "style ", "subgraph", "end", "direction")):
                continue
            nodes.update(re.findall(r"(?:^|[\s&>|])([A-Za-z][A-Za-z0-9_]*)\s*[\[\(\{>]", " " + line))
            for m in EDGE.finditer(line):
                if not m.group(1):
                    errors.append(f"{where}: unlabelled edge in {line!r}")
        if len(nodes) > 10:
            errors.append(f"{where}: {len(nodes)} nodes, max 10")
    elif kind == "sequenceDiagram":
        actors = set()
        for line in src[1:]:
            m = re.match(r"\s*(participant|actor)\s+(\S+)", line)
            if m:
                actors.add(m.group(2))
            if re.search(r"-[->x)]+[+-]?\s*\S+\s*$", line) and ":" not in line:
                errors.append(f"{where}: message without a label: {line.strip()!r}")
        if len(actors) > 8:
            errors.append(f"{where}: {len(actors)} participants, max 8")
    elif kind == "stateDiagram-v2":
        for line in src[1:]:
            if "-->" in line and ":" not in line:
                errors.append(f"{where}: unlabelled transition {line.strip()!r}")
    else:
        errors.append(f"{where}: unsupported diagram type {kind!r}")


def build() -> tuple[dict, list[str]]:
    errors: list[str] = []
    series = []
    for d in sorted(p for p in BLOG.iterdir() if p.is_dir()):
        m = SERIES_DIR.match(d.name)
        if not m:
            errors.append(f"{d.name}: folder must be named <yyyy-mm-dd>-<slug>")
            continue
        date, slug = m.groups()
        idx = d / "index.md"
        if not idx.exists():
            errors.append(f"{d.name}: missing index.md")
            continue
        pairs, body = split_frontmatter(idx.read_text(), f"{d.name}/index.md", errors)
        meta = check_keys(pairs, SERIES_KEYS, f"{d.name}/index.md", errors)
        check_body(body, f"{d.name}/index.md", errors, chapter=False)
        if meta.get("domain") not in DOMAINS:
            errors.append(f"{d.name}: domain must be one of {sorted(DOMAINS)}")
        if meta.get("format") not in FORMATS:
            errors.append(f"{d.name}: format must be one of {sorted(FORMATS)}")
        if not (isinstance(meta.get("tags"), list) and 3 <= len(meta["tags"]) <= 5):
            errors.append(f"{d.name}: tags must be a list of 3-5")
        if str(meta.get("date")) != date:
            errors.append(f"{d.name}: date {meta.get('date')} does not match folder")
        if meta.get("aiGenerated") is not True:
            errors.append(f"{d.name}: aiGenerated must be true")
        if not READ_TIME.match(str(meta.get("readTime", ""))):
            errors.append(f"{d.name}: readTime must look like '42 min'")

        chapters = []
        files = sorted(f for f in d.glob("*.md") if f.name != "index.md")
        for n, f in enumerate(files, 1):
            fm = CHAPTER_FILE.match(f.name)
            where = f"{d.name}/{f.name}"
            if not fm or int(fm.group(1)) != n:
                errors.append(f"{where}: chapter files must be 01-<slug>.md, 02-<slug>.md, ... in sequence")
                continue
            cpairs, cbody = split_frontmatter(f.read_text(), where, errors)
            cmeta = check_keys(cpairs, CHAPTER_KEYS, where, errors)
            words = check_body(cbody, where, errors, chapter=True)
            if cmeta.get("series") != slug:
                errors.append(f"{where}: series must be {slug!r}")
            if cmeta.get("order") != n:
                errors.append(f"{where}: order must be {n}")
            if cmeta.get("aiGenerated") is not True:
                errors.append(f"{where}: aiGenerated must be true")
            if not READ_TIME.match(str(cmeta.get("readTime", ""))):
                errors.append(f"{where}: readTime must look like '12 min'")
            if words < 2000:
                errors.append(f"{where}: {words} words of prose, target is 2,000-3,500")
            chapters.append({"file": f.stem, "title": cmeta.get("title"),
                             "readTime": cmeta.get("readTime"), "words": words})
        if meta.get("chapters") != len(chapters):
            errors.append(f"{d.name}: chapters: {meta.get('chapters')} but {len(chapters)} chapter files")
        if not 3 <= len(chapters) <= 5:
            errors.append(f"{d.name}: a series has 3-5 chapters")
        series.append({"dir": d.name, "slug": slug, **{k: meta.get(k) for k in SERIES_KEYS},
                       "chapterList": chapters})
    series.sort(key=lambda s: s["dir"], reverse=True)
    return {"series": series}, errors


def main() -> int:
    manifest, errors = build()
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    for s in manifest["series"]:
        words = sum(c["words"] for c in s["chapterList"])
        print(f"{s['dir']}: {len(s['chapterList'])} chapters, {words} words")
        for c in s["chapterList"]:
            print(f"  {c['file']}: {c['words']} words")
    if errors:
        print("\n".join(["", "Errors:"] + [f"  {e}" for e in errors]), file=sys.stderr)
        return 1
    if "--check" in sys.argv:
        if not MANIFEST.exists() or MANIFEST.read_text() != text:
            print("site/blog/manifest.json is stale: run python3 scripts/build-blog.py", file=sys.stderr)
            return 1
        print("ok")
        return 0
    MANIFEST.write_text(text)
    print(f"wrote {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
