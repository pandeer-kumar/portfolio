#!/usr/bin/env python3
"""Validate the blog posts under site/blog/ and write site/blog/manifest.json.

Each post is one page: a folder site/blog/<yyyy-mm-dd>-<slug>/ holding a single
index.md (frontmatter, then the whole article). The pages in site/blog/ read
manifest.json to list posts, so run this after adding or editing a post:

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

POST_KEYS = ["title", "hook", "domain", "format", "tags", "readTime", "date", "aiGenerated"]
MIN_WORDS = 4000
MIN_DIAGRAMS = 5
WORDS_PER_MIN = 230
DOMAINS = {
    "Model architecture", "Training and post-training", "Reasoning and test-time compute",
    "Inference and serving", "Agents and harnesses", "Retrieval and knowledge",
    "Evaluation and benchmarks", "Security and guardrails", "Alignment and interpretability",
    "Multimodal", "AI infrastructure", "Production case studies",
}
FORMATS = {"deep-dive", "paper", "case-study", "build", "landscape", "benchmark"}
REQUIRED_SECTIONS = ["Trade-offs and limitations", "Common misconceptions or mistakes", "Sources"]
POST_DIR = re.compile(r"^(\d{4}-\d{2}-\d{2})-([a-z0-9]+(?:-[a-z0-9]+)*)$")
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


def check_body(body: str, where: str, errors: list[str]) -> tuple[int, int, list[str]]:
    lines = body.splitlines()
    blocks, i, fence, headings = 0, 0, False, []
    while i < len(lines):
        line = lines[i]
        if line.strip() == "```mermaid":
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
        elif line.startswith("```"):
            fence = not fence
        elif not fence and line.startswith("## "):
            headings.append(line[3:].strip())
        elif not fence and line.startswith("# "):
            errors.append(f"{where}:{i + 1}: no '# ' headings in the body; the title comes from frontmatter")
        i += 1
    if headings[-3:] != REQUIRED_SECTIONS:
        errors.append(f"{where}: must end with sections {REQUIRED_SECTIONS}, ends with {headings[-3:]}")
    # Words outside code blocks.
    prose = re.sub(r"```.*?```", "", body, flags=re.S)
    return len(re.findall(r"\b\w[\w'-]*\b", prose)), blocks, headings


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
    posts = []
    for d in sorted(p for p in BLOG.iterdir() if p.is_dir()):
        m = POST_DIR.match(d.name)
        if not m:
            errors.append(f"{d.name}: folder must be named <yyyy-mm-dd>-<slug>")
            continue
        date, slug = m.groups()
        idx = d / "index.md"
        if not idx.exists():
            errors.append(f"{d.name}: missing index.md")
            continue
        extra = sorted(f.name for f in d.glob("*.md") if f.name != "index.md")
        if extra:
            errors.append(f"{d.name}: a post is one page; move {extra} into index.md")
        where = f"{d.name}/index.md"
        pairs, body = split_frontmatter(idx.read_text(), where, errors)
        meta = check_keys(pairs, POST_KEYS, where, errors)
        words, diagrams, sections = check_body(body, where, errors)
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
        rt = str(meta.get("readTime", ""))
        want = max(1, round(words / WORDS_PER_MIN))
        if not READ_TIME.match(rt):
            errors.append(f"{d.name}: readTime must look like '42 min'")
        elif abs(int(rt.split()[0]) - want) > 2:
            errors.append(f"{d.name}: readTime {rt!r} but {words} words is about {want} min")
        if words < MIN_WORDS:
            errors.append(f"{d.name}: {words} words of prose, target is {MIN_WORDS:,}-9,000")
        if diagrams < MIN_DIAGRAMS:
            errors.append(f"{d.name}: needs at least {MIN_DIAGRAMS} mermaid diagrams, has {diagrams}")
        posts.append({"dir": d.name, "slug": slug, **{k: meta.get(k) for k in POST_KEYS},
                      "words": words, "sections": sections})
    posts.sort(key=lambda p: p["dir"], reverse=True)
    return {"posts": posts}, errors


def main() -> int:
    manifest, errors = build()
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    for p in manifest["posts"]:
        print(f"{p['dir']}: {p['words']} words, about {round(p['words'] / WORDS_PER_MIN)} min, {len(p['sections'])} sections")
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
