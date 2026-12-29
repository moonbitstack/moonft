#!/usr/bin/env python3
"""Generate the collapsible API reference inside docs/index.html.

Reads all 8 moonft packages from `src/**/pkg.generated.mbti`, pairs public
declarations with `///` doc comments from sibling `.mbt` source files, and
injects deterministic HTML between the `BEGIN GENERATED API` /
`END GENERATED API` markers in `docs/index.html`.

Standard library only. Running twice yields zero diff.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
INDEX = ROOT / "docs" / "index.html"
BEGIN_MARKER = "<!-- BEGIN GENERATED API -->"
END_MARKER = "<!-- END GENERATED API -->"

PACKAGES: list[tuple[str, str, str, str]] = [
    ("moonbitstack/moonft", "src", "Root re-export", "Matrix helpers, pipeline constructors and unified re-exports."),
    ("moonbitstack/moonft/spec", "src/spec", "Contracts", "FrameTransformer, FeaturePipeline, FramePipeline and helpers."),
    ("moonbitstack/moonft/impute", "src/impute", "01 · Impute", "Missing-value imputation, indicators and outlier capping."),
    ("moonbitstack/moonft/encode", "src/encode", "02 · Encode", "Categorical, target, WOE, hashing, similarity and text encoders."),
    ("moonbitstack/moonft/scale", "src/scale", "03 · Scale", "Scaling, power, quantile, discretization and cyclical features."),
    ("moonbitstack/moonft/synth", "src/synth", "04 · Synthesize", "Polynomial, symbolic, relational DFS and lag features."),
    ("moonbitstack/moonft/select", "src/select", "05 · Select", "Variance, correlation, statistical, PSI, RFE and Boruta selection."),
    ("moonbitstack/moonft/laws", "src/laws", "Formal laws", "Proved invariants checked with moon prove."),
]

# Strip parenthetical third-party library comparisons from rendered prose.
CLEAN_DOC_PATTERNS = [
    re.compile(r"\s*\(`?(?:skrub|optbinning|sklearn|scikit-learn|featuretools|feature-engine|pandas|numpy)`?[^)]*\)"),
    re.compile(r",?\s*matching\s+`sklearn\.[^`]+`"),
    re.compile(r"\s*`(?:sklearn|scikit-learn)`"),
]


def clean_doc(text: str) -> str:
    out = text.strip()
    for pat in CLEAN_DOC_PATTERNS:
        out = pat.sub("", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


def extract_docs(pkg_dir: Path) -> dict[str, str]:
    """Map public declaration names (`Foo`, `Foo::bar`, `fn_name`) to `///` docs."""
    docs: dict[str, str] = {}
    decl_re = re.compile(
        r"^pub(?:\([^)]*\))?\s+"
        r"(?:fn(?:\[[^\]]*\])?\s+([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)"
        r"|struct\s+([A-Za-z_][A-Za-z0-9_]*)"
        r"|enum\s+([A-Za-z_][A-Za-z0-9_]*)"
        r"|trait\s+([A-Za-z_][A-Za-z0-9_]*)"
        r"|suberror\s+([A-Za-z_][A-Za-z0-9_]*))"
    )
    for mbt in sorted(pkg_dir.glob("*.mbt")):
        if mbt.name.endswith(("_test.mbt", "_wbtest.mbt")):
            continue
        lines = mbt.read_text(encoding="utf-8").splitlines()
        buf: list[str] = []
        for raw in lines:
            stripped = raw.strip()
            if stripped.startswith("///|"):
                buf = []
                continue
            if stripped.startswith("///"):
                piece = stripped[3:].strip()
                if piece:
                    buf.append(piece)
                continue
            if stripped.startswith("#") or stripped == "":
                continue
            m = decl_re.match(stripped)
            if m and buf:
                name = next(g for g in m.groups() if g)
                doc = clean_doc(" ".join(buf))
                if doc and name not in docs:
                    docs[name] = doc
            buf = []
    return docs


def parse_mbti(path: Path, docs: dict[str, str]) -> dict[str, list[tuple[str, str, str]]]:
    """Parse values, types/methods, traits and aliases from pkg.generated.mbti."""
    sections: dict[str, list[tuple[str, str, str]]] = {
        "values": [],
        "errors": [],
        "types": [],
        "aliases": [],
        "traits": [],
    }
    section = ""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        s = line.strip()
        if s == "// Values":
            section = "values"
            i += 1
            continue
        if s == "// Errors":
            section = "errors"
            i += 1
            continue
        if s == "// Types and methods":
            section = "types"
            i += 1
            continue
        if s == "// Type aliases":
            section = "aliases"
            i += 1
            continue
        if s == "// Traits":
            section = "traits"
            i += 1
            continue
        if not s or s.startswith("//") or s.startswith("package ") or s.startswith("import {") or s == "}":
            i += 1
            continue
        if s.startswith("#derive"):
            i += 1
            continue
        if section == "values" and s.startswith("pub fn"):
            m = re.search(r"pub fn(?:\[[^\]]*\])?\s+([A-Za-z_][A-Za-z0-9_]*)", s)
            name = m.group(1) if m else s
            sections["values"].append((name, s, docs.get(name, "")))
            i += 1
            continue
        if section == "errors" and s.startswith("pub "):
            m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)", s[4:])
            name = m.group(1) if m else s
            sections["errors"].append((name, s, docs.get(name, "")))
            i += 1
            continue
        if section == "types":
            if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum)\s+[A-Za-z_]", s) or s.startswith("type "):
                block = [s]
                m = re.search(r"(?:struct|enum|type)\s+([A-Za-z_][A-Za-z0-9_]*)", s)
                name = m.group(1) if m else s
                if s.endswith("{"):
                    i += 1
                    while i < len(lines):
                        inner = lines[i].rstrip()
                        block.append(inner)
                        if inner.strip() == "}":
                            break
                        i += 1
                sections["types"].append((name, "\n".join(block), docs.get(name, "")))
                i += 1
                continue
            if s.startswith("pub fn"):
                m = re.search(r"pub fn(?:\[[^\]]*\])?\s+([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)", s)
                name = m.group(1) if m else s
                sections["types"].append((name, s, docs.get(name, "")))
                i += 1
                continue
            if s.startswith("pub impl"):
                m = re.search(r"for\s+([A-Za-z_][A-Za-z0-9_]*)", s)
                name = f"impl:{m.group(1)}" if m else "impl"
                sections["types"].append((name, s, ""))
                i += 1
                continue
        if section == "aliases" and s.startswith("pub using"):
            m = re.search(r"\{\s*(?:type|trait)\s+([A-Za-z_][A-Za-z0-9_]*)", s)
            name = m.group(1) if m else s
            sections["aliases"].append((name, s, ""))
            i += 1
            continue
        if section == "traits" and (s.startswith("pub(open) trait") or s.startswith("pub trait")):
            block = [s]
            m = re.search(r"trait\s+([A-Za-z_][A-Za-z0-9_]*)", s)
            name = m.group(1) if m else s
            if s.endswith("{"):
                i += 1
                while i < len(lines):
                    inner = lines[i].rstrip()
                    block.append(inner)
                    if inner.strip() == "}":
                        break
                    i += 1
            sections["traits"].append((name, "\n".join(block), docs.get(name, "")))
            i += 1
            continue
        i += 1
    return sections


def render_item(name: str, sig: str, doc: str, kind: str) -> str:
    search = html.escape(f"{name} {sig} {doc}".lower(), quote=True)
    sig_esc = html.escape(sig)
    kind_esc = html.escape(kind)
    doc_html = f'<p class="api-doc">{html.escape(doc)}</p>' if doc else ""
    if "\n" in sig:
        sig_html = f'<pre class="api-sig api-sig--block" data-lang="mbt" data-nocheck>{sig_esc}</pre>'
    else:
        sig_html = f'<code class="api-sig">{sig_esc}</code>'
    return (
        f'<div class="api-item" data-search="{search}" data-kind="{kind_esc}">'
        f'<div class="api-item-head"><span class="api-kind mono">{kind_esc}</span>{sig_html}</div>'
        f"{doc_html}"
        f"</div>"
    )


def render_package(pkg_name: str, rel_dir: str, tag: str, summary: str, idx: int) -> tuple[str, int]:
    pkg_dir = ROOT / rel_dir
    mbti = pkg_dir / "pkg.generated.mbti"
    if not mbti.exists():
        raise FileNotFoundError(f"missing {mbti}")
    docs = extract_docs(pkg_dir)
    secs = parse_mbti(mbti, docs)
    items: list[str] = []
    for name, sig, doc in secs["traits"]:
        items.append(render_item(name, sig, doc, "trait"))
    for name, sig, doc in secs["errors"]:
        items.append(render_item(name, sig, doc, "error"))
    for name, sig, doc in secs["values"]:
        items.append(render_item(name, sig, doc, "fn"))
    for name, sig, doc in secs["types"]:
        if name.startswith("impl:"):
            kind = "impl"
        elif "::" in name:
            kind = "method"
        elif sig.startswith(("pub(all) enum", "pub enum")):
            kind = "enum"
        else:
            kind = "type"
        items.append(render_item(name, sig, doc, kind))
    alias_items: list[str] = []
    for name, sig, doc in secs["aliases"]:
        kind = "trait alias" if "{trait " in sig else "type alias"
        alias_items.append(render_item(name, sig, doc, kind))

    decl_count = len(items) + len(alias_items)
    open_attr = " open" if pkg_name == "moonbitstack/moonft/spec" else ""
    body_parts = list(items)
    if alias_items:
        body_parts.append('<div class="api-alias-grid">\n' + "\n".join(alias_items) + "\n</div>")
    pkg_search = html.escape(f"{pkg_name} {tag} {summary}".lower(), quote=True)
    block = (
        f'<details class="api-pkg" data-pkg="{html.escape(pkg_name, quote=True)}" '
        f'data-pkg-search="{pkg_search}"{open_attr}>'
        f'<summary class="api-pkg-sum">'
        f'<span class="api-pkg-tag mono">{html.escape(tag)}</span>'
        f'<span class="api-pkg-name">{html.escape(pkg_name)}</span>'
        f'<span class="api-pkg-desc">{html.escape(summary)}</span>'
        f'<span class="api-pkg-count mono">{decl_count} decls</span>'
        f"</summary>"
        f'<div class="api-pkg-body">'
        + "\n".join(body_parts)
        + "</div></details>"
    )
    return block, decl_count


def generate() -> tuple[str, int, int]:
    blocks: list[str] = []
    total = 0
    for idx, (pkg_name, rel_dir, tag, summary) in enumerate(PACKAGES):
        block, count = render_package(pkg_name, rel_dir, tag, summary, idx)
        blocks.append(block)
        total += count
    inner = (
        f'<div class="api-summary mono">'
        f'<span><b>{len(PACKAGES)}</b> packages</span>'
        f'<span><b>{total}</b> public declarations</span>'
        f'<span id="apiMatchCount">Showing all</span>'
        f"</div>\n"
        f'<div class="api-accordion" id="apiAccordion">\n'
        + "\n".join(blocks)
        + "\n</div>"
    )
    return inner, len(PACKAGES), total


def main() -> int:
    text = INDEX.read_text(encoding="utf-8")
    if BEGIN_MARKER not in text or END_MARKER not in text:
        print(f"gen_api: missing {BEGIN_MARKER} / {END_MARKER} in docs/index.html", file=sys.stderr)
        return 1
    before, rest = text.split(BEGIN_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    inner, n_pkgs, n_decls = generate()
    updated = f"{before}{BEGIN_MARKER}\n{inner}\n{END_MARKER}{after}"
    INDEX.write_text(updated, encoding="utf-8", newline="\n")
    print(f"gen_api: wrote {n_pkgs} packages, {n_decls} declarations to docs/index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
