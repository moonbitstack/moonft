#!/usr/bin/env python3
"""Check the static moonft site against the house rules.

The site is plain English, binary light/dark and rendered from docs/ with one
shared stylesheet and script. This script verifies the invariants that are
easy to lose in a redesign: all pages exist, share the same signature, carry
repository links, keep the custom scrollbar inside its feature query, block
selection outside code and never bring back language switching or schedules.

Only the standard library is used; the script exits non-zero on any failure.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CSS_PATH = DOCS / "assets" / "site.css"
JS_PATH = DOCS / "assets" / "site.js"
LOGO_PATH = DOCS / "assets" / "logo.svg"
REPO = "https://github.com/moonbitstack/moonft"


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def strip_braced(text: str, header: str) -> tuple[str, str]:
    """Split out one `header { ... }` block by matching braces."""
    start = text.find(header)
    if start == -1:
        return text, ""
    brace = text.find("{", start)
    if brace == -1:
        return text, ""
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[:start] + text[i + 1 :], text[start : i + 1]
    return text, ""


def check_css(css: str, errors: list[str]) -> None:
    dark_rule = "html[data-theme=\"dark\"]"
    flat = css.replace(" ", "")
    for needle, label in (
        ("@supports selector(::-webkit-scrollbar)", "webkit scrollbar block"),
        ("@supports not selector(::-webkit-scrollbar)", "fallback scrollbar block"),
        ("font-variant-ligatures:no-contextual", "contextual-ligature switch"),
        ("@media (prefers-reduced-motion:reduce)", "reduced-motion block"),
        ("user-select:none", "selection block"),
        ("::-webkit-scrollbar", "custom scrollbar selectors"),
        (dark_rule, "dark theme selector"),
    ):
        if needle.replace(" ", "") not in flat:
            fail(errors, f"site.css: missing {label} ({needle})")

    rest, fallback = strip_braced(css, "@supports not selector(::-webkit-scrollbar)")
    if not fallback:
        fail(errors, "site.css: no @supports not selector(::-webkit-scrollbar) block")
    else:
        for prop in ("scrollbar-width", "scrollbar-color"):
            if prop not in fallback:
                fail(errors, f"site.css: fallback scrollbar block has no {prop}")
            if prop in rest:
                fail(errors, f"site.css: {prop} must appear only inside the fallback query")

    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        selector, body = match.group(1).strip(), match.group(2)
        if re.search(r"border-(left|top)\s*:", body) and re.search(
            r"border-radius\s*:\s*(?!0(?:[;\s}]|$))", body
        ):
            fail(errors, f"site.css: single-side border with radius in `{selector}`")

    if re.search(r"border-radius", css) and "border-left" in css:
        # Allowed only when the radius is not on the same rule; the rule scan above
        # already rejects the dangerous pairs, so this branch only records the fact.
        pass


def check_js(js: str, errors: list[str]) -> None:
    for needle, label in (
        ("prefers-color-scheme", "system colour-scheme detection"),
        ("aria-pressed", "theme button state"),
        ("dragstart", "drag-start interception"),
        ("ctrlKey", "select-all interception"),
        ("metaKey", "command-select interception"),
        ("preventDefault", "event interception"),
        ('"../engine/moonft.js"', "compiled engine import"),
    ):
        if needle not in js:
            fail(errors, f"site.js: missing {label}")
    for forbidden in ("localStorage", "sessionStorage", "resolvedOptions().timeZone"):
        if forbidden in js:
            fail(errors, f"site.js: unexpected persistence or clock reference `{forbidden}`")


def check_page(path: Path, css: str, errors: list[str], package_count: int) -> None:
    html = path.read_text(encoding="utf-8")
    name = path.relative_to(ROOT).as_posix()
    minified = re.sub(r"\s+", "", html)

    required = (
        ("<htmllang=\"en\">", "English language declaration"),
        ("name=\"viewport\"", "viewport meta"),
        ("<title>", "title"),
        ("name=\"description\"", "description meta"),
        ("class=\"site-header\"", "site header"),
        ("class=\"site-footer\"", "site footer"),
        ("assets/site.css", "shared stylesheet"),
        ("assets/site.js", "shared script"),
        ("rel=\"icon\"", "favicon"),
        ("prefers-color-scheme", "system theme bootstrap"),
        ("<html", "html element"),
    )
    for needle, label in required:
        probe = needle.replace(" ", "")
        if probe not in minified:
            fail(errors, f"{name}: missing {label}")

    head = html.split("</head>", 1)[0]
    body = html.split("<main", 1)[1] if "<main" in html else ""
    header = html.split("<header", 1)[1].split("</header>", 1)[0] if "<header" in html else ""
    footer = html.split("<footer", 1)[1].split("</footer>", 1)[0] if "<footer>" in html or "<footer " in html else ""
    if REPO not in header:
        fail(errors, f"{name}: header has no GitHub repository link")
    if REPO not in footer:
        fail(errors, f"{name}: footer has no GitHub repository link")
    favicon = re.search(r'<link[^>]+rel="icon"[^>]+href="([^"]+)"', head)
    if not favicon or not favicon.group(1).startswith("data:image/svg+xml,"):
        fail(errors, f"{name}: favicon is not an inline SVG data URI")
    elif "xmlns='" not in favicon.group(1):
        fail(errors, f"{name}: favicon data URI must carry xmlns with single quotes")

    for forbidden in ("scheduled", "timeZone", "Intl.DateTimeFormat", "lang-switch", "zh-CN", "中文"):
        if forbidden in html:
            fail(errors, f"{name}: forbidden language or schedule residue `{forbidden}`")
    if re.search(r"[一-龥]", html):
        fail(errors, f"{name}: contains CJK text on an English page")

    # Local assets referenced by src/href must exist.
    for value in re.findall(r'(?:src|href)="([^"]+)"', html):
        if value.startswith(("http://", "https://", "mailto:", "#", "data:")):
            continue
        target = (path.parent / value.split("#", 1)[0]).resolve()
        if not target.exists():
            fail(errors, f"{name}: local reference `{value}` does not exist")

    # Home page facts must track the source tree.
    if path.name == "index.html":
        if f">{package_count}<" not in html or "packages" not in html:
            fail(errors, f"{name}: package count does not match src ({package_count})")
        if "5" not in html or "stages" not in html:
            fail(errors, f"{name}: stage count missing")
        for asset in ("logo.svg", "site.css", "site.js"):
            if not (DOCS / "assets" / asset).exists():
                fail(errors, f"{name}: missing docs/assets/{asset}")
        if "<svg" not in header or "viewBox" not in header:
            fail(errors, f"{name}: header has no inline vector logo")
        if header.count("<rect") < 6 or footer.count("<rect") < 6:
            fail(errors, f"{name}: header and footer marks must keep the six stepped cells")
        if "M10 41" in html:
            fail(errors, f"{name}: retired ft monogram is still referenced")
        if "moonft_specimen" in html:
            fail(errors, f"{name}: demo data must live in the compiled engine, not the page")

    if "<h1" not in body:
        fail(errors, f"{name}: no h1 in main content")
    if re.search(r"border-left\s*:\s*1px\s+solid[^;\"]*;\s*[^\"}]*border-radius", html):
        fail(errors, f"{name}: inline single-side border with radius")


def main() -> int:
    errors: list[str] = []
    for required in (CSS_PATH, JS_PATH, LOGO_PATH, DOCS / "index.html"):
        if not required.exists():
            fail(errors, f"missing {required.relative_to(ROOT).as_posix()}")
    if errors:
        print("\n".join(errors))
        return 1

    css = CSS_PATH.read_text(encoding="utf-8")
    js = JS_PATH.read_text(encoding="utf-8")
    logo = LOGO_PATH.read_text(encoding="utf-8")
    if "<svg" not in logo or "xmlns=" not in logo:
        fail(errors, "docs/assets/logo.svg is not a standalone SVG with xmlns")
    if 'viewBox="0 0 48 48"' not in logo:
        fail(errors, "docs/assets/logo.svg must keep the 48x48 viewBox")
    if re.search(r'<rect[^>]*width="48"', logo):
        fail(errors, "docs/assets/logo.svg must not carry a full-bleed background rect")
    if logo.count("<rect") < 6:
        fail(errors, "docs/assets/logo.svg must keep the six stepped cells")
    if "#b1542f" not in logo:
        fail(errors, "docs/assets/logo.svg must keep the terracotta node")
    if "M10 41" in logo:
        fail(errors, "docs/assets/logo.svg still carries the retired ft monogram")

    check_css(css, errors)
    check_js(js, errors)

    packages = [
        p
        for p in (ROOT / "src").rglob("moon.pkg")
        if "examples" not in p.relative_to(ROOT / "src").parts
    ]
    pages = sorted(DOCS.glob("*.html"))
    for page in pages:
        check_page(page, css, errors, len(packages))

    if errors:
        print("\n".join(f"check_site: {e}" for e in errors))
        return 1
    print(f"check_site: ok ({len(pages)} page(s), broken hairlines, binary theme, English only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
