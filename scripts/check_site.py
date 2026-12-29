#!/usr/bin/env python3
"""Check the single-page moonft broadsheet site against the house rules.

Verifies: single docs/index.html page only, English only, binary Day/Night
theme, preserved six-cell stepped logo with terracotta node, left-edge sticky
vertical index rail collapsing to a visible mobile strip (never display: none),
custom scrollbar query placement, selection/drag guards, zero rounded elements
with single-side borders, zero competitor names, and generated API markers.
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
FORBIDDEN_PROSE = (
    "scikit-learn",
    "sklearn",
    "skrub",
    "optbinning",
    "featuretools",
    "feature-engine",
    "verify_ft_ref",
    "check_site",
    "check_snippets",
    "scheduled",
    "timeZone",
    "Intl.DateTimeFormat",
    "lang-switch",
    "zh-CN",
    "中文",
)


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def strip_braced(text: str, header: str) -> tuple[str, str]:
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
    flat = css.replace(" ", "")
    for needle, label in (
        ("@supports selector(::-webkit-scrollbar)", "webkit scrollbar block"),
        ("@supports not selector(::-webkit-scrollbar)", "fallback scrollbar block"),
        ("font-variant-ligatures:no-contextual", "contextual-ligature switch"),
        ("@media (prefers-reduced-motion:reduce)", "reduced-motion block"),
        ("user-select:none", "selection block"),
        ("::-webkit-scrollbar", "custom scrollbar selectors"),
        ('html[data-theme="dark"]', "dark theme selector"),
        (".site-rail", "left-edge vertical index rail"),
        ("#faf6ee", "rag cotton paper Day background"),
        ("#12110e", "rag cotton paper Night background"),
        ("#b1542f", "terracotta accent"),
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

    if re.search(r"\.rail-nav\s*\{[^}]*display\s*:\s*none", css):
        fail(errors, "site.css: .rail-nav must never be hidden with display: none")
    if re.search(r"\.mainnav\s*\{[^}]*display\s*:\s*none", css):
        fail(errors, "site.css: navigation must never be hidden with display: none")

    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        selector, body = match.group(1).strip(), match.group(2)
        if re.search(r"border-(left|top|right|bottom)\s*:", body) and re.search(
            r"border-radius\s*:\s*(?!0(?:[;\s}]|$))", body
        ):
            fail(errors, f"site.css: single-side border with radius in `{selector}`")


def check_js(js: str, errors: list[str]) -> None:
    for needle, label in (
        ("prefers-color-scheme", "system colour-scheme detection"),
        ("aria-pressed", "theme button state"),
        ("dragstart", "drag-start interception"),
        ("ctrlKey", "select-all interception"),
        ("metaKey", "command-select interception"),
        ("preventDefault", "event interception"),
        ('"../engine/moonft.js"', "compiled engine import"),
        ("apiSearch", "API search filter"),
    ):
        if needle not in js:
            fail(errors, f"site.js: missing {label}")
    for forbidden in ("localStorage", "sessionStorage", "resolvedOptions().timeZone"):
        if forbidden in js:
            fail(errors, f"site.js: unexpected persistence or clock reference `{forbidden}`")


def check_page(path: Path, errors: list[str], package_count: int) -> None:
    html = path.read_text(encoding="utf-8")
    name = path.relative_to(ROOT).as_posix()
    minified = re.sub(r"\s+", "", html)

    for needle, label in (
        ('<htmllang="en">', "English language declaration"),
        ('name="viewport"', "viewport meta"),
        ("<title>", "title"),
        ('name="description"', "description meta"),
        ('class="site-rail"', "left-edge sticky vertical index rail"),
        ('class="site-footer"', "site footer"),
        ("assets/site.css", "shared stylesheet"),
        ("assets/site.js", "shared script"),
        ('rel="icon"', "favicon"),
        ("prefers-color-scheme", "system theme bootstrap"),
        ("<!-- BEGIN GENERATED API -->", "generated API begin marker"),
        ("<!-- END GENERATED API -->", "generated API end marker"),
        ('id="apiSearch"', "API search input"),
    ):
        if needle.replace(" ", "") not in minified:
            fail(errors, f"{name}: missing {label}")

    head = html.split("</head>", 1)[0]
    body = html.split("<main", 1)[1] if "<main" in html else ""
    rail = html.split("<aside", 1)[1].split("</aside>", 1)[0] if "<aside" in html else ""
    footer = html.split("<footer", 1)[1].split("</footer>", 1)[0] if "<footer" in html else ""

    if REPO not in rail:
        fail(errors, f"{name}: rail has no GitHub repository link")
    if REPO not in footer:
        fail(errors, f"{name}: footer has no GitHub repository link")
    for anchor in ("#specimen", "#overview", "#stages", "#quickstart", "#reference"):
        if f'href="{anchor}"' not in rail:
            fail(errors, f"{name}: rail missing anchor {anchor}")
    for view in ("raw", "impute", "encode", "scale", "synth", "select"):
        if f'data-view="{view}"' not in body:
            fail(errors, f"{name}: specimen missing stage button `{view}`")

    favicon = re.search(r'<link[^>]+rel="icon"[^>]+href="([^"]+)"', head)
    if not favicon or not favicon.group(1).startswith("data:image/svg+xml,"):
        fail(errors, f"{name}: favicon is not an inline SVG data URI")
    elif "xmlns='" not in favicon.group(1):
        fail(errors, f"{name}: favicon data URI must carry xmlns with single quotes")

    for forbidden in FORBIDDEN_PROSE:
        if forbidden in html:
            fail(errors, f"{name}: forbidden term `{forbidden}`")
    if re.search(r"[一-龥]", html):
        fail(errors, f"{name}: contains CJK text on an English page")

    if f">{package_count}<" not in html or "packages" not in html:
        fail(errors, f"{name}: package count does not match src ({package_count})")
    if rail.count("<rect") < 6 or footer.count("<rect") < 6:
        fail(errors, f"{name}: rail and footer marks must keep the six stepped cells")
    if "moonft_specimen" in html:
        fail(errors, f"{name}: demo data must live in the compiled engine, not the page")
    if "opacity:0" in minified or "opacity: 0" in html:
        fail(errors, f"{name}: must not hide sections with initial opacity: 0")
    if "<h1" not in body:
        fail(errors, f"{name}: no h1 in main content")
    if html.count('<details class="api-pkg"') < package_count:
        fail(errors, f"{name}: generated API accordion must include all {package_count} packages")

    for value in re.findall(r'(?:src|href)="([^"]+)"', html):
        if value.startswith(("http://", "https://", "mailto:", "#", "data:")):
            continue
        target = (path.parent / value.split("#", 1)[0]).resolve()
        if not target.exists():
            fail(errors, f"{name}: local reference `{value}` does not exist")


def main() -> int:
    errors: list[str] = []
    for required in (CSS_PATH, JS_PATH, LOGO_PATH, DOCS / "index.html"):
        if not required.exists():
            fail(errors, f"missing {required.relative_to(ROOT).as_posix()}")
    if errors:
        print("\n".join(errors))
        return 1

    pages = sorted(DOCS.glob("*.html"))
    if [p.name for p in pages] != ["index.html"]:
        fail(errors, f"docs/ must be single-page index.html only, found {[p.name for p in pages]}")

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

    check_css(css, errors)
    check_js(js, errors)

    packages = [
        p
        for p in (ROOT / "src").rglob("moon.pkg")
        if "examples" not in p.relative_to(ROOT / "src").parts
    ]
    for page in pages:
        check_page(page, errors, len(packages))

    if errors:
        print("\n".join(f"check_site: {e}" for e in errors))
        return 1
    print(f"check_site: ok (single-page broadsheet, {len(packages)} packages, vertical rail, binary theme, English only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
