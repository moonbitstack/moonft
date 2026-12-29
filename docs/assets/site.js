// moonft single-page broadsheet interactions.
// Theme is strictly binary (system prefers-color-scheme default, toggle for this visit).

const root = document.documentElement;
const themeBtn = document.getElementById("themeBtn");
const themeLabel = themeBtn ? themeBtn.querySelector("span") : null;
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
let themePicked = false;

function paintTheme() {
  const dark = root.dataset.theme === "dark";
  if (themeLabel) themeLabel.textContent = dark ? "Light" : "Dark";
  if (themeBtn) {
    themeBtn.setAttribute(
      "aria-label",
      dark ? "Switch to light theme" : "Switch to dark theme",
    );
    themeBtn.setAttribute("aria-pressed", dark ? "true" : "false");
  }
}

function setTheme(dark) {
  root.dataset.theme = dark ? "dark" : "light";
  paintTheme();
}

setTheme(darkQuery.matches);
if (themeBtn) {
  themeBtn.addEventListener("click", () => {
    themePicked = true;
    setTheme(root.dataset.theme !== "dark");
  });
}
if (darkQuery.addEventListener) {
  darkQuery.addEventListener("change", (event) => {
    if (!themePicked) setTheme(event.matches);
  });
}

// Live specimen scenarios; every transformation is computed by ../engine/moonft.js.
const SCENARIOS = {
  churn: {
    ages: [31, null, 44, 29, null],
    cities: ["berlin", "paris", "berlin", "lyon", "paris"],
    spends: [84.0, null, 120.0, 61.0, 98.0],
    churn: [0, 1, 0, 1, 0],
  },
  retention: {
    ages: [24, 38, null, 52, 41],
    cities: ["oslo", "tokyo", "oslo", "zurich", "tokyo"],
    spends: [42.0, 118.0, 76.0, null, 145.0],
    churn: [1, 0, 1, 0, 0],
  },
  skew: {
    ages: [22, 25, null, 68, 71],
    cities: ["milan", "milan", "lima", "milan", "lima"],
    spends: [19.0, 24.0, 310.0, null, 480.0],
    churn: [0, 0, 1, 1, 1],
  },
};

const state = {
  view: "raw",
  scenario: "churn",
  imputer: "mean",
  scaler: "standard",
  selector: "corr",
};

const thead = document.getElementById("thead");
const tbody = document.getElementById("tbody");
const note = document.getElementById("note");
const noteWrap = note ? note.closest(".spec-note") : null;
const shapeEl = document.getElementById("specShape");
const droppedEl = document.getElementById("specDropped");

let engine = null;
let engineTried = false;
let renderSeq = 0;

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatCell(value, header, view) {
  if (value === null || value === undefined) {
    return '<span class="gap" aria-label="missing value"></span>';
  }
  if (typeof value === "string") return escapeHtml(value);
  if (header === "churn") return String(Math.round(value));
  if (view === "scale" || view === "synth" || view === "select") {
    return (value >= 0 ? "" : "") + value.toFixed(2);
  }
  if (header === "age") return Number.isInteger(value) ? String(value) : value.toFixed(1);
  if (header === "city" && view === "encode") return value.toFixed(2);
  if (header === "spend") return value.toFixed(1);
  return value.toFixed(2);
}

function renderMessage(text, error) {
  if (thead) thead.innerHTML = "";
  if (!tbody) return;
  tbody.innerHTML =
    '<tr><td style="text-align:center;padding:24px 0;border-bottom:0">' +
    '<span class="mono" style="letter-spacing:.05em;white-space:normal">' +
    escapeHtml(text) +
    "</span></td></tr>";
  if (note) note.textContent = error ? "Engine error" : "Live MoonBit module";
  if (noteWrap) noteWrap.classList.toggle("error", Boolean(error));
  if (shapeEl) shapeEl.textContent = "";
  if (droppedEl) droppedEl.textContent = "";
}

function renderSpecimen() {
  if (!tbody) return;
  if (!engine) {
    renderMessage(
      engineTried
        ? "Live module not built in this preview · build src/examples/browser"
        : "Loading live specimen…",
      false,
    );
    return;
  }
  const base = SCENARIOS[state.scenario] || SCENARIOS.churn;
  const payload = JSON.stringify({
    ages: base.ages,
    cities: base.cities,
    spends: base.spends,
    churn: base.churn,
    imputer: state.imputer,
    scaler: state.scaler,
    selector: state.selector,
  });
  const seq = ++renderSeq;
  let data;
  try {
    data = JSON.parse(engine.moonft_specimen(payload, state.view));
  } catch (err) {
    renderMessage("Live engine error: " + String(err && err.message ? err.message : err), true);
    return;
  }
  if (seq !== renderSeq) return;
  if (data.error) {
    renderMessage(data.error, true);
    return;
  }
  if (noteWrap) noteWrap.classList.remove("error");

  const headers = data.headers || [];
  if (thead) {
    thead.innerHTML =
      "<tr><th>row</th>" +
      headers.map((h) => "<th>" + escapeHtml(h) + "</th>").join("") +
      "</tr>";
  }
  const highlights = data.highlights || [];
  tbody.innerHTML = (data.rows || [])
    .map((row, rIdx) => {
      const hls = highlights[rIdx] || [];
      return (
        "<tr><td>" +
        String(rIdx + 1).padStart(2, "0") +
        "</td>" +
        row
          .map((value, cIdx) => {
            const cls = hls[cIdx] ? ' class="hl"' : "";
            return "<td" + cls + ">" + formatCell(value, headers[cIdx], state.view) + "</td>";
          })
          .join("") +
        "</tr>"
      );
    })
    .join("");

  if (shapeEl && Array.isArray(data.shape) && data.shape.length === 2) {
    shapeEl.textContent = data.shape[0] + " × " + data.shape[1];
  }
  if (note) note.textContent = data.note || "";
  if (droppedEl) {
    const dropped = data.dropped || [];
    droppedEl.innerHTML = dropped.length
      ? "Dropped: <strong>" + dropped.map(escapeHtml).join(", ") + "</strong>"
      : "";
  }
}

async function loadSpecimenEngine() {
  engineTried = true;
  try {
    const mod = await import("../engine/moonft.js");
    if (mod && typeof mod.moonft_specimen === "function") engine = mod;
  } catch (_err) {
    engine = null;
  }
  renderSpecimen();
}

const stageTabs = Array.from(document.querySelectorAll(".stage-tabs button[data-view]"));
stageTabs.forEach((button) => {
  button.setAttribute("role", "tab");
  button.setAttribute("aria-selected", button.classList.contains("on") ? "true" : "false");
  button.addEventListener("click", () => {
    state.view = button.dataset.view || "raw";
    stageTabs.forEach((other) => {
      const active = other === button;
      other.classList.toggle("on", active);
      other.setAttribute("aria-selected", active ? "true" : "false");
    });
    renderSpecimen();
  });
});

function bindControlGroup(attr, key) {
  const buttons = Array.from(document.querySelectorAll("button[" + attr + "]"));
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state[key] = btn.getAttribute(attr);
      buttons.forEach((other) => other.classList.toggle("on", other === btn));
      renderSpecimen();
    });
  });
}

bindControlGroup("data-scenario", "scenario");
bindControlGroup("data-imputer", "imputer");
bindControlGroup("data-scaler", "scaler");
bindControlGroup("data-selector", "selector");

renderSpecimen();
if (tbody) loadSpecimenEngine();

// API reference live search + expand/collapse controls.
const apiSearch = document.getElementById("apiSearch");
const apiPkgs = Array.from(document.querySelectorAll(".api-pkg"));
const apiMatchCount = document.getElementById("apiMatchCount");
const apiExpandAll = document.getElementById("apiExpandAll");
const apiCollapseAll = document.getElementById("apiCollapseAll");

function applyApiFilter() {
  if (!apiSearch) return;
  const q = apiSearch.value.trim().toLowerCase();
  if (!q) {
    apiPkgs.forEach((pkg) => {
      pkg.hidden = false;
      pkg.querySelectorAll(".api-item").forEach((item) => {
        item.hidden = false;
      });
    });
    if (apiMatchCount) apiMatchCount.textContent = "Showing all";
    return;
  }
  let matched = 0;
  let visiblePkgs = 0;
  apiPkgs.forEach((pkg) => {
    const pkgHit = (pkg.dataset.pkgSearch || "").includes(q);
    let pkgMatches = 0;
    pkg.querySelectorAll(".api-item").forEach((item) => {
      const hit = pkgHit || (item.dataset.search || "").includes(q);
      item.hidden = !hit;
      if (hit) pkgMatches += 1;
    });
    pkg.hidden = pkgMatches === 0;
    if (pkgMatches > 0) {
      pkg.open = true;
      visiblePkgs += 1;
      matched += pkgMatches;
    }
  });
  if (apiMatchCount) {
    apiMatchCount.textContent = matched + " matches in " + visiblePkgs + " packages";
  }
}

if (apiSearch) apiSearch.addEventListener("input", applyApiFilter);
if (apiExpandAll) {
  apiExpandAll.addEventListener("click", () => {
    apiPkgs.forEach((pkg) => {
      if (!pkg.hidden) pkg.open = true;
    });
  });
}
if (apiCollapseAll) {
  apiCollapseAll.addEventListener("click", () => {
    apiPkgs.forEach((pkg) => {
      pkg.open = false;
    });
  });
}

// Scroll spy highlights the active anchor in the left-edge index rail.
const navLinks = Array.from(document.querySelectorAll(".rail-nav a"));
if (navLinks.length && "IntersectionObserver" in window) {
  const map = new Map();
  navLinks.forEach((link) => {
    const id = (link.getAttribute("href") || "").replace("#", "");
    const section = id ? document.getElementById(id) : null;
    if (section) map.set(section, link);
  });
  const spy = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        navLinks.forEach((link) => link.removeAttribute("aria-current"));
        const active = map.get(entry.target);
        if (active) active.setAttribute("aria-current", "page");
      });
    },
    { rootMargin: "-25% 0px -65% 0px", threshold: 0 },
  );
  map.forEach((_, section) => spy.observe(section));
}

// Block drag and scope Ctrl/Cmd+A cleanly to inputs or the focused <pre>.
document.addEventListener("dragstart", (event) => event.preventDefault());
document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
    const el = document.activeElement;
    const tag = (el && el.tagName ? el.tagName : "").toLowerCase();
    if (tag === "input" || tag === "textarea") return;
    const sel = window.getSelection();
    const anchor = sel && sel.anchorNode ? sel.anchorNode : null;
    const pre =
      anchor && anchor.nodeType === 1
        ? anchor.closest("pre")
        : anchor && anchor.parentElement
          ? anchor.parentElement.closest("pre")
          : null;
    event.preventDefault();
    if (pre && sel) {
      const range = document.createRange();
      range.selectNodeContents(pre);
      sel.removeAllRanges();
      sel.addRange(range);
    }
  }
});
