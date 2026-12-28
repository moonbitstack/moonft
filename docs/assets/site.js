// moonft docs — shared interactions for the static pages.
// Theme is binary: the page opens in the system colour scheme (light or dark)
// and the header toggle flips it for the current visit.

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

// The sample table is real input; every result cell below is returned by the
// compiled MoonBit engine in ../engine/moonft.js.
const SPECIMEN_INPUT = {
  ages: [31, null, 44, 29, null],
  cities: ["berlin", "paris", "berlin", "lyon", "paris"],
  spends: [84.0, null, 120.0, 61.0, 98.0],
  churn: [0, 1, 0, 1, 0],
};
const SPECIMEN_PAYLOAD = JSON.stringify(SPECIMEN_INPUT);
const tbody = document.getElementById("tbody");
const note = document.getElementById("note");
const noteWrap = note ? note.closest(".spec-note") : null;
let engine = null;
let engineTried = false;
let currentView = "raw";
let renderSeq = 0;

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function cellText(value, col, view) {
  if (value === null || value === undefined) {
    return '<span class="gap" aria-label="missing value"></span>';
  }
  if (typeof value === "string") return escapeHtml(value);
  if (view === "scale") return col === 3 ? String(Math.round(value)) : value.toFixed(2);
  if (col === 0) return Number.isInteger(value) ? String(value) : value.toFixed(1);
  if (col === 1) return view === "encode" ? value.toFixed(2) : escapeHtml(String(value));
  if (col === 2) return value.toFixed(1);
  return String(Math.round(value));
}

function isHighlighted(col, row, view) {
  if (view === "impute") {
    return (
      (col === 0 && SPECIMEN_INPUT.ages[row] === null) ||
      (col === 2 && SPECIMEN_INPUT.spends[row] === null)
    );
  }
  if (view === "encode") return col === 1;
  if (view === "scale") return col === 0 || col === 1 || col === 2;
  return false;
}

function renderMessage(text, error) {
  if (!tbody) return;
  tbody.innerHTML =
    '<tr><td colspan="5" style="text-align:center;padding:24px 0;border-bottom:0">' +
    '<span class="mono" style="letter-spacing:.05em;white-space:normal">' +
    escapeHtml(text) +
    "</span></td></tr>";
  if (note) note.textContent = error ? "Engine error" : "Live MoonBit module";
  if (noteWrap) noteWrap.classList.toggle("error", Boolean(error));
}

function renderSpecimen(view) {
  currentView = view;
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
  const seq = ++renderSeq;
  let data;
  try {
    data = JSON.parse(engine.moonft_specimen(SPECIMEN_PAYLOAD, view));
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
  tbody.innerHTML = data.rows
    .map(
      (row, rowIndex) =>
        "<tr>" +
        '<td class="dim">' +
        String(rowIndex + 1).padStart(2, "0") +
        "</td>" +
        row
          .map((value, col) => {
            const cls = isHighlighted(col, rowIndex, view) ? ' class="hl"' : "";
            return "<td" + cls + ">" + cellText(value, col, view) + "</td>";
          })
          .join("") +
        "</tr>",
    )
    .join("");
  if (note) note.textContent = data.note;
}

async function loadSpecimenEngine() {
  engineTried = true;
  try {
    const mod = await import("../engine/moonft.js");
    if (mod && typeof mod.moonft_specimen === "function") engine = mod;
  } catch (err) {
    engine = null;
  }
  renderSpecimen(currentView);
}

const tabs = Array.from(document.querySelectorAll(".specimen .tabs button"));
tabs.forEach((button) => {
  button.setAttribute("role", "tab");
  button.addEventListener("click", () => {
    tabs.forEach((other) => {
      const active = other === button;
      other.classList.toggle("on", active);
      other.setAttribute("aria-selected", active ? "true" : "false");
    });
    renderSpecimen(button.dataset.view || "raw");
  });
});
tabs.forEach((button) => {
  const active = button.classList.contains("on");
  button.setAttribute("aria-selected", active ? "true" : "false");
});
renderSpecimen("raw");
if (tbody) loadSpecimenEngine();

// Scroll spy keeps the current section underlined in the header.
const navLinks = Array.from(document.querySelectorAll(".mainnav a"));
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
    { rootMargin: "-35% 0px -55% 0px", threshold: 0 },
  );
  map.forEach((_, section) => spy.observe(section));
}

// Keep text non-selectable outside editable or code regions.
document.addEventListener("dragstart", (event) => event.preventDefault());
document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
    const el = document.activeElement;
    const tag = (el && el.tagName ? el.tagName : "").toLowerCase();
    if (tag !== "input" && tag !== "textarea") event.preventDefault();
  }
});
