// FlowTwin client: rendering only. All data processing happens on the server.
(() => {
  "use strict";

  function renderCharts(root) {
    if (!window.Plotly) return;
    root.querySelectorAll(".plotly-chart:not([data-rendered])").forEach((el) => {
      const fig = JSON.parse(el.dataset.fig);
      el.dataset.rendered = "1";
      Plotly.newPlot(el, fig.data, fig.layout, { displayModeBar: false, responsive: true });
    });
  }

  function enablePanZoom(root) {
    if (!window.svgPanZoom) return;
    root.querySelectorAll(".process-map svg:not([data-pz])").forEach((svg) => {
      svg.dataset.pz = "1";
      svg.setAttribute("width", "100%");
      svg.setAttribute("height", "100%");
      svgPanZoom(svg, { controlIconsEnabled: true, fit: true, center: true, minZoom: 0.3, maxZoom: 8 });
    });
  }

  function hydrate(root) {
    renderCharts(root);
    enablePanZoom(root);
    if (window.lucide) lucide.createIcons();
  }

  function toast(message, kind = "error") {
    const box = document.createElement("div");
    const tone = { success: "border-green-200 bg-green-50 text-green-900", error: "border-red-200 bg-red-50 text-red-900" }[kind]
      || "border-slate-200 bg-white text-slate-800";
    box.className = `toast max-w-sm rounded-xl border px-4 py-3 text-sm shadow-lg ${tone}`;
    box.textContent = message;
    document.getElementById("toasts").appendChild(box);
    setTimeout(() => box.remove(), 5000);
  }

  // Tabs: aria-selected state + arrow-key navigation (WAI-ARIA tabs pattern).
  function selectTab(tab) {
    document.querySelectorAll('[role="tab"]').forEach((t) => {
      const on = t === tab;
      t.setAttribute("aria-selected", on);
      t.tabIndex = on ? 0 : -1;
    });
  }

  document.addEventListener("click", (e) => {
    const tab = e.target.closest('[role="tab"]');
    if (tab) selectTab(tab);
  });

  document.addEventListener("keydown", (e) => {
    const tab = e.target.closest('[role="tab"]');
    if (!tab || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    const tabs = [...document.querySelectorAll('[role="tab"]')];
    const i = tabs.indexOf(tab);
    const next = { ArrowLeft: tabs[(i - 1 + tabs.length) % tabs.length], ArrowRight: tabs[(i + 1) % tabs.length],
                   Home: tabs[0], End: tabs[tabs.length - 1] }[e.key];
    e.preventDefault();
    next.focus();
    next.click();
  });

  // Upload: drag & drop feedback, file name and progress bar.
  document.addEventListener("change", (e) => {
    if (e.target.id === "file") {
      const name = document.getElementById("file-name");
      if (name) name.textContent = e.target.files[0] ? e.target.files[0].name : "";
    }
  });
  ["dragenter", "dragover"].forEach((ev) => document.addEventListener(ev, (e) => {
    const zone = e.target.closest && e.target.closest("#dropzone");
    if (zone) { e.preventDefault(); zone.classList.add("border-teal-600", "bg-teal-50"); }
  }));
  ["dragleave", "drop"].forEach((ev) => document.addEventListener(ev, (e) => {
    const zone = e.target.closest && e.target.closest("#dropzone");
    if (!zone) return;
    zone.classList.remove("border-teal-600", "bg-teal-50");
    if (ev === "drop") {
      e.preventDefault();
      const input = document.getElementById("file");
      input.files = e.dataTransfer.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }));

  document.addEventListener("htmx:xhr:progress", (e) => {
    const bar = document.getElementById("upload-bar");
    if (bar && e.detail.lengthComputable) bar.style.width = `${(e.detail.loaded / e.detail.total) * 100}%`;
  });

  // Case timeline dialog opens when its body has been loaded.
  document.addEventListener("htmx:afterSwap", (e) => {
    if (e.target.id === "case-dialog-body") document.getElementById("case-dialog").showModal();
  });

  document.addEventListener("htmx:afterSettle", (e) => hydrate(e.target));
  document.addEventListener("toast", (e) => toast(e.detail.message, e.detail.kind));
  document.addEventListener("htmx:responseError", (e) => toast(e.detail.xhr.responseText || "Something went wrong. Please try again."));
  document.addEventListener("htmx:sendError", () => toast("Can't reach the server. Check your connection."));
  window.addEventListener("load", () => hydrate(document));

  // Sample buttons: show progress while the server loads the dataset.
  document.addEventListener("submit", (e) => {
    if (e.target.classList.contains("sample-form")) document.body.classList.add("loading");
  });
})();
