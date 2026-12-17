(() => {
  "use strict";

  const body = document.body;
  const cfg = {
    sessionId: body.dataset.sessionId || "",
    rowIdx: body.dataset.rowIdx !== "" ? Number(body.dataset.rowIdx) : null,
    smiles: body.dataset.smiles || "",
    routeIdx: body.dataset.routeIdx !== "" ? Number(body.dataset.routeIdx) : null,
    rank: body.dataset.rank !== "" ? Number(body.dataset.rank) : null,
  };

  let zoomPct = null; // null = Fit to viewport, number = explicit percentage (50..300)
  let naturalWidth = 0;

  const $ = (id) => document.getElementById(id);

  function show(el) {
    if (el) el.classList.remove("hidden");
  }

  function hide(el) {
    if (el) el.classList.add("hidden");
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatScoreValue(val) {
    if (val === null || val === undefined) return "-";
    if (typeof val === "boolean") return String(val);
    if (typeof val === "number") {
      return Number.isInteger(val) ? String(val) : val.toFixed(4);
    }
    if (typeof val === "object") return JSON.stringify(val);
    return String(val);
  }

  async function apiJson(url) {
    const resp = await fetch(url);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || `Request failed (${resp.status})`);
    }
    return data;
  }

  function switchPopoutTab(targetKey) {
    const tablist = $("popout-detail-tabs");
    if (!tablist) return;
    const buttons = Array.from(tablist.querySelectorAll("[data-popout-tab]"));
    for (const btn of buttons) {
      const key = btn.getAttribute("data-popout-tab");
      const active = key === targetKey;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
      const panel = $(`popout-panel-${key}`);
      if (panel) panel.classList.toggle("hidden", !active);
    }
  }

  function renderTable(container, payload, options = {}) {
    if (!payload || !payload.columns || payload.columns.length === 0 || !payload.rows || payload.rows.length === 0) {
      container.innerHTML = "<p class='muted'><em>No rows available.</em></p>";
      return;
    }
    const activeRouteIdx =
      options.activeRouteIdx !== undefined && options.activeRouteIdx !== null
        ? Number(options.activeRouteIdx)
        : null;
    const onRowClick = typeof options.onRowClick === "function" ? options.onRowClick : null;

    let html = "<table class='data-table'><thead><tr>";
    for (const col of payload.columns) {
      html += `<th>${escapeHtml(col)}</th>`;
    }
    html += "</tr></thead><tbody>";

    payload.rows.forEach((row, rowIndex) => {
      const classes = [];
      if (onRowClick) classes.push("clickable-row");
      if (activeRouteIdx !== null && row.route_idx !== undefined && Number(row.route_idx) === activeRouteIdx) {
        classes.push("active-route-row");
      }
      const clsAttr = classes.length > 0 ? ` class="${classes.join(" ")}"` : "";
      html += `<tr${clsAttr} data-row-index="${rowIndex}">`;
      for (const col of payload.columns) {
        const raw = row[col];
        let text = raw === null || raw === undefined ? "-" : String(raw);
        if (typeof raw === "number" && col.endsWith("%)")) {
          text = `${raw.toFixed(2)}%`;
        }
        html += `<td>${escapeHtml(text)}</td>`;
      }
      html += "</tr>";
    });
    html += "</tbody></table>";
    container.innerHTML = html;

    if (onRowClick) {
      container.querySelectorAll("tbody tr").forEach((tr) => {
        tr.addEventListener("click", () => {
          const idx = Number(tr.dataset.rowIndex);
          if (!Number.isNaN(idx) && payload.rows[idx]) {
            onRowClick(payload.rows[idx]);
          }
        });
      });
    }
  }

  function applyZoom() {
    const canvas = $("popout-canvas");
    const img = $("popout-route-image");
    const label = $("popout-zoom-label");
    if (!canvas || !img || !label) return;

    if (zoomPct === null) {
      canvas.classList.add("fit-mode");
      img.style.width = "";
      img.style.maxWidth = "100%";
      label.textContent = "Fit";
    } else {
      canvas.classList.remove("fit-mode");
      img.style.maxWidth = "none";
      const baseWidth = naturalWidth > 0 ? naturalWidth : (img.clientWidth || 800);
      img.style.width = `${Math.round((baseWidth * zoomPct) / 100)}px`;
      label.textContent = `${zoomPct}%`;
    }
  }

  function stepZoom(delta) {
    const current = zoomPct === null ? 100 : zoomPct;
    zoomPct = Math.max(50, Math.min(300, current + delta));
    applyZoom();
  }

  function syncUrlRouteIdx(routeIdx) {
    if (!window.history || !window.history.replaceState) return;
    const url = new URL(window.location.href);
    url.searchParams.set("route_idx", String(routeIdx));
    window.history.replaceState(null, "", url.toString());
  }

  async function loadPopoutRoute(routeIdxOverride = null) {
    if (!cfg.sessionId) {
      hide($("popout-loading"));
      $("popout-error").textContent = "Missing session_id in pop-out URL.";
      show($("popout-error"));
      return;
    }

    show($("popout-loading"));
    hide($("popout-error"));
    hide($("popout-not-found"));

    const params = new URLSearchParams();
    if (cfg.rowIdx !== null && !Number.isNaN(cfg.rowIdx)) {
      params.set("row_idx", String(cfg.rowIdx));
    } else if (cfg.smiles) {
      params.set("smiles", cfg.smiles);
    }
    const desiredRoute = routeIdxOverride !== null ? routeIdxOverride : cfg.routeIdx;
    if (desiredRoute !== null && !Number.isNaN(desiredRoute)) {
      params.set("route_idx", String(desiredRoute));
    }

    try {
      const data = await apiJson(
        `/api/sessions/${encodeURIComponent(cfg.sessionId)}/route?${params.toString()}`
      );
      hide($("popout-loading"));

      if (!data.found) {
        hide($("popout-diagram-shell"));
        $("popout-not-found").textContent =
          `Selected SMILES (${data.smiles || cfg.smiles}) was not found in the AiZynthFinder output directory.`;
        show($("popout-not-found"));
        return;
      }

      const effectiveRank =
        cfg.rank !== null && !Number.isNaN(cfg.rank)
          ? cfg.rank
          : (data.row_idx !== null && data.row_idx !== undefined ? data.row_idx + 1 : null);
      if (effectiveRank !== null) {
        $("popout-target-pill").textContent = `Rank #${effectiveRank}`;
        show($("popout-target-pill"));
      } else {
        $("popout-target-pill").textContent = "Manual SMILES";
        show($("popout-target-pill"));
      }

      if (data.source_file) {
        $("popout-source-file").textContent = data.source_file;
        show($("popout-source-file"));
      }

      const targetSmiles = data.matched_target || data.smiles || cfg.smiles;
      if (targetSmiles) {
        $("popout-smiles").textContent = targetSmiles;
        show($("popout-smiles-bar"));
        document.title = `Route: ${targetSmiles.slice(0, 40)} — AiZynthFinder Route Visualizer`;
      }

      const tables = data.tables || {};
      if (!data.has_trees || !data.active_route) {
        hide($("popout-diagram-shell"));
        $("popout-not-found").textContent =
          `No reaction trees stored for ${targetSmiles} (source: ${data.source_file}).`;
        show($("popout-not-found"));
        renderTable($("popout-table-target_summary"), tables.target_summary);
        renderTable($("popout-table-stored_routes"), tables.stored_routes);
        show($("popout-toggle-details"));
        show($("popout-details-drawer"));
        $("popout-toggle-details").setAttribute("aria-expanded", "true");
        return;
      }

      const active = data.active_route;
      cfg.routeIdx = data.route_idx;
      syncUrlRouteIdx(data.route_idx);

      let statusCls = "status-unsolved";
      let statusText = "UNSOLVED (0 STEPS)";
      if (active.status === "solved") {
        statusCls = "status-solved";
        statusText = "SOLVED";
      } else if (active.status === "partially solved") {
        statusCls = "status-partial";
        statusText = "PARTIALLY SOLVED";
      }
      const badge = $("popout-status-badge");
      badge.className = `status-badge ${statusCls}`;
      badge.textContent = statusText;
      show(badge);

      const vendorBadge = $("popout-vendor-badge");
      if (active.is_single_vendor) {
        vendorBadge.textContent = `Single-vendor: ${active.stocks_all_building_blocks.join(", ")}`;
        show(vendorBadge);
      } else {
        hide(vendorBadge);
      }

      const routeSel = $("popout-route-select");
      routeSel.innerHTML = "";
      for (const opt of data.route_options || []) {
        const el = document.createElement("option");
        el.value = String(opt.route_idx);
        el.textContent = opt.short_label || opt.label;
        el.title = opt.label;
        if (opt.route_idx === data.route_idx) el.selected = true;
        routeSel.appendChild(el);
      }
      show(routeSel);

      $("popout-download-png").href = `${active.image_url}&download=true`;
      show($("popout-download-png"));
      $("popout-download-svg").href = active.svg_url
        ? `${active.svg_url}&download=true`
        : "#";
      show($("popout-download-svg"));
      show($("popout-toggle-details"));

      const img = $("popout-route-image");
      img.onload = () => {
        naturalWidth = img.naturalWidth || 0;
        applyZoom();
      };
      img.src = active.svg_url || active.image_url;
      show($("popout-diagram-shell"));

      const scoresEntries = Object.entries(active.scores || {});
      if (scoresEntries.length > 0) {
        $("popout-scores-bar").innerHTML = scoresEntries
          .map(
            ([k, v]) =>
              `<span class="score-chip"><span class="score-chip-key">${escapeHtml(k)}:</span> <strong>${escapeHtml(formatScoreValue(v))}</strong></span>`
          )
          .join("");
        show($("popout-scores-bar"));
      } else {
        hide($("popout-scores-bar"));
      }

      $("popout-count-precursors").textContent = String(
        tables.precursors && tables.precursors.rows ? tables.precursors.rows.length : 0
      );
      $("popout-count-reactions").textContent = String(
        tables.reactions && tables.reactions.rows ? tables.reactions.rows.length : 0
      );
      $("popout-count-stored_routes").textContent = String(
        tables.stored_routes && tables.stored_routes.rows ? tables.stored_routes.rows.length : 0
      );

      renderTable($("popout-table-route_scores"), tables.route_scores);
      renderTable($("popout-table-target_summary"), tables.target_summary);
      renderTable($("popout-table-precursors"), tables.precursors);
      renderTable($("popout-table-reactions"), tables.reactions);
      renderTable($("popout-table-stored_routes"), tables.stored_routes, {
        activeRouteIdx: active.route_idx,
        onRowClick: (row) => {
          if (row.route_idx !== undefined && row.route_idx !== null) {
            loadPopoutRoute(Number(row.route_idx));
          }
        },
      });
    } catch (err) {
      hide($("popout-loading"));
      $("popout-error").textContent = err.message;
      show($("popout-error"));
    }
  }

  $("popout-route-select").addEventListener("change", () => {
    loadPopoutRoute(Number($("popout-route-select").value));
  });

  $("popout-zoom-in").addEventListener("click", () => stepZoom(25));
  $("popout-zoom-out").addEventListener("click", () => stepZoom(-25));
  $("popout-zoom-fit").addEventListener("click", () => {
    zoomPct = null;
    applyZoom();
  });

  $("popout-canvas").addEventListener(
    "wheel",
    (e) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        stepZoom(e.deltaY < 0 ? 25 : -25);
      }
    },
    { passive: false }
  );

  $("popout-toggle-details").addEventListener("click", () => {
    const drawer = $("popout-details-drawer");
    const btn = $("popout-toggle-details");
    const willOpen = drawer.classList.contains("hidden");
    drawer.classList.toggle("hidden", !willOpen);
    btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    btn.classList.toggle("btn-active-toggle", willOpen);
    btn.textContent = willOpen ? "Details ▴" : "Details ▾";
  });

  $("popout-detail-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-popout-tab]");
    if (!btn) return;
    switchPopoutTab(btn.getAttribute("data-popout-tab"));
  });

  loadPopoutRoute();
})();
