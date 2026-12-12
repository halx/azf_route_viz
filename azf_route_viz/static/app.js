(() => {
  "use strict";

  const state = {
    sessionId: null,
    selectedRowIdx: null,
    selectedSmiles: null,
    page: 1,
    pageSize: 12,
    totalPages: 1,
    search: "",
    sortBy: "",
    sortDir: "asc",
  };

  const fsState = {
    mode: "csv",
    currentPath: "",
    parentPath: null,
    selectedPath: "",
  };

  const $ = (id) => document.getElementById(id);

  function show(el) {
    el.classList.remove("hidden");
  }

  function hide(el) {
    el.classList.add("hidden");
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

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = data.detail || `Request failed (${resp.status})`;
      const err = new Error(msg);
      err.status = resp.status;
      err.errorCode = data.error_code || "http_error";
      throw err;
    }
    return data;
  }

  function renderDataTable(container, payload, options = {}) {
    if (!payload || !payload.columns || payload.columns.length === 0) {
      container.innerHTML = "<p class='muted'><em>No rows available.</em></p>";
      return;
    }
    if (!payload.rows || payload.rows.length === 0) {
      container.innerHTML = "<p class='muted'><em>No rows available.</em></p>";
      return;
    }

    const highlightCols = new Set(options.highlightColumns || []);
    const topHighlightVal = options.topHighlightVal ?? 0;

    let html = "<table class='data-table'><thead><tr>";
    for (const col of payload.columns) {
      html += `<th>${escapeHtml(col)}</th>`;
    }
    html += "</tr></thead><tbody>";

    for (const row of payload.rows) {
      const rowAllBb = Number(row["All BBs (Solved)"] ?? 0);
      html += "<tr>";
      for (const col of payload.columns) {
        const raw = row[col];
        let text = raw === null || raw === undefined ? "-" : String(raw);
        if (typeof raw === "number" && col.endsWith("%)")) {
          text = `${raw.toFixed(2)}%`;
        }

        let cls = "";
        if (highlightCols.size > 0) {
          if (highlightCols.has(col) && rowAllBb > 0) {
            cls = rowAllBb === topHighlightVal ? "cell-highlight-top" : "cell-highlight";
          } else if (col === "Stock" && topHighlightVal > 0 && rowAllBb === topHighlightVal) {
            cls = "cell-highlight-top";
          }
        }
        html += `<td class="${cls}">${escapeHtml(text)}</td>`;
      }
      html += "</tr>";
    }
    html += "</tbody></table>";
    container.innerHTML = html;
  }

  async function suggestOutputDir(csvPath) {
    const trimmed = (csvPath || "").trim();
    if (!trimmed) {
      $("sibling-hint").textContent = "";
      return;
    }
    try {
      const data = await apiJson(
        `/api/fs/suggest-output-dir?csv_path=${encodeURIComponent(trimmed)}`
      );
      if (data.suggested_dir) {
        const dirInput = $("azf-dir");
        if (!dirInput.value.trim()) {
          dirInput.value = data.suggested_dir;
        }
        $("sibling-hint").textContent = `Detected sibling folder (${data.json_count} JSON files): ${data.suggested_dir}`;
      } else {
        $("sibling-hint").textContent = "";
      }
    } catch {
      $("sibling-hint").textContent = "";
    }
  }

  // ---- Dataset Loading ----
  $("load-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hide($("input-error"));
    hide($("input-status"));

    const csvPath = $("csv-path").value.trim();
    const azfDir = $("azf-dir").value.trim();
    const topN = Number($("top-n").value);

    const btn = $("load-dataset-btn");
    btn.disabled = true;
    btn.textContent = "Loading…";

    try {
      const session = await apiJson("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          csv_path: csvPath,
          azf_output_dir: azfDir,
          top_n: topN,
        }),
      });

      state.sessionId = session.session_id;
      state.page = 1;
      state.search = "";
      state.sortBy = "";
      state.sortDir = "asc";
      state.selectedRowIdx = 0;
      state.selectedSmiles = null;

      $("mol-search").value = "";
      $("mol-sort").value = "";
      $("manual-smiles-input").value = "";

      $("input-status").textContent = `Loaded top ${session.molecule_count} unique valid molecules from ${session.csv_name} (${session.batch_file_count} AiZynthFinder batch files found).`;
      show($("input-status"));

      $("session-badge").textContent = `${session.csv_name} · Top ${session.molecule_count} · ${session.batch_file_count} JSON files`;
      show($("session-badge"));

      show($("molecules-section"));
      show($("route-section"));
      show($("stats-section"));

      // Load molecules grid and kick off stats display immediately in parallel
      await Promise.all([
        loadMolecules(true),
        loadGlobalStats(),
      ]);
    } catch (err) {
      $("input-error").textContent = err.message;
      show($("input-error"));
    } finally {
      btn.disabled = false;
      btn.textContent = "Load Dataset";
    }
  });

  // ---- Molecules Grid ----
  async function loadMolecules(autoSelectFirst = false) {
    if (!state.sessionId) return;
    const params = new URLSearchParams({
      page: String(state.page),
      page_size: String(state.pageSize),
    });
    if (state.search) params.set("search", state.search);
    if (state.sortBy) {
      params.set("sort_by", state.sortBy);
      params.set("sort_dir", state.sortDir);
    }

    const data = await apiJson(`/api/sessions/${state.sessionId}/molecules?${params.toString()}`);
    state.page = data.page;
    state.totalPages = data.total_pages;

    $("pagination-info").textContent =
      `Showing page ${data.page} of ${data.total_pages} (${data.total_items} molecule(s))`;
    $("prev-page-btn").disabled = data.page <= 1;
    $("next-page-btn").disabled = data.page >= data.total_pages;

    const grid = $("molecules-grid");
    grid.innerHTML = "";

    if (!data.items || data.items.length === 0) {
      grid.innerHTML = "<p class='muted'><em>No molecules match the current filter.</em></p>";
      return;
    }

    if (autoSelectFirst && data.items.length > 0) {
      state.selectedRowIdx = data.items[0].row_idx;
      state.selectedSmiles = data.items[0].smiles;
    }

    for (const item of data.items) {
      const card = document.createElement("div");
      const isSelected = state.selectedRowIdx === item.row_idx;
      card.className = `mol-card${isSelected ? " selected" : ""}`;
      card.setAttribute("role", "radio");
      card.setAttribute("aria-checked", isSelected ? "true" : "false");

      const tooltipLines = Object.entries(item.tooltip || {}).map(
        ([k, v]) => `${k}: ${v}`
      );
      card.title = tooltipLines.join("\n");

      const fieldsHtml = Object.entries(item.fields || {})
        .map(
          ([k, v]) =>
            `<div class="mol-field-item"><span class="mol-field-key">${escapeHtml(k)}</span><span class="mol-field-val">${escapeHtml(v)}</span></div>`
        )
        .join("");

      card.innerHTML = `
        <div class="mol-card-header">
          <label class="mol-radio-label">
            <input type="radio" name="selected_mol" value="${item.row_idx}" ${isSelected ? "checked" : ""} />
            <span>Rank #${item.rank}</span>
          </label>
        </div>
        <div class="mol-svg-box">${item.svg || "<span class='muted'>No 2D depiction</span>"}</div>
        <div class="mol-fields">${fieldsHtml}</div>
      `;

      card.addEventListener("click", () => {
        selectMoleculeByRow(item.row_idx, item.smiles);
      });
      grid.appendChild(card);
    }

    if (autoSelectFirst && state.selectedRowIdx !== null) {
      await loadRoute({ rowIdx: state.selectedRowIdx });
    }
  }

  function updateCardSelectionHighlight() {
    const cards = $("molecules-grid").querySelectorAll(".mol-card");
    for (const card of cards) {
      const radio = card.querySelector("input[type='radio']");
      const rowIdx = radio ? Number(radio.value) : null;
      const active = rowIdx !== null && rowIdx === state.selectedRowIdx;
      card.classList.toggle("selected", active);
      card.setAttribute("aria-checked", active ? "true" : "false");
      if (radio) radio.checked = active;
    }
  }

  async function selectMoleculeByRow(rowIdx, smiles) {
    state.selectedRowIdx = rowIdx;
    state.selectedSmiles = smiles;
    updateCardSelectionHighlight();
    await loadRoute({ rowIdx });
  }

  let searchTimer = null;
  $("mol-search").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.search = $("mol-search").value.trim();
      state.page = 1;
      loadMolecules(false).catch((err) => {
        $("route-error").textContent = err.message;
        show($("route-error"));
      });
    }, 200);
  });

  $("mol-sort").addEventListener("change", () => {
    const val = $("mol-sort").value;
    if (!val) {
      state.sortBy = "";
      state.sortDir = "asc";
    } else {
      const [col, dir] = val.split(":");
      state.sortBy = col;
      state.sortDir = dir || "asc";
    }
    state.page = 1;
    loadMolecules(false);
  });

  $("mol-page-size").addEventListener("change", () => {
    state.pageSize = Number($("mol-page-size").value);
    state.page = 1;
    loadMolecules(false);
  });

  $("prev-page-btn").addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      loadMolecules(false);
    }
  });

  $("next-page-btn").addEventListener("click", () => {
    if (state.page < state.totalPages) {
      state.page += 1;
      loadMolecules(false);
    }
  });

  $("manual-smiles-btn").addEventListener("click", async () => {
    const smi = $("manual-smiles-input").value.trim();
    if (!smi || !state.sessionId) return;
    state.selectedRowIdx = null;
    state.selectedSmiles = smi;
    updateCardSelectionHighlight();
    await loadRoute({ smiles: smi });
  });

  // ---- Route Viewer ----
  async function loadRoute({ rowIdx = null, smiles = null, routeIdx = null }) {
    if (!state.sessionId) return;
    show($("route-loading"));
    hide($("route-error"));
    hide($("route-not-found"));
    hide($("route-content"));
    hide($("route-actions"));

    const params = new URLSearchParams();
    if (rowIdx !== null && rowIdx !== undefined) {
      params.set("row_idx", String(rowIdx));
    } else if (smiles) {
      params.set("smiles", smiles);
    }
    if (routeIdx !== null && routeIdx !== undefined) {
      params.set("route_idx", String(routeIdx));
    }

    try {
      const data = await apiJson(`/api/sessions/${state.sessionId}/route?${params.toString()}`);
      hide($("route-loading"));

      if (!data.found) {
        $("route-not-found").textContent =
          `Selected SMILES (${data.smiles}) was not found in the AiZynthFinder output directory.`;
        show($("route-not-found"));
        return;
      }

      if (!data.has_trees || !data.active_route) {
        $("route-not-found").textContent =
          `No reaction trees stored for ${data.matched_target} (source: ${data.source_file}).`;
        show($("route-not-found"));
        hide($("route-scores-bar"));
        populateRouteTables(data.tables || {});
        show($("route-content"));
        hide($("route-image").parentElement);
        return;
      }

      show($("route-image").parentElement);
      const active = data.active_route;

      // Populate route selector dropdown
      const routeSel = $("route-select");
      routeSel.innerHTML = "";
      for (const opt of data.route_options || []) {
        const el = document.createElement("option");
        el.value = String(opt.route_idx);
        el.textContent = opt.label;
        if (opt.route_idx === data.route_idx) el.selected = true;
        routeSel.appendChild(el);
      }
      routeSel.dataset.rowIdx = data.row_idx !== null ? String(data.row_idx) : "";
      routeSel.dataset.smiles = data.smiles || "";
      show($("route-actions"));

      $("download-route-btn").href = `${active.image_url}&download=true`;

      // Status & metadata badges
      let statusCls = "status-unsolved";
      let statusText = "UNSOLVED (0 STEPS)";
      if (active.status === "solved") {
        statusCls = "status-solved";
        statusText = "SOLVED";
      } else if (active.status === "partially solved") {
        statusCls = "status-partial";
        statusText = "PARTIALLY SOLVED";
      }

      const scoreText =
        active.state_score !== null ? active.state_score.toFixed(4) : "-";
      const availText =
        active.stock_availability !== null ? active.stock_availability.toFixed(4) : "-";
      const stockFrac =
        active.precursors_in_stock !== null && active.precursors_total !== null
          ? `${active.precursors_in_stock}/${active.precursors_total} precursors in stock`
          : "";
      const singleVendorHtml = active.is_single_vendor
        ? `<span class="vendor-badge">Single-vendor route: ${escapeHtml(active.stocks_all_building_blocks.join(", "))}</span>`
        : "";

      $("route-meta-bar").innerHTML = `
        <strong>Route #${active.route_idx}</strong>
        <span class="status-badge ${statusCls}">${statusText}</span>
        <span>state score: <strong>${scoreText}</strong></span>
        <span>stock availability: <strong>${availText}</strong></span>
        ${stockFrac ? `<span>${escapeHtml(stockFrac)}</span>` : ""}
        <span>source: <code>${escapeHtml(data.source_file)}</code></span>
        ${singleVendorHtml}
      `;

      const scoresEntries = Object.entries(active.scores || {});
      if (scoresEntries.length > 0) {
        $("route-scores-bar").innerHTML = scoresEntries
          .map(
            ([k, v]) =>
              `<span class="score-chip"><span class="score-chip-key">${escapeHtml(k)}:</span> <strong>${escapeHtml(formatScoreValue(v))}</strong></span>`
          )
          .join("");
        show($("route-scores-bar"));
      } else {
        $("route-scores-bar").innerHTML = "";
        hide($("route-scores-bar"));
      }

      $("route-image").src = active.image_url;
      populateRouteTables(data.tables || {});
      show($("route-content"));
    } catch (err) {
      hide($("route-loading"));
      $("route-error").textContent = err.message;
      show($("route-error"));
    }
  }

  function populateRouteTables(tables) {
    const tableIds = [
      "route_scores",
      "precursors",
      "reactions",
      "target_summary",
      "stored_routes",
      "json_schema",
    ];
    for (const key of tableIds) {
      const payload = tables[key];
      const countEl = $(`count-${key}`);
      if (countEl) {
        const n = payload && payload.rows ? payload.rows.length : 0;
        countEl.textContent = `${n} row(s)`;
      }
      const container = $(`table-${key}`);
      if (container) {
        renderDataTable(container, payload);
      }
    }
  }

  $("route-select").addEventListener("change", () => {
    const sel = $("route-select");
    const routeIdx = Number(sel.value);
    const rowIdx = sel.dataset.rowIdx !== "" ? Number(sel.dataset.rowIdx) : null;
    const smiles = sel.dataset.smiles || null;
    loadRoute({ rowIdx, smiles, routeIdx });
  });

  // ---- Global Statistics ----
  async function loadGlobalStats() {
    if (!state.sessionId) return;
    show($("stats-loading"));
    hide($("stats-error"));
    hide($("stats-content"));

    try {
      const data = await apiJson(`/api/sessions/${state.sessionId}/stats`);
      hide($("stats-loading"));

      $("stats-summary-pill").textContent =
        `${data.total_targets.toLocaleString()} targets (${data.solved_targets.toLocaleString()} solved, ${data.partially_solved_targets.toLocaleString()} partial, ${data.unsolved_targets.toLocaleString()} unsolved)`;

      const plots = data.plots || {};
      if (plots.global_url) {
        $("global-stats-plot").src = plots.global_url;
      }

      if (plots.resolution_url) {
        $("resolution-stats-plot").src = plots.resolution_url;
        show($("resolution-plot-card"));
      } else {
        hide($("resolution-plot-card"));
      }

      if (data.stock_highlight_html) {
        $("stock-highlight-banner").innerHTML = data.stock_highlight_html;
        show($("stock-highlight-banner"));
      } else {
        hide($("stock-highlight-banner"));
      }

      if (plots.stock_url) {
        $("stock-stats-plot").src = plots.stock_url;
        show($("stock-plot-card"));
      } else {
        hide($("stock-plot-card"));
      }

      const tables = data.tables || {};
      renderDataTable($("table-status_summary"), tables.status_summary);
      renderDataTable($("table-numeric_summary"), tables.numeric_summary);
      renderDataTable($("table-batch_summary"), tables.batch_summary);
      renderDataTable($("table-stock_usage"), tables.stock_usage, {
        highlightColumns: data.stock_highlight_columns || [],
        topHighlightVal: data.top_all_bbs_solved || 0,
      });
      renderDataTable($("table-vendor_coverage"), tables.vendor_coverage);

      show($("stats-content"));
    } catch (err) {
      hide($("stats-loading"));
      $("stats-error").textContent = err.message;
      show($("stats-error"));
    }
  }

  // ---- Filesystem Browser Modal ----
  async function openFsModal(mode) {
    fsState.mode = mode;
    const seedPath = mode === "csv" ? $("csv-path").value.trim() : $("azf-dir").value.trim();
    let initialDir = "";
    if (seedPath) {
      if (mode === "csv" && seedPath.toLowerCase().endsWith(".csv")) {
        const idx = seedPath.lastIndexOf("/");
        initialDir = idx > 0 ? seedPath.slice(0, idx) : "/";
      } else {
        initialDir = seedPath;
      }
    }
    fsState.selectedPath = seedPath;
    $("fs-modal-title").textContent =
      mode === "csv"
        ? "Select REINVENT Stage CSV (*.csv)"
        : "Select AiZynthFinder JSON Output Directory";
    show($("fs-modal"));
    await loadFsDirectory(initialDir);
  }

  async function loadFsDirectory(dirPath) {
    hide($("fs-error"));
    try {
      const params = new URLSearchParams({ mode: fsState.mode });
      if (dirPath) params.set("path", dirPath);
      const data = await apiJson(`/api/fs/list?${params.toString()}`);

      fsState.currentPath = data.current_path;
      fsState.parentPath = data.parent_path;
      $("fs-current-path").textContent = data.current_path;
      $("fs-up-btn").disabled = !data.parent_path;

      if (fsState.mode === "dir") {
        fsState.selectedPath = data.current_path;
      }
      updateFsPreview();

      const container = $("fs-entries");
      container.innerHTML = "";
      for (const entry of data.entries || []) {
        const row = document.createElement("div");
        row.className = "fs-entry";
        if (entry.path === fsState.selectedPath) {
          row.classList.add("active");
        }
        if (entry.type === "dir") {
          const badge =
            entry.json_count > 0
              ? `<span class="muted">${entry.json_count} JSON files</span>`
              : "<span class='muted'>dir</span>";
          row.innerHTML = `<span>📁 ${escapeHtml(entry.name)}</span>${badge}`;
          row.addEventListener("click", () => {
            if (fsState.mode === "dir") {
              fsState.selectedPath = entry.path;
              updateFsPreview();
            }
            loadFsDirectory(entry.path);
          });
        } else {
          row.innerHTML = `<span>📄 ${escapeHtml(entry.name)}</span><span class="muted">${(entry.size_bytes / 1024).toFixed(1)} KB</span>`;
          row.addEventListener("click", () => {
            fsState.selectedPath = entry.path;
            for (const el of container.querySelectorAll(".fs-entry")) {
              el.classList.remove("active");
            }
            row.classList.add("active");
            updateFsPreview();
          });
          row.addEventListener("dblclick", () => {
            fsState.selectedPath = entry.path;
            confirmFsSelection();
          });
        }
        container.appendChild(row);
      }
    } catch (err) {
      $("fs-error").textContent = err.message;
      show($("fs-error"));
    }
  }

  function updateFsPreview() {
    if (fsState.mode === "dir") {
      $("fs-selection-preview").textContent = `Directory: ${fsState.selectedPath || fsState.currentPath}`;
      $("fs-choose-btn").disabled = false;
    } else {
      const ok = fsState.selectedPath && fsState.selectedPath.toLowerCase().endsWith(".csv");
      $("fs-selection-preview").textContent = ok
        ? `File: ${fsState.selectedPath}`
        : "Click a .csv file to select";
      $("fs-choose-btn").disabled = !ok;
    }
  }

  function confirmFsSelection() {
    if (fsState.mode === "csv") {
      if (!fsState.selectedPath) return;
      $("csv-path").value = fsState.selectedPath;
      hide($("fs-modal"));
      suggestOutputDir(fsState.selectedPath);
    } else {
      $("azf-dir").value = fsState.selectedPath || fsState.currentPath;
      hide($("fs-modal"));
    }
  }

  $("browse-csv-btn").addEventListener("click", () => openFsModal("csv"));
  $("browse-dir-btn").addEventListener("click", () => openFsModal("dir"));
  $("fs-up-btn").addEventListener("click", () => {
    if (fsState.parentPath) loadFsDirectory(fsState.parentPath);
  });
  $("fs-choose-btn").addEventListener("click", confirmFsSelection);
  $("fs-cancel-btn").addEventListener("click", () => hide($("fs-modal")));
  $("fs-close-btn").addEventListener("click", () => hide($("fs-modal")));
  $("fs-modal-backdrop").addEventListener("click", () => hide($("fs-modal")));
  $("csv-path").addEventListener("blur", () => suggestOutputDir($("csv-path").value));
})();
