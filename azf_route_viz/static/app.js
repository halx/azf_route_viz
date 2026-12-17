(() => {
  "use strict";

  const state = {
    sessionId: null,
    hasCsv: true,
    sourceFiles: [],
    selectedRowIdx: null,
    selectedRank: null,
    selectedSmiles: null,
    activeRouteIdx: null,
    page: 1,
    pageSize: 12,
    totalPages: 1,
    search: "",
    statusFilter: "",
    sourceFileFilter: "",
    sortBy: "",
    sortDir: "asc",
    wideRoute: false,
    autoSwitchedToScores: false,
  };

  const fsState = {
    mode: "csv",
    currentPath: "",
    parentPath: null,
    selectedPath: "",
  };

  const REACTION_HEADER_HELP = {
    step: "1-based index of this reaction step in the route (depth-first order from the target molecule).",
    depth: "Retrosynthetic distance from the target molecule (1 = final synthetic step producing the target).",
    classification: "Reaction class code and name assigned to this step (e.g., NameRxn classification), when available.",
    policy_name: "Name of the AiZynthFinder expansion policy model that proposed this disconnection (e.g., uspto).",
    policy_probability: "Probability (0–1, rounded to 4 decimals) assigned by the expansion policy model to applying this reaction template to the product.",
    policy_probability_rank: "0-based rank of this template among the expansion policy's candidate predictions for the product (0 = highest probability).",
    library_occurence: "Number of reaction examples in the training/template library matching this template (higher = more precedented).",
    template_code: "Unique row identifier of this reaction template in AiZynthFinder's template library file.",
    template: "Retrosynthetic reaction SMARTS template applied to disconnect the product into reactants.",
    product_smiles: "SMILES of the product molecule disconnected at this retrosynthetic step.",
    reactants_smiles: "Dot-separated SMILES of the precursor/reactant molecules produced by this step.",
  };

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

  function syncPathInputDisplay(inputEl) {
    if (!inputEl) return;
    inputEl.title = inputEl.value || "";
    if (document.activeElement !== inputEl) {
      requestAnimationFrame(() => {
        if (document.activeElement !== inputEl) {
          inputEl.scrollLeft = inputEl.scrollWidth;
        }
      });
    }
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

  // ---- Generic Browser Tab Group Controller ----
  function switchTabGroup(tablistId, dataAttr, panelPrefix, targetKey) {
    const tablist = $(tablistId);
    if (!tablist) return;
    const buttons = Array.from(tablist.querySelectorAll(`[${dataAttr}]`));
    for (const btn of buttons) {
      const key = btn.getAttribute(dataAttr);
      const isActive = key === targetKey;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
      const panel = $(`${panelPrefix}${key}`);
      if (panel) {
        panel.classList.toggle("hidden", !isActive);
      }
    }
  }

  function initTabGroup(tablistId, dataAttr, panelPrefix) {
    const tablist = $(tablistId);
    if (!tablist) return;
    const getEnabledButtons = () =>
      Array.from(tablist.querySelectorAll(`[${dataAttr}]`)).filter(
        (btn) => !btn.disabled
      );

    tablist.addEventListener("click", (e) => {
      const btn = e.target.closest(`[${dataAttr}]`);
      if (!btn || btn.disabled) return;
      const key = btn.getAttribute(dataAttr);
      if (key) {
        switchTabGroup(tablistId, dataAttr, panelPrefix, key);
      }
    });

    tablist.addEventListener("keydown", (e) => {
      const currentBtn = e.target.closest(`[${dataAttr}]`);
      if (!currentBtn) return;
      const enabled = getEnabledButtons();
      if (enabled.length === 0) return;
      const idx = enabled.indexOf(currentBtn);
      if (idx === -1) return;

      let nextIdx = null;
      if (e.key === "ArrowRight") {
        nextIdx = (idx + 1) % enabled.length;
      } else if (e.key === "ArrowLeft") {
        nextIdx = (idx - 1 + enabled.length) % enabled.length;
      } else if (e.key === "Home") {
        nextIdx = 0;
      } else if (e.key === "End") {
        nextIdx = enabled.length - 1;
      }

      if (nextIdx !== null) {
        e.preventDefault();
        const nextBtn = enabled[nextIdx];
        const key = nextBtn.getAttribute(dataAttr);
        if (key) {
          switchTabGroup(tablistId, dataAttr, panelPrefix, key);
          nextBtn.focus();
        }
      }
    });
  }

  function showColHelpPopover(triggerEl) {
    const col = triggerEl.dataset.helpCol;
    const helpText = triggerEl.dataset.helpText;
    if (!col || !helpText) return;
    const popover = $("col-help-popover");
    if (!popover) return;

    popover.innerHTML = `<span class="col-help-popover-title">${escapeHtml(col)}</span><span>${escapeHtml(helpText)}</span>`;
    popover.classList.remove("hidden");
    popover.setAttribute("aria-hidden", "false");

    const triggerRect = triggerEl.getBoundingClientRect();
    const popRect = popover.getBoundingClientRect();
    const pad = 8;

    const maxLeft = Math.max(pad, window.innerWidth - popRect.width - pad);
    const left = Math.min(
      Math.max(pad, triggerRect.left + triggerRect.width / 2 - popRect.width / 2),
      maxLeft
    );

    let top = triggerRect.top - popRect.height - pad;
    if (top < pad) {
      top = Math.min(
        triggerRect.bottom + pad,
        Math.max(pad, window.innerHeight - popRect.height - pad)
      );
    }

    popover.style.left = `${Math.round(left)}px`;
    popover.style.top = `${Math.round(top)}px`;
  }

  function hideColHelpPopover() {
    const popover = $("col-help-popover");
    if (!popover) return;
    popover.classList.add("hidden");
    popover.setAttribute("aria-hidden", "true");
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
    const activeRouteIdx =
      options.activeRouteIdx !== undefined && options.activeRouteIdx !== null
        ? Number(options.activeRouteIdx)
        : null;
    const onRowClick = typeof options.onRowClick === "function" ? options.onRowClick : null;
    const headerHelp = options.headerHelp || null;

    let html = "<table class='data-table'><thead><tr>";
    for (const col of payload.columns) {
      if (headerHelp && Object.prototype.hasOwnProperty.call(headerHelp, col)) {
        html += `<th><span class="th-label"><span>${escapeHtml(col)}</span><button type="button" class="col-help-trigger" data-help-col="${escapeHtml(col)}" data-help-text="${escapeHtml(headerHelp[col])}" aria-label="Help for ${escapeHtml(col)}" aria-describedby="col-help-popover">?</button></span></th>`;
      } else {
        html += `<th>${escapeHtml(col)}</th>`;
      }
    }
    html += "</tr></thead><tbody>";

    payload.rows.forEach((row, rowIndex) => {
      const rowAllBb = Number(row["All BBs (Solved)"] ?? 0);
      const rowClasses = [];
      if (onRowClick) rowClasses.push("clickable-row");
      if (
        activeRouteIdx !== null &&
        row.route_idx !== undefined &&
        Number(row.route_idx) === activeRouteIdx
      ) {
        rowClasses.push("active-route-row");
      }
      const trAttr = rowClasses.length > 0 ? ` class="${rowClasses.join(" ")}"` : "";
      html += `<tr${trAttr} data-row-index="${rowIndex}">`;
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
    });
    html += "</tbody></table>";
    container.innerHTML = html;

    if (headerHelp) {
      container.querySelectorAll(".col-help-trigger").forEach((btn) => {
        btn.addEventListener("mouseenter", () => showColHelpPopover(btn));
        btn.addEventListener("focus", () => showColHelpPopover(btn));
        btn.addEventListener("mouseleave", hideColHelpPopover);
        btn.addEventListener("blur", hideColHelpPopover);
      });
    }

    if (onRowClick) {
      const trs = container.querySelectorAll("tbody tr");
      trs.forEach((tr) => {
        tr.addEventListener("click", () => {
          const idx = Number(tr.dataset.rowIndex);
          if (!Number.isNaN(idx) && payload.rows[idx]) {
            onRowClick(payload.rows[idx]);
          }
        });
      });
    }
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
          syncPathInputDisplay(dirInput);
        }
        $("sibling-hint").textContent = `Detected sibling folder (${data.json_count} JSON files): ${data.suggested_dir}`;
      } else {
        $("sibling-hint").textContent = "";
      }
    } catch {
      $("sibling-hint").textContent = "";
    }
  }

  function syncCsvOptionalState() {
    const csvInput = $("csv-path");
    const topNInput = $("top-n");
    const topNHint = $("topn-hint");
    const clearBtn = $("clear-csv-btn");
    const hasCsvInput = Boolean(csvInput && csvInput.value.trim());

    if (topNInput) {
      topNInput.disabled = !hasCsvInput;
      topNInput.required = hasCsvInput;
    }
    if (topNHint) {
      const maxTopN = topNInput ? topNInput.max || "1000" : "1000";
      topNHint.textContent = hasCsvInput
        ? `1–${maxTopN}`
        : "CSV only — loads all targets when blank";
    }
    if (clearBtn) {
      clearBtn.disabled = !hasCsvInput;
    }
  }

  function batchDisplayLabel(filename) {
    if (!filename) return "";
    if (filename.endsWith(".json.gz")) return filename.slice(0, -".json.gz".length);
    if (filename.endsWith(".json")) return filename.slice(0, -".json".length);
    return filename;
  }

  function configureExplorerControls(session) {
    state.hasCsv = Boolean(session.has_csv);
    state.sourceFiles = Array.isArray(session.source_files) ? session.source_files : [];
    state.statusFilter = "";
    state.sourceFileFilter = "";

    const heading = $("molecules-heading");
    if (heading) {
      heading.textContent = state.hasCsv ? "Top Molecules" : "Molecules";
    }

    const searchInput = $("mol-search");
    if (searchInput) {
      searchInput.value = "";
      searchInput.placeholder = state.hasCsv
        ? "Filter SMILES, Rank, step…"
        : "Filter SMILES, Rank, status, file…";
    }

    const statusFilter = $("mol-status-filter");
    if (statusFilter) {
      statusFilter.value = "";
    }

    const fileFilter = $("mol-file-filter");
    if (fileFilter) {
      fileFilter.innerHTML = "";
      const allOpt = document.createElement("option");
      allOpt.value = "";
      allOpt.textContent = "All JSON files";
      fileFilter.appendChild(allOpt);
      for (const fname of state.sourceFiles) {
        const opt = document.createElement("option");
        opt.value = fname;
        opt.textContent = batchDisplayLabel(fname);
        opt.title = fname;
        fileFilter.appendChild(opt);
      }
      fileFilter.value = "";
      if (!state.hasCsv && state.sourceFiles.length > 1) {
        show(fileFilter);
      } else {
        hide(fileFilter);
      }
    }

    const sortSel = $("mol-sort");
    if (sortSel) {
      const sortOptions = state.hasCsv
        ? [
            { value: "", label: "Rank (default)" },
            { value: "Score:desc", label: "Score ↓" },
            { value: "Score:asc", label: "Score ↑" },
            { value: "step:asc", label: "Step ↑" },
            { value: "step:desc", label: "Step ↓" },
          ]
        : [
            { value: "", label: "Rank / State Score ↓" },
            { value: "top_score:desc", label: "State Score ↓" },
            { value: "top_score:asc", label: "State Score ↑" },
            { value: "n_steps:asc", label: "Steps ↑" },
            { value: "n_steps:desc", label: "Steps ↓" },
            { value: "source_file:asc", label: "Source File ↑" },
            { value: "source_file:desc", label: "Source File ↓" },
          ];
      sortSel.innerHTML = "";
      for (const item of sortOptions) {
        const opt = document.createElement("option");
        opt.value = item.value;
        opt.textContent = item.label;
        sortSel.appendChild(opt);
      }
      sortSel.value = "";
    }
  }

  // ---- Dataset Loading ----
  $("load-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hide($("input-error"));
    hide($("input-status"));

    const csvPath = $("csv-path").value.trim();
    const azfDir = $("azf-dir").value.trim();
    const topN = csvPath ? Number($("top-n").value) : null;

    const btn = $("load-dataset-btn");
    btn.disabled = true;
    btn.textContent = "Loading…";

    try {
      const session = await apiJson("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          csv_path: csvPath || null,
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
      state.selectedRank = null;
      state.selectedSmiles = null;
      state.autoSwitchedToScores = false;

      $("manual-smiles-input").value = "";
      configureExplorerControls(session);

      if (session.has_csv) {
        $("input-status").textContent =
          `Loaded top ${session.molecule_count} unique valid molecules from ${session.csv_name} (${session.batch_file_count} AiZynthFinder batch files found).`;
        $("session-badge").textContent =
          `${session.csv_name} · Top ${session.molecule_count} · ${session.batch_file_count} JSON`;
      } else {
        $("input-status").textContent =
          `Loaded ${session.molecule_count.toLocaleString()} unique molecules directly from ${session.batch_file_count} AiZynthFinder JSON files in ${session.azf_dir_name} (sorted by State Score).`;
        $("session-badge").textContent =
          `${session.azf_dir_name} (JSON-only) · ${session.molecule_count.toLocaleString()} mols · ${session.batch_file_count} JSON`;
      }
      show($("input-status"));
      show($("session-badge"));

      // Enable workspace tabs & show counts
      $("tab-btn-explorer").disabled = false;
      $("tab-btn-stats").disabled = false;
      $("badge-mol-count").textContent = String(session.molecule_count);
      show($("badge-mol-count"));
      $("badge-stats-count").textContent = "…";
      show($("badge-stats-count"));

      // Switch directly to Route Explorer workspace tab
      switchTabGroup("workspace-tabs", "data-workspace-tab", "workspace-panel-", "explorer");

      // Load molecules grid and kick off stats display in parallel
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

  $("session-badge").addEventListener("click", () => {
    switchTabGroup("workspace-tabs", "data-workspace-tab", "workspace-panel-", "dataset");
  });

  // ---- Molecules Grid ----
  const CARD_FIELD_LABELS = {
    n_steps: "Steps",
    stock: "Stock",
    source_file: "File",
  };

  async function loadMolecules(autoSelectFirst = false) {
    if (!state.sessionId) return;
    const params = new URLSearchParams({
      page: String(state.page),
      page_size: String(state.pageSize),
    });
    if (state.search) params.set("search", state.search);
    if (state.statusFilter) params.set("status", state.statusFilter);
    if (state.sourceFileFilter) params.set("source_file", state.sourceFileFilter);
    if (state.sortBy) {
      params.set("sort_by", state.sortBy);
      params.set("sort_dir", state.sortDir);
    }

    const data = await apiJson(`/api/sessions/${state.sessionId}/molecules?${params.toString()}`);
    state.page = data.page;
    state.totalPages = data.total_pages;

    $("pagination-info").textContent =
      `Page ${data.page} / ${data.total_pages} (${data.total_items} molecules)`;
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
      state.selectedRank = data.items[0].rank;
      state.selectedSmiles = data.items[0].smiles;
    }

    for (const item of data.items) {
      const card = document.createElement("div");
      const isSelected = state.selectedRowIdx === item.row_idx;
      const routeStatus = item.route_status || "unsolved";
      let statusClass = "mol-status-unsolved";
      let statusTitle = "No route found";
      if (routeStatus === "solved") {
        statusClass = "mol-status-solved";
        statusTitle = "Solved route";
      } else if (routeStatus === "partially solved") {
        statusClass = "mol-status-partial";
        statusTitle = "Partial route only";
      }

      card.className = `mol-card ${statusClass}${isSelected ? " selected" : ""}`;
      card.dataset.routeStatus = routeStatus;
      card.setAttribute("role", "radio");
      card.setAttribute("aria-checked", isSelected ? "true" : "false");

      const tooltipLines = [
        `Route status: ${statusTitle}`,
        ...Object.entries(item.tooltip || {}).map(([k, v]) => `${k}: ${v}`),
      ];
      card.title = tooltipLines.join("\n");

      const rawFields = item.fields || {};
      const scoreVal = rawFields.Score;
      const topScoreVal = rawFields.top_score;
      let scorePillHtml = "";
      if (scoreVal !== undefined && scoreVal !== null) {
        scorePillHtml = `<span class="mol-score-pill">Score ${escapeHtml(scoreVal)}</span>`;
      } else if (topScoreVal !== undefined && topScoreVal !== null) {
        scorePillHtml = `<span class="mol-score-pill">State ${escapeHtml(topScoreVal)}</span>`;
      }

      const fieldsHtml = Object.entries(rawFields)
        .filter(([k]) => k !== "Rank" && k !== "Score" && k !== "top_score")
        .map(
          ([k, v]) =>
            `<div class="mol-field-item"><span class="mol-field-key">${escapeHtml(CARD_FIELD_LABELS[k] || k)}</span><span class="mol-field-val">${escapeHtml(v)}</span></div>`
        )
        .join("");

      card.innerHTML = `
        <div class="mol-card-header">
          <label class="mol-radio-label">
            <input type="radio" name="selected_mol" value="${item.row_idx}" ${isSelected ? "checked" : ""} />
            <span>Rank #${item.rank}</span>
          </label>
          ${scorePillHtml}
        </div>
        <div class="mol-svg-box">${item.svg || "<span class='muted'>No 2D depiction</span>"}</div>
        ${fieldsHtml ? `<div class="mol-fields">${fieldsHtml}</div>` : ""}
      `;

      card.addEventListener("click", () => {
        selectMoleculeByRow(item.row_idx, item.smiles, item.rank);
      });
      grid.appendChild(card);
    }

    if (autoSelectFirst && state.selectedRowIdx !== null) {
      await loadRoute({ rowIdx: state.selectedRowIdx, rank: state.selectedRank });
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

  async function selectMoleculeByRow(rowIdx, smiles, rank = null) {
    state.selectedRowIdx = rowIdx;
    state.selectedRank = rank;
    state.selectedSmiles = smiles;
    updateCardSelectionHighlight();
    await loadRoute({ rowIdx, rank });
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

  $("mol-status-filter").addEventListener("change", () => {
    state.statusFilter = $("mol-status-filter").value;
    state.page = 1;
    loadMolecules(false).catch((err) => {
      $("route-error").textContent = err.message;
      show($("route-error"));
    });
  });

  $("mol-file-filter").addEventListener("change", () => {
    state.sourceFileFilter = $("mol-file-filter").value;
    state.page = 1;
    loadMolecules(false).catch((err) => {
      $("route-error").textContent = err.message;
      show($("route-error"));
    });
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

  $("toggle-manual-smiles-btn").addEventListener("click", () => {
    const bar = $("manual-smiles-bar");
    const isHidden = bar.classList.contains("hidden");
    bar.classList.toggle("hidden", !isHidden);
    $("toggle-manual-smiles-btn").setAttribute("aria-expanded", isHidden ? "true" : "false");
    $("toggle-manual-smiles-btn").classList.toggle("btn-active-toggle", isHidden);
    if (isHidden) {
      $("manual-smiles-input").focus();
    }
  });

  async function runManualSmilesLookup() {
    const smi = $("manual-smiles-input").value.trim();
    if (!smi || !state.sessionId) return;
    state.selectedRowIdx = null;
    state.selectedRank = null;
    state.selectedSmiles = smi;
    updateCardSelectionHighlight();
    await loadRoute({ smiles: smi });
  }

  $("manual-smiles-btn").addEventListener("click", runManualSmilesLookup);
  $("manual-smiles-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runManualSmilesLookup();
    }
  });

  $("toggle-wide-route-btn").addEventListener("click", () => {
    state.wideRoute = !state.wideRoute;
    const split = $("explorer-split");
    const molsSection = $("molecules-section");
    const btn = $("toggle-wide-route-btn");
    split.classList.toggle("wide-route", state.wideRoute);
    molsSection.classList.toggle("hidden", state.wideRoute);
    btn.setAttribute("aria-pressed", state.wideRoute ? "true" : "false");
    btn.classList.toggle("btn-active-toggle", state.wideRoute);
    btn.textContent = state.wideRoute ? "Show Molecules" : "Wide View";
  });

  // ---- Route Viewer ----
  async function loadRoute({ rowIdx = null, smiles = null, routeIdx = null, rank = null }) {
    if (!state.sessionId) return;
    show($("route-loading"));
    hide($("route-error"));
    hide($("route-not-found"));
    hide($("route-content"));
    hide($("route-actions"));
    hide($("route-status-badge"));
    hide($("route-vendor-badge"));

    const effectiveRank = rank !== null ? rank : (rowIdx !== null ? rowIdx + 1 : null);
    if (effectiveRank !== null) {
      $("route-target-pill").textContent = `Rank #${effectiveRank}`;
      show($("route-target-pill"));
    } else if (smiles) {
      $("route-target-pill").textContent = "Manual SMILES";
      show($("route-target-pill"));
    } else {
      hide($("route-target-pill"));
    }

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

      if (data.row_idx !== null && data.row_idx !== undefined) {
        $("route-target-pill").textContent = `Rank #${effectiveRank ?? data.row_idx + 1}`;
        show($("route-target-pill"));
      }

      if (!data.has_trees || !data.active_route) {
        $("route-not-found").textContent =
          `No reaction trees stored for ${data.matched_target} (source: ${data.source_file}).`;
        show($("route-not-found"));
        hide($("route-scores-bar"));
        $("route-meta-bar").innerHTML = `<span>source: <code>${escapeHtml(data.source_file)}</code></span>`;
        hide($("route-image-wrap"));
        hide($("route-legend"));
        populateRouteTables(data.tables || {}, null, data.row_idx, data.smiles);
        show($("route-content"));
        state.autoSwitchedToScores = true;
        switchTabGroup("route-tabs", "data-route-tab", "route-panel-", "scores");
        return;
      }

      if (state.autoSwitchedToScores) {
        state.autoSwitchedToScores = false;
        switchTabGroup("route-tabs", "data-route-tab", "route-panel-", "diagram");
      }

      show($("route-image-wrap"));
      show($("route-legend"));
      const active = data.active_route;

      // Populate route selector dropdown with concise labels
      const routeSel = $("route-select");
      routeSel.innerHTML = "";
      for (const opt of data.route_options || []) {
        const el = document.createElement("option");
        el.value = String(opt.route_idx);
        el.textContent = opt.short_label || opt.label;
        el.title = opt.label;
        if (opt.route_idx === data.route_idx) el.selected = true;
        routeSel.appendChild(el);
      }
      routeSel.dataset.rowIdx = data.row_idx !== null ? String(data.row_idx) : "";
      routeSel.dataset.smiles = data.smiles || "";
      state.activeRouteIdx = data.route_idx;

      const popoutBtn = $("popout-route-btn");
      if (popoutBtn) {
        popoutBtn.dataset.rowIdx = data.row_idx !== null && data.row_idx !== undefined ? String(data.row_idx) : "";
        popoutBtn.dataset.smiles = data.smiles || "";
        popoutBtn.dataset.routeIdx = data.route_idx !== null && data.route_idx !== undefined ? String(data.route_idx) : "";
        popoutBtn.dataset.rank = effectiveRank !== null && effectiveRank !== undefined ? String(effectiveRank) : "";
      }
      show($("route-actions"));

      $("download-route-btn").href = `${active.image_url}&download=true`;
      if ($("download-route-svg-btn")) {
        $("download-route-svg-btn").href = active.svg_url
          ? `${active.svg_url}&download=true`
          : "#";
      }

      // Header status & vendor badges
      let statusCls = "status-unsolved";
      let statusText = "UNSOLVED (0 STEPS)";
      if (active.status === "solved") {
        statusCls = "status-solved";
        statusText = "SOLVED";
      } else if (active.status === "partially solved") {
        statusCls = "status-partial";
        statusText = "PARTIALLY SOLVED";
      }
      const statusBadge = $("route-status-badge");
      statusBadge.className = `status-badge ${statusCls}`;
      statusBadge.textContent = statusText;
      show(statusBadge);

      const vendorBadge = $("route-vendor-badge");
      if (active.is_single_vendor) {
        vendorBadge.textContent = `Single-vendor: ${active.stocks_all_building_blocks.join(", ")}`;
        show(vendorBadge);
      } else {
        hide(vendorBadge);
      }

      // Detailed metadata lives inside the "Scores & Summary" tab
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
      populateRouteTables(data.tables || {}, active.route_idx, data.row_idx, data.smiles);
      show($("route-content"));
    } catch (err) {
      hide($("route-loading"));
      $("route-error").textContent = err.message;
      show($("route-error"));
    }
  }

  function populateRouteTables(tables, activeRouteIdx, rowIdx, smiles) {
    hideColHelpPopover();
    const tabBadgeIds = new Set([
      "precursors",
      "reactions",
      "stored_routes",
      "json_schema",
    ]);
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
        countEl.textContent = tabBadgeIds.has(key) ? String(n) : `${n} row(s)`;
      }
      const container = $(`table-${key}`);
      if (container) {
        if (key === "stored_routes") {
          renderDataTable(container, payload, {
            activeRouteIdx,
            onRowClick: (row) => {
              if (row.route_idx === undefined || row.route_idx === null) return;
              loadRoute({
                rowIdx: rowIdx !== undefined ? rowIdx : null,
                smiles: rowIdx !== undefined && rowIdx !== null ? null : smiles,
                routeIdx: Number(row.route_idx),
                rank: state.selectedRank,
              });
            },
          });
        } else if (key === "reactions") {
          renderDataTable(container, payload, { headerHelp: REACTION_HEADER_HELP });
        } else {
          renderDataTable(container, payload);
        }
      }
    }
  }

  $("route-select").addEventListener("change", () => {
    const sel = $("route-select");
    const routeIdx = Number(sel.value);
    const rowIdx = sel.dataset.rowIdx !== "" ? Number(sel.dataset.rowIdx) : null;
    const smiles = sel.dataset.smiles || null;
    loadRoute({ rowIdx, smiles, routeIdx, rank: state.selectedRank });
  });

  if ($("popout-route-btn")) {
    $("popout-route-btn").addEventListener("click", () => {
      if (!state.sessionId) return;
      const btn = $("popout-route-btn");
      const params = new URLSearchParams();
      if (btn.dataset.rowIdx !== "") {
        params.set("row_idx", btn.dataset.rowIdx);
      } else if (btn.dataset.smiles || state.selectedSmiles) {
        params.set("smiles", btn.dataset.smiles || state.selectedSmiles);
      }
      if (btn.dataset.routeIdx !== "") {
        params.set("route_idx", btn.dataset.routeIdx);
      }
      if (btn.dataset.rank !== "") {
        params.set("rank", btn.dataset.rank);
      }

      const popoutUrl = `/sessions/${encodeURIComponent(state.sessionId)}/route/popout?${params.toString()}`;
      const targetKey = btn.dataset.rowIdx !== "" ? `row_${btn.dataset.rowIdx}` : "manual";
      const winName = `azf_route_${state.sessionId}_${targetKey}`;
      const win = window.open(
        popoutUrl,
        winName,
        "popup=yes,width=1240,height=840,resizable=yes,scrollbars=yes"
      );
      if (!win) {
        window.open(popoutUrl, "_blank");
      } else {
        win.focus();
      }
    });
  }

  // ---- Global Statistics ----
  function renderStatsKpis(data) {
    const total = Number(data.total_targets || 0);
    const solved = Number(data.solved_targets || 0);
    const partial = Number(data.partially_solved_targets || 0);
    const unsolved = Number(data.unsolved_targets || 0);
    const pct = (n) => (total > 0 ? `${((100 * n) / total).toFixed(1)}%` : "0.0%");

    $("stats-kpi-bar").innerHTML = `
      <div class="kpi-card">
        <span class="kpi-label">Total Targets</span>
        <span class="kpi-value">${total.toLocaleString()}</span>
        <span class="kpi-sub">${Number(data.batch_file_count || 0).toLocaleString()} JSON batch files</span>
      </div>
      <div class="kpi-card kpi-solved">
        <span class="kpi-label">Fully Solved</span>
        <span class="kpi-value">${solved.toLocaleString()}</span>
        <span class="kpi-sub">${pct(solved)} of targets</span>
      </div>
      <div class="kpi-card kpi-partial">
        <span class="kpi-label">Partially Solved</span>
        <span class="kpi-value">${partial.toLocaleString()}</span>
        <span class="kpi-sub">${pct(partial)} of targets</span>
      </div>
      <div class="kpi-card kpi-unsolved">
        <span class="kpi-label">Unsolved</span>
        <span class="kpi-value">${unsolved.toLocaleString()}</span>
        <span class="kpi-sub">${pct(unsolved)} of targets</span>
      </div>
    `;
  }

  async function loadGlobalStats() {
    if (!state.sessionId) return;
    show($("stats-loading"));
    hide($("stats-error"));
    hide($("stats-content"));

    try {
      const data = await apiJson(`/api/sessions/${state.sessionId}/stats`);
      hide($("stats-loading"));

      $("badge-stats-count").textContent = data.total_targets.toLocaleString();
      show($("badge-stats-count"));

      $("stats-summary-pill").textContent =
        `${data.total_targets.toLocaleString()} targets (${data.solved_targets.toLocaleString()} solved, ${data.partially_solved_targets.toLocaleString()} partial, ${data.unsolved_targets.toLocaleString()} unsolved)`;

      renderStatsKpis(data);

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
        hide($("stock-empty-note"));
      } else {
        hide($("stock-plot-card"));
        show($("stock-empty-note"));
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
          const badgeText =
            entry.json_count > 0 ? `${entry.json_count} JSON files` : "dir";
          row.innerHTML = `
            <span class="fs-entry-main">
              <span class="fs-entry-icon" aria-hidden="true">📁</span>
              <span class="fs-entry-name">${escapeHtml(entry.name)}</span>
            </span>
            <span class="fs-entry-meta">${escapeHtml(badgeText)}</span>
          `;
          row.addEventListener("click", () => {
            if (fsState.mode === "dir") {
              fsState.selectedPath = entry.path;
              updateFsPreview();
            }
            loadFsDirectory(entry.path);
          });
        } else {
          const sizeText = `${(entry.size_bytes / 1024).toFixed(1)} KB`;
          row.innerHTML = `
            <span class="fs-entry-main">
              <span class="fs-entry-icon" aria-hidden="true">📄</span>
              <span class="fs-entry-name">${escapeHtml(entry.name)}</span>
            </span>
            <span class="fs-entry-meta">${escapeHtml(sizeText)}</span>
          `;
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
      $("fs-selection-label").textContent = "Selected directory";
      $("fs-selection-preview").textContent = fsState.selectedPath || fsState.currentPath || "-";
      $("fs-choose-btn").disabled = false;
    } else {
      const ok = fsState.selectedPath && fsState.selectedPath.toLowerCase().endsWith(".csv");
      $("fs-selection-label").textContent = "Selected CSV file";
      $("fs-selection-preview").textContent = ok
        ? fsState.selectedPath
        : "Click a .csv file to select";
      $("fs-choose-btn").disabled = !ok;
    }
  }

  function confirmFsSelection() {
    if (fsState.mode === "csv") {
      if (!fsState.selectedPath) return;
      $("csv-path").value = fsState.selectedPath;
      syncPathInputDisplay($("csv-path"));
      syncCsvOptionalState();
      hide($("fs-modal"));
      suggestOutputDir(fsState.selectedPath);
    } else {
      $("azf-dir").value = fsState.selectedPath || fsState.currentPath;
      syncPathInputDisplay($("azf-dir"));
      hide($("fs-modal"));
    }
  }

  $("browse-csv-btn").addEventListener("click", () => openFsModal("csv"));
  $("clear-csv-btn").addEventListener("click", () => {
    $("csv-path").value = "";
    $("sibling-hint").textContent = "";
    syncPathInputDisplay($("csv-path"));
    syncCsvOptionalState();
  });
  $("browse-dir-btn").addEventListener("click", () => openFsModal("dir"));
  $("fs-up-btn").addEventListener("click", () => {
    if (fsState.parentPath) loadFsDirectory(fsState.parentPath);
  });
  $("fs-choose-btn").addEventListener("click", confirmFsSelection);
  $("fs-cancel-btn").addEventListener("click", () => hide($("fs-modal")));
  $("fs-close-btn").addEventListener("click", () => hide($("fs-modal")));
  $("fs-modal-backdrop").addEventListener("click", () => hide($("fs-modal")));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      hideColHelpPopover();
      if (!$("fs-modal").classList.contains("hidden")) {
        hide($("fs-modal"));
      }
    }
  });
  window.addEventListener("scroll", hideColHelpPopover, true);
  window.addEventListener("resize", hideColHelpPopover);

  $("csv-path").addEventListener("input", () => syncCsvOptionalState());
  $("csv-path").addEventListener("blur", () => {
    syncPathInputDisplay($("csv-path"));
    syncCsvOptionalState();
    suggestOutputDir($("csv-path").value);
  });
  $("csv-path").addEventListener("change", () => {
    syncPathInputDisplay($("csv-path"));
    syncCsvOptionalState();
  });
  $("azf-dir").addEventListener("blur", () => syncPathInputDisplay($("azf-dir")));
  $("azf-dir").addEventListener("change", () => syncPathInputDisplay($("azf-dir")));

  // ---- Initialize Tab Groups & Initial Input Display ----
  initTabGroup("workspace-tabs", "data-workspace-tab", "workspace-panel-");
  initTabGroup("route-tabs", "data-route-tab", "route-panel-");
  initTabGroup("stats-tabs", "data-stats-tab", "stats-panel-");
  initTabGroup("stats-table-tabs", "data-stats-table-tab", "stats-table-panel-");

  syncPathInputDisplay($("csv-path"));
  syncPathInputDisplay($("azf-dir"));
  syncCsvOptionalState();
  if ($("csv-path").value.trim() && !$("azf-dir").value.trim()) {
    suggestOutputDir($("csv-path").value);
  }
})();
