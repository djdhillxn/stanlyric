const state = {
  mode: "song",
  selected: null,
  cy: null,
};

const controls = {
  small: { songEntities: 40, songTriples: 80, edges: 80 },
  medium: { songEntities: 80, songTriples: 150, edges: 180 },
  large: { songEntities: 140, songTriples: 300, edges: 320 },
};

const els = {};

document.addEventListener("DOMContentLoaded", () => {
  bindElements();
  bindEvents();
  loadOverview();
});

function bindElements() {
  els.runPill = document.querySelector("[data-run-pill]");
  els.artifactPath = document.querySelector("[data-artifact-path]");
  els.metrics = document.querySelector("[data-metrics]");
  els.nodeChart = document.querySelector("[data-node-chart]");
  els.edgeChart = document.querySelector("[data-edge-chart]");
  els.relationChart = document.querySelector("[data-relation-chart]");
  els.confidenceChart = document.querySelector("[data-confidence-chart]");
  els.tabs = document.querySelector("[data-search-tabs]");
  els.searchInput = document.querySelector("[data-search-input]");
  els.searchButton = document.querySelector("[data-search-button]");
  els.results = document.querySelector("[data-results]");
  els.resultHeading = document.querySelector("[data-result-heading]");
  els.confidence = document.querySelector("[data-control-confidence]");
  els.confidenceValue = document.querySelector("[data-confidence-value]");
  els.size = document.querySelector("[data-control-size]");
  els.pronouns = document.querySelector("[data-control-pronouns]");
  els.generic = document.querySelector("[data-control-generic]");
  els.refresh = document.querySelector("[data-refresh-graph]");
  els.activeTitle = document.querySelector("[data-active-title]");
  els.activeSubtitle = document.querySelector("[data-active-subtitle]");
  els.graphCount = document.querySelector("[data-graph-count]");
  els.graphCanvas = document.querySelector("[data-graph-canvas]");
  els.triplesTable = document.querySelector("[data-triples-table]");
  els.secondaryTable = document.querySelector("[data-secondary-table]");
  els.detailNote = document.querySelector("[data-detail-note]");
}

function bindEvents() {
  els.tabs.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-mode]");
    if (!button) return;
    state.mode = button.dataset.mode;
    state.selected = null;
    els.tabs.querySelectorAll("button").forEach((item) => {
      item.classList.toggle("is-active", item === button);
    });
    els.searchInput.placeholder = placeholderForMode(state.mode);
    els.resultHeading.textContent = headingForMode(state.mode);
    clearSelection();
    if (state.mode === "relation" && !els.searchInput.value.trim()) {
      performSearch();
    }
  });

  els.searchButton.addEventListener("click", performSearch);
  els.searchInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      performSearch();
    }
  });

  els.confidence.addEventListener("input", () => {
    els.confidenceValue.textContent = Number(els.confidence.value).toFixed(2);
  });
  [els.confidence, els.size, els.pronouns, els.generic].forEach((element) => {
    element.addEventListener("change", refreshCurrentGraph);
  });
  els.refresh.addEventListener("click", refreshCurrentGraph);
}

async function loadOverview() {
  try {
    const overview = await fetchJson("/api/overview");
    const report = overview.report || {};
    els.runPill.textContent = `${formatInt(report.songs)} songs · ${formatInt(report.graph_edges)} graph edges`;
    els.artifactPath.textContent = overview.graph_dir || "";
    renderMetrics(report);
    renderOverviewCharts(overview);
  } catch (error) {
    els.runPill.textContent = "OpenIE graph unavailable";
    els.metrics.innerHTML = `<p class="status-line">${escapeHtml(error.message)}</p>`;
  }
}

function renderMetrics(report) {
  const metrics = [
    ["Songs", report.songs],
    ["Sentences", report.sentences],
    ["Accepted triples", report.collapsed_triples],
    ["Raw triples", report.raw_triples],
    ["Graph nodes", report.graph_nodes],
    ["Graph edges", report.graph_edges],
    ["Acceptance", formatPercent(report.acceptance_rate)],
    ["Runtime", formatDuration(report.elapsed_seconds)],
  ];
  els.metrics.innerHTML = metrics
    .map(([label, value]) => {
      const rendered = typeof value === "string" ? value : formatInt(value);
      return `<div class="metric-card"><span>${escapeHtml(label)}</span><strong>${rendered}</strong></div>`;
    })
    .join("");
}

function renderOverviewCharts(overview) {
  if (!window.Plotly) {
    renderListFallback(els.nodeChart, overview.node_counts, "node_type");
    renderListFallback(els.edgeChart, overview.edge_counts, "edge_type");
    renderListFallback(els.relationChart, overview.top_relations, "relation_key");
    renderListFallback(els.confidenceChart, overview.confidence_bins, "bin");
    return;
  }

  const chartConfig = { responsive: true, displayModeBar: false };
  const layoutBase = {
    margin: { l: 30, r: 12, t: 8, b: 38 },
    paper_bgcolor: "rgba(255,255,255,0)",
    plot_bgcolor: "rgba(255,255,255,0)",
    font: { color: "#344054", size: 11 },
  };

  Plotly.newPlot(
    els.nodeChart,
    [
      {
        type: "bar",
        x: overview.node_counts.map((row) => row.node_type),
        y: overview.node_counts.map((row) => row.count),
        marker: { color: "#057a7a" },
      },
    ],
    { ...layoutBase },
    chartConfig,
  );

  Plotly.newPlot(
    els.edgeChart,
    [
      {
        type: "bar",
        x: overview.edge_counts.map((row) => row.edge_type),
        y: overview.edge_counts.map((row) => row.count),
        marker: { color: "#b83280" },
      },
    ],
    { ...layoutBase },
    chartConfig,
  );

  Plotly.newPlot(
    els.relationChart,
    [
      {
        type: "bar",
        orientation: "h",
        y: overview.top_relations
          .slice()
          .reverse()
          .map((row) => row.relation_key),
        x: overview.top_relations
          .slice()
          .reverse()
          .map((row) => row.occurrence_count),
        marker: { color: "#2563eb" },
      },
    ],
    {
      ...layoutBase,
      margin: { l: 110, r: 12, t: 8, b: 32 },
    },
    chartConfig,
  );

  Plotly.newPlot(
    els.confidenceChart,
    [
      {
        type: "bar",
        x: overview.confidence_bins.map((row) => row.bin),
        y: overview.confidence_bins.map((row) => row.count),
        marker: { color: "#b45309" },
      },
    ],
    {
      ...layoutBase,
      xaxis: { title: "confidence" },
    },
    chartConfig,
  );
}

async function performSearch() {
  const query = els.searchInput.value.trim();
  if (!query && state.mode !== "relation") {
    els.results.innerHTML = `<p class="status-line">Enter a ${state.mode} search term.</p>`;
    return;
  }

  els.results.innerHTML = `<p class="status-line">Searching local graph...</p>`;
  try {
    const endpoint = {
      song: `/api/search/songs?q=${encodeURIComponent(query)}&limit=30`,
      entity: `/api/search/entities?q=${encodeURIComponent(query)}&limit=30&include_pronouns=${els.pronouns.checked}`,
      relation: `/api/search/relations?q=${encodeURIComponent(query)}&limit=30`,
    }[state.mode];
    const payload = await fetchJson(endpoint);
    renderResults(payload.results || []);
  } catch (error) {
    els.results.innerHTML = `<p class="status-line">${escapeHtml(error.message)}</p>`;
  }
}

function renderResults(results) {
  if (!results.length) {
    els.results.innerHTML = `<p class="status-line">No results found.</p>`;
    return;
  }
  els.results.innerHTML = results
    .map((row, index) => resultButton(row, index))
    .join("");
  els.results.querySelectorAll(".result-button").forEach((button) => {
    button.addEventListener("click", () => {
      const index = Number(button.dataset.index);
      selectResult(results[index]);
      els.results.querySelectorAll(".result-button").forEach((item) => {
        item.classList.toggle("is-active", item === button);
      });
    });
  });
}

function resultButton(row, index) {
  if (state.mode === "song") {
    return `
      <button class="result-button" type="button" data-index="${index}">
        <span class="result-title">${escapeHtml(row.title)}</span>
        <span class="result-meta">${escapeHtml(row.artist || "Unknown artist")} · ${escapeHtml(row.doc_id)}</span>
        <span class="result-meta">${formatInt(row.accepted_triples)} triples · ${formatInt(row.mentioned_entities)} entities</span>
      </button>
    `;
  }
  if (state.mode === "entity") {
    return `
      <button class="result-button" type="button" data-index="${index}">
        <span class="result-title">${escapeHtml(row.label)}</span>
        <span class="result-meta">${escapeHtml(row.node_type)} · ${formatInt(row.song_count)} songs · weight ${formatInt(row.mention_weight)}</span>
      </button>
    `;
  }
  return `
    <button class="result-button" type="button" data-index="${index}">
      <span class="result-title">${escapeHtml(row.relation_key || row.relation)}</span>
      <span class="result-meta">${formatInt(row.triple_count)} triples · ${formatInt(row.song_count)} songs · ${formatInt(row.artist_count)} artists</span>
      <span class="result-meta">occurrences ${formatInt(row.occurrence_count)} · confidence ${formatDecimal(row.confidence_mean)}</span>
    </button>
  `;
}

function selectResult(row) {
  if (state.mode === "song") {
    state.selected = { mode: "song", id: row.doc_id, label: row.title, meta: row.artist };
  } else if (state.mode === "entity") {
    state.selected = { mode: "entity", id: row.node_id, label: row.label, meta: row.node_type };
  } else {
    state.selected = {
      mode: "relation",
      id: row.relation_key,
      label: row.relation_key || row.relation,
      meta: `${formatInt(row.triple_count)} triples`,
    };
  }
  els.refresh.disabled = false;
  refreshCurrentGraph();
}

async function refreshCurrentGraph() {
  if (!state.selected) return;
  els.graphCanvas.innerHTML = `<p class="muted">Loading graph slice...</p>`;
  try {
    const payload = await fetchJson(graphEndpoint());
    renderGraphPayload(payload);
  } catch (error) {
    els.graphCanvas.innerHTML = `<p class="muted">${escapeHtml(error.message)}</p>`;
  }
}

function graphEndpoint() {
  const conf = Number(els.confidence.value).toFixed(2);
  const size = controls[els.size.value] || controls.medium;
  if (state.selected.mode === "song") {
    return withParams(`/api/song/${encodeURIComponent(state.selected.id)}/graph`, {
      min_confidence: conf,
      limit_entities: size.songEntities,
      limit_triples: size.songTriples,
      include_pronouns: els.pronouns.checked,
      hide_generic_relations: els.generic.checked,
    });
  }
  if (state.selected.mode === "entity") {
    return withParams("/api/entity/graph", {
      node_id: state.selected.id,
      min_confidence: conf,
      limit_edges: size.edges,
      include_song_mentions: true,
    });
  }
  return withParams("/api/relation/graph", {
    relation_key: state.selected.id,
    min_confidence: conf,
    limit_edges: size.edges,
  });
}

function withParams(path, params) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    search.set(key, value);
  });
  return `${path}?${search.toString()}`;
}

function renderGraphPayload(payload) {
  const graph = payload.graph || { nodes: [], edges: [] };
  const graphName = activeTitle(payload);
  const graphMeta = activeSubtitle(payload);
  els.activeTitle.textContent = graphName;
  els.activeSubtitle.textContent = graphMeta;
  els.graphCount.textContent = `${formatInt(graph.node_count)} nodes · ${formatInt(graph.edge_count)} edges`;
  els.detailNote.textContent = graphMeta;
  renderCytoscape(graph);
  renderTriples(payload.triples || []);
  renderSecondary(payload);
}

function renderCytoscape(graph) {
  if (!window.cytoscape) {
    els.graphCanvas.innerHTML = `<p class="muted">Cytoscape.js did not load. Check your internet connection for the CDN script.</p>`;
    return;
  }
  els.graphCanvas.innerHTML = "";
  if (state.cy) {
    state.cy.destroy();
    state.cy = null;
  }
  const elements = [...(graph.nodes || []), ...(graph.edges || [])];
  state.cy = cytoscape({
    container: els.graphCanvas,
    elements,
    minZoom: 0.15,
    maxZoom: 4,
    wheelSensitivity: 0.18,
    style: [
      {
        selector: "node",
        style: {
          "background-color": "#93c5fd",
          "border-width": 1,
          "border-color": "#dbeafe",
          label: "data(label)",
          color: "#e5eefb",
          "font-size": 9,
          "text-outline-color": "#0c111d",
          "text-outline-width": 2,
          "text-wrap": "wrap",
          "text-max-width": 80,
          width: "mapData(mention_weight, 1, 200, 16, 44)",
          height: "mapData(mention_weight, 1, 200, 16, 44)",
        },
      },
      {
        selector: "node[node_type = 'song']",
        style: {
          "background-color": "#f472b6",
          "border-color": "#fce7f3",
          width: 44,
          height: 44,
          "font-size": 10,
        },
      },
      {
        selector: "node[node_type = 'artist']",
        style: {
          "background-color": "#f59e0b",
          "border-color": "#fef3c7",
          width: 34,
          height: 34,
        },
      },
      {
        selector: "node[node_type = 'narrator']",
        style: { "background-color": "#14b8a6" },
      },
      {
        selector: "node[node_type = 'addressee']",
        style: { "background-color": "#a78bfa" },
      },
      {
        selector: "node[node_type = 'pronoun']",
        style: { "background-color": "#94a3b8" },
      },
      {
        selector: "edge",
        style: {
          width: "mapData(weight, 1, 40, 1, 6)",
          "line-color": "#64748b",
          "target-arrow-color": "#64748b",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          label: "data(label)",
          color: "#cbd5e1",
          "font-size": 8,
          "text-rotation": "autorotate",
          "text-margin-y": -6,
        },
      },
      {
        selector: "edge[edge_type = 'mentions']",
        style: {
          "line-style": "dashed",
          "target-arrow-shape": "none",
          "line-color": "#475569",
          label: "",
        },
      },
      {
        selector: "edge[negated]",
        style: {
          "line-color": "#f97316",
          "target-arrow-color": "#f97316",
        },
      },
      {
        selector: ":selected",
        style: {
          "border-width": 4,
          "border-color": "#ffffff",
          "line-color": "#ffffff",
          "target-arrow-color": "#ffffff",
        },
      },
    ],
    layout: {
      name: "cose",
      animate: false,
      randomize: true,
      padding: 36,
      idealEdgeLength: 90,
      nodeRepulsion: 420000,
      componentSpacing: 90,
    },
  });

  state.cy.on("tap", "node", (event) => showGraphObject(event.target.data()));
  state.cy.on("tap", "edge", (event) => showGraphObject(event.target.data()));
}

function showGraphObject(data) {
  const title = data.label || data.id;
  const lines = [
    data.node_type ? `type: ${data.node_type}` : null,
    data.edge_type ? `edge: ${data.edge_type}` : null,
    data.artist ? `artist: ${data.artist}` : null,
    data.confidence ? `confidence: ${formatDecimal(data.confidence)}` : null,
    data.evidence ? `evidence: ${data.evidence}` : null,
  ].filter(Boolean);
  els.activeTitle.textContent = title;
  els.activeSubtitle.textContent = lines.join(" · ") || "Selected graph item";
}

function renderTriples(triples) {
  if (!triples.length) {
    els.triplesTable.innerHTML = `<p class="status-line">No accepted triples match the current slice and filters.</p>`;
    return;
  }
  els.triplesTable.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Subject</th>
          <th>Relation</th>
          <th>Object</th>
          <th>Song</th>
          <th>Evidence</th>
        </tr>
      </thead>
      <tbody>
        ${triples
          .map(
            (row) => `
              <tr>
                <td>${escapeHtml(row.subject)}</td>
                <td><span class="relation-pill">${escapeHtml(row.relation_key || row.relation)}</span><br>${formatDecimal(row.confidence_mean)} · ${formatInt(row.occurrence_count)}x</td>
                <td>${escapeHtml(row.object)}</td>
                <td>${escapeHtml(row.title || "")}<br><span class="muted">${escapeHtml(row.artist || "")}</span></td>
                <td class="evidence-text">${escapeHtml(row.evidence_preview || "")}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderSecondary(payload) {
  if (payload.mode === "song") {
    renderEntities(payload.entities || []);
  } else if (payload.mode === "entity") {
    renderSongs(payload.songs || []);
  } else {
    renderRelationSongs(payload.triples || []);
  }
}

function renderEntities(entities) {
  if (!entities.length) {
    els.secondaryTable.innerHTML = `<p class="status-line">No connected entities for this slice.</p>`;
    return;
  }
  els.secondaryTable.innerHTML = `
    <table>
      <thead><tr><th>Entity</th><th>Type</th><th>Weight</th></tr></thead>
      <tbody>
        ${entities
          .map(
            (row) => `
              <tr>
                <td>${escapeHtml(row.label)}</td>
                <td>${escapeHtml(row.node_type)}</td>
                <td>${formatInt(row.mention_weight)}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderSongs(songs) {
  if (!songs.length) {
    els.secondaryTable.innerHTML = `<p class="status-line">No song mentions for this entity slice.</p>`;
    return;
  }
  els.secondaryTable.innerHTML = `
    <table>
      <thead><tr><th>Song</th><th>Artist</th><th>Weight</th></tr></thead>
      <tbody>
        ${songs
          .map(
            (row) => `
              <tr>
                <td>${escapeHtml(row.title)}</td>
                <td>${escapeHtml(row.artist || "")}</td>
                <td>${formatInt(row.weight)}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderRelationSongs(triples) {
  if (!triples.length) {
    els.secondaryTable.innerHTML = `<p class="status-line">No songs for this relation slice.</p>`;
    return;
  }
  const seen = new Set();
  const songs = triples.filter((row) => {
    const key = `${row.doc_id}:${row.title}:${row.artist}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  els.secondaryTable.innerHTML = `
    <table>
      <thead><tr><th>Song</th><th>Artist</th><th>Example relation</th></tr></thead>
      <tbody>
        ${songs
          .map(
            (row) => `
              <tr>
                <td>${escapeHtml(row.title || "")}</td>
                <td>${escapeHtml(row.artist || "")}</td>
                <td>${escapeHtml(row.subject)} → ${escapeHtml(row.object)}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function activeTitle(payload) {
  if (payload.song) return `${payload.song.title} · ${payload.song.artist}`;
  if (payload.entity) return payload.entity.label;
  if (payload.relation_key) return `Relation: ${payload.relation_key}`;
  return state.selected ? state.selected.label : "Graph slice";
}

function activeSubtitle(payload) {
  if (payload.stats) {
    return `${formatInt(payload.stats.accepted_triples)} triples · ${formatInt(payload.stats.mentioned_entities)} mentioned entities · confidence ${formatDecimal(payload.stats.confidence_mean)}`;
  }
  if (payload.summary) {
    return `${formatInt(payload.summary.triple_count)} triples · ${formatInt(payload.summary.song_count)} songs · confidence ${formatDecimal(payload.summary.confidence_mean)}`;
  }
  if (payload.entity) {
    return `${payload.entity.node_type} node with local relation and song evidence`;
  }
  return "Local OpenIE graph slice";
}

function clearSelection() {
  els.results.innerHTML = `<p class="muted">${hintForMode(state.mode)}</p>`;
  els.activeTitle.textContent = "Select a result";
  els.activeSubtitle.textContent = "The local graph slice will render here.";
  els.graphCount.textContent = "0 nodes · 0 edges";
  els.graphCanvas.innerHTML = `<p class="muted">No graph selected yet.</p>`;
  els.triplesTable.innerHTML = `<p class="muted">Choose a graph slice to inspect extracted triples.</p>`;
  els.secondaryTable.innerHTML = `<p class="muted">Song/entity evidence appears here.</p>`;
  els.detailNote.textContent = "";
  els.refresh.disabled = true;
  if (state.cy) {
    state.cy.destroy();
    state.cy = null;
  }
}

function renderListFallback(container, rows, labelKey) {
  container.innerHTML = `
    <ul>
      ${(rows || [])
        .map((row) => `<li>${escapeHtml(row[labelKey])}: ${formatInt(row.count || row.occurrence_count)}</li>`)
        .join("")}
    </ul>
  `;
}

async function fetchJson(url) {
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed: ${response.status}`);
  }
  return payload;
}

function placeholderForMode(mode) {
  if (mode === "song") return "Search title or artist, e.g. Lose Yourself";
  if (mode === "entity") return "Search entity, e.g. heart, city, Annie";
  return "Search relation phrase, e.g. love, need, run";
}

function headingForMode(mode) {
  if (mode === "song") return "Song Results";
  if (mode === "entity") return "Entity Results";
  return "Relation Results";
}

function hintForMode(mode) {
  if (mode === "song") return "Search by song title or artist.";
  if (mode === "entity") return "Search entities mentioned in extracted triples.";
  return "Leave the relation search empty to browse the most common relation phrases.";
}

function formatInt(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "0";
  return new Intl.NumberFormat("en-US").format(Math.round(number));
}

function formatDecimal(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "n/a";
  return number.toFixed(3);
}

function formatPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "n/a";
  return `${(number * 100).toFixed(1)}%`;
}

function formatDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value)) return "n/a";
  const hours = Math.floor(value / 3600);
  const minutes = Math.round((value % 3600) / 60);
  if (hours) return `${hours}h ${minutes}m`;
  return `${minutes}m`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
