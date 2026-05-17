const resultsEl = document.getElementById("results");
const detailEl = document.getElementById("detail");
const evidenceEl = document.getElementById("evidence-paths");
const backendEl = document.getElementById("backend-info");
const graphCanvas = document.getElementById("graph-canvas");

const searchForm = document.getElementById("search-form");
const queryInput = document.getElementById("query-text");
const chapterSelect = document.getElementById("chapter-filter");
const typeSelect = document.getElementById("object-type");

let lastSearchResult = null;

searchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  await runSearch(queryInput.value.trim(), chapterSelect.value, typeSelect.value);
});

document.querySelectorAll(".demo-chip").forEach((button) => {
  button.addEventListener("click", async () => {
    queryInput.value = button.dataset.query;
    chapterSelect.value = button.dataset.chapter || "";
    await runSearch(queryInput.value, chapterSelect.value, typeSelect.value);
  });
});

async function runSearch(queryText, chapterFilter = "", objectType = "") {
  if (!queryText) return;
  resultsEl.innerHTML = "<div class='empty-state'>正在检索，请稍候…</div>";
  const payload = {
    query_text: queryText,
    chapter_filter: chapterFilter || null,
    object_types: objectType ? [objectType] : null,
  };
  const response = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) {
    resultsEl.innerHTML = `<div class='empty-state'>${result.error || "检索失败"}</div>`;
    return;
  }
  lastSearchResult = result;
  renderResults(result.top_objects);
  renderGraph(result.graph_context);
  renderEvidence(result.evidence_paths);
  backendEl.textContent =
    `vector: ${result.backend.vector_index} | graph: ${result.backend.graph} | ` +
    `embedding: ${result.backend.embedding} | reranker: ${result.backend.reranker}`;
  if (result.top_objects[0]) {
    await loadObject(result.top_objects[0].object_id);
  }
}

function renderResults(items) {
  if (!items.length) {
    resultsEl.innerHTML = "<div class='empty-state'>没有找到匹配对象。</div>";
    return;
  }
  resultsEl.innerHTML = "";
  items.forEach((item) => {
    const card = document.createElement("article");
    card.className = "result-card";
    card.innerHTML = `
      <h3>${item.title}</h3>
      <p class="subtle">${item.chapter_name}</p>
      <p>${item.snippet}</p>
      <div class="pill-row">
        <span class="pill type">${item.object_type}</span>
        <span class="pill">score ${Number(item.rerank_score ?? item.score).toFixed(3)}</span>
      </div>
      <div class="meta-row">
        ${(item.prerequisites || []).slice(0, 3).map((value) => `<span class="pill">${value}</span>`).join("")}
      </div>
    `;
    card.addEventListener("click", () => loadObject(item.object_id));
    resultsEl.appendChild(card);
  });
}

async function loadObject(objectId) {
  const response = await fetch(`/api/object/${objectId}`);
  const payload = await response.json();
  if (!response.ok) {
    detailEl.innerHTML = `<div class='empty-state'>${payload.error || "加载失败"}</div>`;
    return;
  }
  renderDetail(payload.object, payload.related_objects);
}

function renderDetail(object, relatedObjects) {
  const content = object.question_text || object.statement || object.problem || object.definition || object.content;
  detailEl.innerHTML = `
    <h3>${object.title}</h3>
    <div class="pill-row">
      <span class="pill type">${object.object_type}</span>
      <span class="pill">${object.chapter_name}</span>
      <span class="pill">${object.status}</span>
    </div>
    <div class="detail-block">
      <h4>核心内容</h4>
      <p>${escapeHtml(content || "暂无内容")}</p>
    </div>
    <div class="detail-block">
      <h4>前置知识</h4>
      <p>${object.prerequisites?.length ? object.prerequisites.join("、") : "无"}</p>
    </div>
    <div class="detail-block">
      <h4>关键词</h4>
      <p>${object.keywords?.join("、") || "无"}</p>
    </div>
    <div class="detail-block">
      <h4>关联对象</h4>
      <ul>${relatedObjects.map((item) => `<li>${item.title} · ${item.object_type}</li>`).join("") || "<li>暂无</li>"}</ul>
    </div>
  `;
}

function renderEvidence(paths) {
  evidenceEl.innerHTML = "";
  if (!paths.length) {
    evidenceEl.innerHTML = "<li>暂无证据链。</li>";
    return;
  }
  paths.forEach((path) => {
    const item = document.createElement("li");
    item.textContent = path;
    evidenceEl.appendChild(item);
  });
}

function renderGraph(graph) {
  while (graphCanvas.firstChild) graphCanvas.removeChild(graphCanvas.firstChild);
  const nodes = graph.nodes || [];
  const edges = graph.edges || [];
  if (!nodes.length) return;

  const width = 640;
  const height = 420;
  const centerX = width / 2;
  const centerY = height / 2;
  const radius = Math.min(150, 40 + nodes.length * 12);

  const positions = new Map();
  nodes.forEach((node, index) => {
    const angle = (Math.PI * 2 * index) / Math.max(nodes.length, 1);
    const x = centerX + radius * Math.cos(angle);
    const y = centerY + radius * Math.sin(angle);
    positions.set(node.id, { x, y });
  });

  edges.forEach((edge) => {
    const source = positions.get(edge.source);
    const target = positions.get(edge.target);
    if (!source || !target) return;
    const line = svg("line", {
      x1: source.x,
      y1: source.y,
      x2: target.x,
      y2: target.y,
      stroke: "rgba(15, 118, 110, 0.35)",
      "stroke-width": "2",
    });
    graphCanvas.appendChild(line);

    const label = svg("text", {
      x: (source.x + target.x) / 2,
      y: (source.y + target.y) / 2 - 6,
      fill: "#0f766e",
      "font-size": "12",
      "text-anchor": "middle",
    });
    label.textContent = edge.type;
    graphCanvas.appendChild(label);
  });

  nodes.forEach((node) => {
    const position = positions.get(node.id);
    const circle = svg("circle", {
      cx: position.x,
      cy: position.y,
      r: node.type === "Question" ? 26 : 22,
      fill: node.type === "Question" ? "#f59e0b" : node.type === "KnowledgePoint" ? "#0f766e" : "#1f2a30",
      opacity: "0.9",
    });
    graphCanvas.appendChild(circle);

    const label = svg("text", {
      x: position.x,
      y: position.y + 4,
      fill: "white",
      "font-size": "11",
      "text-anchor": "middle",
    });
    label.textContent = node.label.length > 8 ? `${node.label.slice(0, 8)}…` : node.label;
    graphCanvas.appendChild(label);
  });
}

function svg(tag, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  return node;
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

window.addEventListener("load", async () => {
  const [firstDemo] = window.__FA_KG_BOOTSTRAP__.demoQueries;
  if (firstDemo) {
    queryInput.value = firstDemo.query_text;
    chapterSelect.value = firstDemo.chapter_filter || "";
    await runSearch(firstDemo.query_text, chapterSelect.value, "");
  }
});
