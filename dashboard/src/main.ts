import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import "./style.css";

type Json = Record<string, unknown>;

type GraphNode = {
  id: string;
  label: string;
  domain: string;
  source_kind: string;
  representation_family: string;
  node_type: string;
  learning_value: number;
  transfer_value: number;
  prototype_key?: string | null;
  abstraction_id?: string | null;
  x: number;
  y: number;
  z: number;
  support?: number;
};

type GraphEdge = {
  source: string;
  target: string;
  edge_type: string;
  strength: number;
};

type GraphPayload = {
  nodes: GraphNode[];
  edges: GraphEdge[];
  stats: Json;
};

type AppState = {
  status: Json | null;
  daemon: Json | null;
  dashboard: Json | null;
  health: Json | null;
  logs: Json | null;
  graph: GraphPayload | null;
  lastDashboardFetchAt: number;
  lastGraphFetchAt: number;
};

type GraphRuntime = {
  dispose: () => void;
};

const API_TIMEOUT_MS = 4000;
const FULL_DASHBOARD_INTERVAL_MS = 15000;
const GRAPH_INTERVAL_MS = 30000;
const REFRESH_INTERVAL_MS = 6000;
const API_BASE = "";

const state: AppState = {
  status: null,
  daemon: null,
  dashboard: null,
  health: null,
  logs: null,
  graph: null,
  lastDashboardFetchAt: 0,
  lastGraphFetchAt: 0,
};

let refreshInFlight = false;
let graphRuntime: GraphRuntime | null = null;

function qs<T extends HTMLElement>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`Missing node: ${selector}`);
  return node;
}

function escapeHtml(value: unknown): string {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

async function fetchJson<T = Json>(path: string, timeoutMs = API_TIMEOUT_MS): Promise<T | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      signal: controller.signal,
      cache: "no-store",
    });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return (await response.json()) as T;
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}

async function post(path: string): Promise<void> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    cache: "no-store",
  });
  if (!response.ok) throw new Error(await response.text());
}

function num(value: unknown, fallback = "—"): string {
  if (typeof value === "number") return value.toLocaleString();
  if (typeof value === "string" && value.length > 0) return value;
  return fallback;
}

function fixed(value: unknown, digits = 2, fallback = "—"): string {
  if (typeof value === "number") return value.toFixed(digits);
  return fallback;
}

function pct(value: unknown, digits = 1): string {
  if (typeof value !== "number") return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

function badge(label: string, tone: "green" | "amber" | "red"): string {
  return `<span class="badge ${tone}">${escapeHtml(label)}</span>`;
}

function metric(label: string, value: string, hint?: string): string {
  return `<div class="metric">
    <div class="label">${escapeHtml(label)}</div>
    <div class="value">${value}</div>
    ${hint ? `<div class="hint">${escapeHtml(hint)}</div>` : ""}
  </div>`;
}

function row(label: string, value: string): string {
  return `<div class="row"><span class="label">${escapeHtml(label)}</span><span class="value">${value}</span></div>`;
}

function pill(label: string, tone = "neutral"): string {
  return `<span class="pill ${tone}">${escapeHtml(label)}</span>`;
}

function panel(
  title: string,
  tone: "green" | "amber" | "red",
  body: string,
  spanClass: string,
  summary: string,
): string {
  return `<section class="panel ${spanClass}">
    <div class="panel-header">
      <div class="panel-title">${escapeHtml(title)}</div>
      ${badge(summary, tone)}
    </div>
    <div class="panel-body">${body}</div>
  </section>`;
}

function renderStack(items: string[], emptyLabel = "No data yet."): string {
  if (items.length === 0) return `<div class="empty">${escapeHtml(emptyLabel)}</div>`;
  return `<div class="stack-list">${items.join("")}</div>`;
}

function renderShell() {
  qs("#app").innerHTML = `
    <div class="shell">
      <header class="topbar">
        <div class="brand">
          <h1>SARE-RS</h1>
          <div class="brand-tag">Rust<br/>Mind</div>
        </div>
        <div class="headline-stats" id="headline-stats"></div>
      </header>
      <main class="content" id="content"></main>
    </div>
  `;
}

function renderDomainRates(domainRates: Json[]): string {
  if (domainRates.length === 0) return `<div class="empty">Loading domain rates...</div>`;
  return `<div class="mini-table">
    <div class="mini-head">
      <span>Domain</span><span>Total</span><span>Rate</span><span>Status</span>
    </div>
    ${domainRates
      .slice(0, 10)
      .map(
        (row) => `<div class="mini-row">
          <span>${escapeHtml(row.domain)}</span>
          <span class="mono">${num(row.total)}</span>
          <span class="mono">${pct(row.solve_rate)}</span>
          <span>${pill(String(row.status ?? "—"), row.status === "mastered" ? "green" : "amber")}</span>
        </div>`,
      )
      .join("")}
  </div>`;
}

function renderHotspots(hotspots: Json[]): string {
  return renderStack(
    hotspots.slice(0, 6).map(
      (hotspot) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(`${num(hotspot.count)}x`, "amber")}
          ${pill(String(hotspot.domain ?? "unknown"), "neutral")}
          ${pill(`F ${num(hotspot.failed)}`, "red")}
          ${pill(`S ${num(hotspot.solved)}`, "green")}
        </div>
        <div class="stack-title">${escapeHtml(hotspot.expression ?? "—")}</div>
      </div>`,
    ),
    "No replay hotspots.",
  );
}

function renderWorkspaceWinners(winners: Json[]): string {
  return renderStack(
    winners.slice(0, 6).map(
      (winner) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(winner.module ?? "module"), "neutral")}
          ${winner.domain ? pill(String(winner.domain), "green") : ""}
          ${pill(String(winner.source_kind ?? "source"), "amber")}
        </div>
        <div class="stack-title">${escapeHtml(
          (winner.content as Json | undefined)?.focus_key ??
            (winner.content as Json | undefined)?.domain ??
            (winner.content as Json | undefined)?.goal_id ??
            "winner",
        )}</div>
        <div class="stack-meta">score ${fixed(winner.score, 3)}</div>
      </div>`,
    ),
    "No workspace winners yet.",
  );
}

function renderWorkingMemory(items: Json[], focusExpression: unknown): string {
  const header = focusExpression
    ? `<div class="summary-note">${escapeHtml(focusExpression)}</div>`
    : "";
  const body = renderStack(
    items.slice(0, 8).map(
      (item) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(item.kind ?? "item"), "neutral")}
          ${item.domain ? pill(String(item.domain), "green") : ""}
          ${pill(String(item.source ?? "source"), "amber")}
        </div>
        <div class="stack-title">${escapeHtml(item.summary ?? item.key ?? "memory item")}</div>
        <div class="stack-meta">salience ${fixed(item.salience, 2)}</div>
      </div>`,
    ),
    "No working-memory items.",
  );
  return `${header}${body}`;
}

function renderActiveAbstractions(active: Json[]): string {
  return renderStack(
    active.slice(0, 6).map(
      (item) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(item.kind ?? "abstraction"), "green")}
          ${pill(String(item.domain ?? "domain"), "neutral")}
          ${pill(String(item.representation_family ?? "rep"), "amber")}
        </div>
        <div class="stack-title">${escapeHtml(item.id ?? "abstraction")}</div>
        <div class="stack-meta">reuse ${num(item.reuse_count)} • transfer ${pct(item.transfer_pass_rate)} • retention ${pct(item.retention_pass_rate)}</div>
      </div>`,
    ),
    "No active abstractions yet.",
  );
}

function renderPrototypeList(prototypes: Json[]): string {
  return renderStack(
    prototypes.slice(0, 6).map(
      (item) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(item.domain ?? "domain"), "neutral")}
          ${pill(String(item.representation_family ?? "rep"), "amber")}
        </div>
        <div class="stack-title">${escapeHtml(
          ((item.keywords as unknown[])?.slice?.(0, 5)?.join(", ") as string) ?? "prototype",
        )}</div>
        <div class="stack-meta">support ${num(item.support)} • transfer ${fixed(item.transfer_value, 2)} • learn ${fixed(item.learning_value, 2)}</div>
      </div>`,
    ),
    "No latent prototypes.",
  );
}

function renderPredictionLedger(predictionLedger: Json): string {
  const latest = ((predictionLedger.latest as unknown[]) ?? []) as Json[];
  const header = `<div class="metric-grid">
    ${metric("Rows", num(predictionLedger.count, "0"))}
    ${metric("High Surprise", num(predictionLedger.high_surprise_count, "0"))}
    ${metric("Linked", num(predictionLedger.linked_count, "0"))}
    ${metric("Linked Solved", num(predictionLedger.linked_solved_count, "0"))}
  </div>`;
  const latestRows = renderStack(
    latest.slice(0, 4).map(
      (item) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(item.domain ?? "domain"), "neutral")}
          ${pill(item.solved ? "solved" : "failed", item.solved ? "green" : "red")}
          ${pill(String(item.source_kind ?? "source"), "amber")}
        </div>
        <div class="stack-title">${escapeHtml(item.expression ?? "event")}</div>
        <div class="stack-meta">surprise ${fixed(item.surprise, 2)}</div>
      </div>`,
    ),
    "No prediction-ledger rows.",
  );
  return `${header}<div style="height:12px"></div>${latestRows}`;
}

function embedderTone(backend: string): "green" | "amber" | "red" {
  if (backend.startsWith("dense:")) return "green";
  if (backend.startsWith("fallback:")) return "amber";
  return "red";
}

function embedderDevice(backend: string): string {
  const parts = backend.split(":");
  if (parts.length >= 3) return parts[parts.length - 1].toUpperCase();
  return "—";
}

function renderAgents(agents: Json[], semanticStats: Json, embedder: Json): string {
  const backend = String(embedder.backend ?? semanticStats.semantic_backend ?? "unknown");
  const snapshotBackend = String(embedder.snapshot_backend ?? "unknown");
  const denseReady = Boolean(embedder.dense_ready);
  const docs = embedder.docs ?? semanticStats.total_docs;
  const indexSize = embedder.index_size ?? semanticStats.index_size;
  const snapshotCreatedAt =
    typeof embedder.snapshot_created_at === "string" && embedder.snapshot_created_at.length > 0
      ? embedder.snapshot_created_at
      : "—";
  const metrics = `<div class="metric-grid">
    ${metric("Docs", num(docs, "0"))}
    ${metric("Index", num(indexSize, "0"))}
    ${metric("Prototypes", num(semanticStats.prototype_count, "0"))}
    ${metric("Avg Transfer", fixed(semanticStats.avg_transfer_value, 2), "semantic index")}
    ${metric("Dense Ready", denseReady ? "YES" : "NO", backend)}
    ${metric("Vec Dim", num(embedder.dim, "0"))}
  </div>`;
  const embedderRows = `<div class="rows">
    ${row("Backend", `<span class="mono">${escapeHtml(backend)}</span>`)}
    ${row("Device", embedderDevice(backend))}
    ${row("Snapshot", `<span class="mono">${escapeHtml(snapshotBackend)}</span>`)}
    ${row("Persisted", `<span class="mono">${escapeHtml(snapshotCreatedAt)}</span>`)}
  </div>`;
  const list = renderStack(
    agents.slice(0, 5).map(
      (agent) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(agent.agent ?? "agent"), "green")}
          ${pill(String(agent.focus ?? "focus"), "neutral")}
        </div>
        <div class="stack-meta">confidence ${fixed(agent.confidence, 2)}</div>
      </div>`,
    ),
    "No active agents.",
  );
  return `${metrics}<div style="height:12px"></div>${embedderRows}<div style="height:12px"></div>${list}`;
}

function renderWorkerSupervision(workerSupervision: Json): string {
  const statuses = ((workerSupervision.status as unknown[]) ?? []) as Json[];
  return renderStack(
    statuses.slice(0, 7).map(
      (item) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(item.worker ?? "worker"), "neutral")}
          ${pill(String(item.status ?? "unknown"), item.status === "degraded" ? "red" : "green")}
          ${pill(`P ${num(item.pending, "0")}`, "amber")}
          ${pill(`R ${num(item.running, "0")}`, "green")}
        </div>
        <div class="stack-meta">failures ${num(item.consecutive_failures, "0")} • useful ${escapeHtml(String(item.last_useful_output_at ?? "—"))}</div>
      </div>`,
    ),
    "No worker supervision snapshot yet.",
  );
}

function renderFrontierQuality(frontierQuality: Json, activeByDomain: Json[]): string {
  const metrics = `<div class="metric-grid">
    ${metric("Unique Seeds", num(frontierQuality.unique_solved_seeds, "0"))}
    ${metric("Domain Spread", num(frontierQuality.recent_domain_spread, "0"))}
    ${metric("Transfer Pairs", num(frontierQuality.verified_transfer_pairs, "0"))}
    ${metric("Far Transfer", num(frontierQuality.far_transfer_count, "0"))}
  </div>`;
  const body = renderStack(
    activeByDomain.slice(0, 6).map(
      (item) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(item.domain ?? "domain"), "neutral")}
          ${pill(`Abs ${num(item.count, "0")}`, "green")}
        </div>
      </div>`,
    ),
    "No active abstraction spread yet.",
  );
  return `${metrics}<div style="height:12px"></div>
    <div class="rows">
      ${row("Duplicate Ratio", fixed(frontierQuality.duplicate_ratio, 3))}
      ${row("Hotspots", num(frontierQuality.hotspot_count, "0"))}
      ${row("Unique Evidence", fixed((frontierQuality.unique_evidence as Json | undefined)?.score, 3))}
    </div>
    <div style="height:12px"></div>${body}`;
}

function renderRoadmap(roadmap: Json): string {
  const stages = ((roadmap.stages as unknown[]) ?? []) as Json[];
  const header = `<div class="metric-grid">
    ${metric("Overall", fixed(roadmap.overall_score, 2))}
    ${metric("Stages", num(stages.length, "0"))}
  </div>`;
  const body = renderStack(
    stages.map(
      (stage) => `<div class="stack-item">
        <div class="stack-top">
          ${pill(String(stage.id ?? "stage"), "neutral")}
          ${pill(String(stage.status ?? "unknown"), stage.passed ? "green" : "amber")}
        </div>
        <div class="stack-meta">score ${fixed(stage.score, 2)}</div>
        <div class="stack-title">${escapeHtml(stage.next_milestone ?? "—")}</div>
        <div class="stack-meta">${escapeHtml(((stage.blockers as unknown[]) ?? []).slice(0, 2).join(" • ") || "No blockers recorded.")}</div>
      </div>`,
    ),
    "No AGI roadmap status yet.",
  );
  return `${header}<div style="height:12px"></div>${body}`;
}

function renderSemanticGraphPanel(graph: GraphPayload | null): string {
  if (!graph) {
    return `<div class="empty">Graph data is not loaded yet.</div>`;
  }
  const domains = [...new Set(graph.nodes.map((node) => node.domain))].sort();
  const nodeTypes = [...new Set(graph.nodes.map((node) => node.node_type))].sort();
  return `
    <div class="metric-grid">
      ${metric("Sampled Docs", num(graph.stats.sampled_docs, "0"))}
      ${metric("Prototypes", num(graph.stats.prototypes, "0"))}
      ${metric("Active Abs", num(graph.stats.active_abstractions, "0"))}
      ${metric("X-Domain Edges", pct(graph.stats.cross_domain_edge_ratio, 0))}
      ${metric("Far-Linked", num(graph.stats.far_transfer_linked_abstractions, "0"))}
      ${metric("Avg Similarity", fixed(graph.stats.average_neighbor_similarity, 2))}
    </div>
    <div style="height:12px"></div>
    <div class="graph-toolbar">
      <label>
        Domain
        <select id="graph-domain-filter">
          <option value="all">All</option>
          ${domains
            .map((domain) => `<option value="${escapeHtml(domain)}">${escapeHtml(domain)}</option>`)
            .join("")}
        </select>
      </label>
      <label>
        Node Type
        <select id="graph-node-filter">
          <option value="all">All</option>
          ${nodeTypes
            .map((type) => `<option value="${escapeHtml(type)}">${escapeHtml(type)}</option>`)
            .join("")}
        </select>
      </label>
      <label class="toggle"><input type="checkbox" id="graph-show-neighbors" checked /> Neighbors</label>
      <label class="toggle"><input type="checkbox" id="graph-show-prototypes" checked /> Prototypes</label>
      <label class="toggle"><input type="checkbox" id="graph-show-abstractions" checked /> Abstractions</label>
    </div>
    <div class="graph-layout">
      <div class="graph-canvas" id="semantic-graph-canvas"></div>
      <div class="graph-detail" id="semantic-graph-detail">Click a node for details.</div>
    </div>
  `;
}

function graphColor(seed: string): number {
  let hash = 2166136261;
  const value = String(seed || "unknown");
  for (let i = 0; i < value.length; i += 1) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const hue = hash % 360;
  const color = new THREE.Color();
  color.setHSL(hue / 360, 0.72, 0.55);
  return color.getHex();
}

function edgeColor(edgeType: string): number {
  if (edgeType === "prototype_member") return 0xb792ff;
  if (edgeType === "abstraction_link") return 0xffba49;
  return 0x14d8ff;
}

function disposeGraphRuntime() {
  graphRuntime?.dispose();
  graphRuntime = null;
}

function mountSemanticGraph() {
  disposeGraphRuntime();
  const container = document.getElementById("semantic-graph-canvas") as HTMLDivElement | null;
  const detail = document.getElementById("semantic-graph-detail") as HTMLDivElement | null;
  if (!container || !detail || !state.graph) return;

  const domainFilter =
    (document.getElementById("graph-domain-filter") as HTMLSelectElement | null)?.value ?? "all";
  const nodeTypeFilter =
    (document.getElementById("graph-node-filter") as HTMLSelectElement | null)?.value ?? "all";
  const showNeighbors =
    (document.getElementById("graph-show-neighbors") as HTMLInputElement | null)?.checked ?? true;
  const showPrototypes =
    (document.getElementById("graph-show-prototypes") as HTMLInputElement | null)?.checked ?? true;
  const showAbstractions =
    (document.getElementById("graph-show-abstractions") as HTMLInputElement | null)?.checked ??
    true;

  const nodes = state.graph.nodes.filter((node) => {
    if (domainFilter !== "all" && node.domain !== domainFilter) return false;
    if (nodeTypeFilter !== "all" && node.node_type !== nodeTypeFilter) return false;
    if (!showPrototypes && node.node_type === "prototype") return false;
    if (!showAbstractions && node.node_type === "abstraction") return false;
    return true;
  });
  const nodeIds = new Set(nodes.map((node) => node.id));
  const edges = state.graph.edges.filter((edge) => {
    if (!nodeIds.has(edge.source) || !nodeIds.has(edge.target)) return false;
    if (!showNeighbors && edge.edge_type === "nearest_neighbor") return false;
    if (!showPrototypes && edge.edge_type === "prototype_member") return false;
    if (!showAbstractions && edge.edge_type === "abstraction_link") return false;
    return true;
  });

  if (nodes.length === 0) {
    detail.innerHTML = "No nodes match the current filters.";
    return;
  }

  const width = container.clientWidth || 900;
  const height = container.clientHeight || 460;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(55, width / height, 0.1, 2000);
  camera.position.set(0, 0, 180);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.setSize(width, height);
  container.innerHTML = "";
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;

  scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const keyLight = new THREE.DirectionalLight(0xffffff, 0.8);
  keyLight.position.set(40, 60, 80);
  scene.add(keyLight);

  const nodeLookup = new Map(nodes.map((node) => [node.id, node]));
  const meshes: THREE.Object3D[] = [];
  for (const node of nodes) {
    const size =
      node.node_type === "prototype" ? 3.8 : node.node_type === "abstraction" ? 3.4 : 2.2;
    const geometry =
      node.node_type === "prototype"
        ? new THREE.OctahedronGeometry(size, 0)
        : node.node_type === "abstraction"
          ? new THREE.BoxGeometry(size, size, size)
          : new THREE.SphereGeometry(size, 14, 14);
    const material = new THREE.MeshStandardMaterial({
      color: graphColor(node.domain),
      metalness: 0.15,
      roughness: 0.4,
      emissive: node.node_type === "abstraction" ? 0x332200 : 0x000000,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(node.x * 2, node.y * 2, node.z * 2);
    mesh.userData = node;
    scene.add(mesh);
    meshes.push(mesh);
  }

  for (const edge of edges) {
    const source = nodeLookup.get(edge.source);
    const target = nodeLookup.get(edge.target);
    if (!source || !target) continue;
    const material = new THREE.LineBasicMaterial({
      color: edgeColor(edge.edge_type),
      transparent: true,
      opacity: Math.min(0.9, Math.max(0.12, edge.strength * 0.8)),
    });
    const geometry = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(source.x * 2, source.y * 2, source.z * 2),
      new THREE.Vector3(target.x * 2, target.y * 2, target.z * 2),
    ]);
    scene.add(new THREE.Line(geometry, material));
  }

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let frameId = 0;

  const describeNode = (node: GraphNode, mode: string) => {
    detail.innerHTML = `
      <div class="stack-top">
        ${pill(mode, "neutral")}
        ${pill(node.node_type, node.node_type === "abstraction" ? "amber" : "green")}
        ${pill(node.domain, "neutral")}
      </div>
      <div class="graph-detail-title">${escapeHtml(node.label)}</div>
      <div class="rows">
        ${row("Source", escapeHtml(node.source_kind))}
        ${row("Rep", escapeHtml(node.representation_family))}
        ${row("Learn", fixed(node.learning_value, 2))}
        ${row("Transfer", fixed(node.transfer_value, 2))}
        ${row("Prototype", `<span class="mono">${escapeHtml(node.prototype_key ?? "—")}</span>`)}
      </div>
    `;
  };

  const onPointerMove = (event: PointerEvent) => {
    const bounds = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
    pointer.y = -((event.clientY - bounds.top) / bounds.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(meshes, false);
    if (hits.length > 0) {
      describeNode(hits[0].object.userData as GraphNode, "Hover");
    }
  };

  const onClick = (event: MouseEvent) => {
    const bounds = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
    pointer.y = -((event.clientY - bounds.top) / bounds.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(meshes, false);
    if (hits.length > 0) {
      describeNode(hits[0].object.userData as GraphNode, "Pinned");
    }
  };

  renderer.domElement.addEventListener("pointermove", onPointerMove);
  renderer.domElement.addEventListener("click", onClick);

  const animate = () => {
    frameId = window.requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  };
  animate();

  graphRuntime = {
    dispose: () => {
      window.cancelAnimationFrame(frameId);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("click", onClick);
      controls.dispose();
      scene.traverse((object) => {
        const mesh = object as THREE.Mesh;
        if (mesh.geometry) mesh.geometry.dispose?.();
        const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(material)) {
          material.forEach((item) => item.dispose?.());
        } else {
          material?.dispose?.();
        }
      });
      renderer.dispose();
      container.innerHTML = "";
    },
  };
}

function bindGraphControls() {
  for (const id of [
    "graph-domain-filter",
    "graph-node-filter",
    "graph-show-neighbors",
    "graph-show-prototypes",
    "graph-show-abstractions",
  ]) {
    const element = document.getElementById(id);
    element?.addEventListener("change", () => {
      mountSemanticGraph();
    });
  }
}

function renderApp() {
  const headline = qs("#headline-stats");
  const content = qs("#content");

  headline.innerHTML = [
    `<div class="headline-stat"><div class="label">Online</div><div class="value online">${state.health ? "ONLINE" : "LOADING"}</div></div>`,
    `<div class="headline-stat"><div class="label">Daemon</div><div class="value">${state.daemon?.running ? "RUNNING" : state.daemon ? "STOPPED" : "LOADING"}</div></div>`,
    `<div class="headline-stat"><div class="label">Episodes</div><div class="value">${num((state.status?.episodes as Json | undefined)?.total, "Loading")}</div></div>`,
    `<div class="headline-stat"><div class="label">Solve Rate</div><div class="value">${pct((state.status?.episodes as Json | undefined)?.solve_rate)}</div></div>`,
    `<div class="headline-stat"><div class="label">Phase</div><div class="value">${escapeHtml(String(state.status?.phase ?? "loading").toUpperCase())}</div></div>`,
  ].join("");

  const dashboardData = state.dashboard ?? {};
  const learningAudit = (dashboardData.learning_audit as Json | undefined) ?? {};
  const truthGate = (learningAudit.truth_gate as Json | undefined) ?? {};
  const replay = (dashboardData.replay as Json | undefined) ?? {};
  const generalization = (dashboardData.generalization as Json | undefined) ?? {};
  const generalizationHealth = (generalization.generalization_health as Json | undefined) ?? {};
  const abstractions = (generalization.abstractions as Json | undefined) ?? {};
  const byStatus = (abstractions.by_status as Json | undefined) ?? {};
  const transferOps =
    ((generalization.transfer_opportunities as Json | undefined)?.by_status as Json | undefined) ??
    {};
  const taskFlow = (generalization.task_flow as Json | undefined) ?? {};
  const predictionLedger = (dashboardData.prediction_ledger as Json | undefined) ?? {};
  const domainRates = ((dashboardData.domain_rates as unknown[]) ?? []) as Json[];
  const workingMemory = (dashboardData.working_memory as Json | undefined) ?? {};
  const workspace = (dashboardData.workspace as Json | undefined) ?? {};
  const runtimeIntel = (dashboardData.runtime_intelligence as Json | undefined) ?? {};
  const semanticStats =
    ((runtimeIntel.semantic_memory as Json | undefined)?.stats as Json | undefined) ?? {};
  const embedderTracking =
    ((runtimeIntel.semantic_memory as Json | undefined)?.embedder as Json | undefined) ?? {};
  const latentPrototypes =
    (((runtimeIntel.latent_memory as Json | undefined)?.prototypes as unknown[]) ?? []) as Json[];
  const agents = ((runtimeIntel.agents as unknown[]) ?? []) as Json[];
  const workerSupervision = (dashboardData.worker_supervision as Json | undefined) ?? {};
  const frontierQuality = (dashboardData.frontier_quality as Json | undefined) ?? {};
  const agiRoadmap = (dashboardData.agi_roadmap_status as Json | undefined) ?? {};
  const activeByDomain = ((generalization.active_by_domain as unknown[]) ?? []) as Json[];
  const events = ((state.logs?.events as unknown[]) ?? []).slice(0, 12) as Json[];

  const panels: string[] = [];
  panels.push(
    panel(
      "System",
      state.daemon?.running ? "green" : "amber",
      `<div class="metric-grid">
        ${metric("Facts", num((state.status?.knowledge as Json | undefined)?.facts, "Loading"))}
        ${metric("Domains", num((state.status?.knowledge as Json | undefined)?.domains, "Loading"))}
        ${metric("Grounded", num((state.status?.grounding as Json | undefined)?.verified, "Loading"))}
        ${metric("Held-out", fixed(learningAudit.heldout_pass_rate, 2), "latest audit")}
      </div>`,
      "span-3",
      state.daemon?.running ? "live" : "idle",
    ),
  );
  panels.push(
    panel(
      "Daemon",
      state.daemon?.running ? "green" : "red",
      `<div class="rows">
        ${row("PID", num(state.daemon?.pid, "Loading"))}
        ${row("Status", escapeHtml(String(state.daemon?.status ?? "loading")))}
        ${row("Phase", escapeHtml(String(state.daemon?.phase ?? "—")))}
        ${row("Seen", num(state.daemon?.last_seen_seconds, "—"))}
      </div>
      <div style="height:12px"></div>
      <div class="actions">
        <button class="button" id="start-daemon" ${state.daemon?.running ? "disabled" : ""}>Start</button>
        <button class="button" id="stop-daemon" ${state.daemon?.running ? "" : "disabled"}>Stop</button>
      </div>`,
      "span-3",
      state.daemon?.running ? "running" : "stopped",
    ),
  );
  panels.push(
    panel(
      "Learning Health",
      truthGate.passed ? "green" : "amber",
      `<div class="metric-grid">
        ${metric("Truth", fixed(truthGate.score, 2, "Loading"))}
        ${metric("Transfer", pct((truthGate.verified_transfer as Json | undefined)?.score))}
        ${metric("Grounded", pct((truthGate.grounded_learning as Json | undefined)?.score))}
        ${metric("Replay", pct((truthGate.repeated_expression_leak as Json | undefined)?.score))}
      </div>
      <div style="height:12px"></div>
      <div class="summary-note">${escapeHtml(((truthGate.reasons as unknown[]) ?? []).join(" • ") || "No truth-gate reasons recorded.")}</div>`,
      "span-3",
      String(truthGate.status ?? (state.dashboard ? "partial" : "loading")),
    ),
  );
  panels.push(
    panel(
      "Generalization",
      Number(generalizationHealth.active_count ?? 0) > 0 ? "green" : "amber",
      `<div class="metric-grid">
        ${metric("Candidate", num(byStatus.candidate, state.dashboard ? "0" : "Loading"))}
        ${metric("TransferQueued", num(byStatus.transfer_queued, state.dashboard ? "0" : "Loading"))}
        ${metric("Active", num(byStatus.active, state.dashboard ? "0" : "Loading"))}
        ${metric("Opp Pending", num(transferOps.pending, state.dashboard ? "0" : "Loading"))}
      </div>
      <div style="height:12px"></div>
      <div class="rows">
        ${row("Tasks Live", num(taskFlow.live, state.dashboard ? "0" : "Loading"))}
        ${row("Tasks Done", num(taskFlow.done, state.dashboard ? "0" : "Loading"))}
        ${row("Health", fixed(generalizationHealth.score, 2, "Loading"))}
      </div>`,
      "span-3",
      "phase 3",
    ),
  );
  panels.push(
    panel(
      "Replay Hotspots",
      "amber",
      renderHotspots(((replay.top_hotspots as unknown[]) ?? []) as Json[]),
      "span-6",
      `${num((truthGate.repeated_expression_leak as Json | undefined)?.hotspot_count, "0")} hotspots`,
    ),
  );
  panels.push(panel("Domain Rates", "green", renderDomainRates(domainRates), "span-6", `${domainRates.length} domains`));
  panels.push(
    panel(
      "Working Memory",
      "green",
      renderWorkingMemory(((workingMemory.items as unknown[]) ?? []) as Json[], workingMemory.focus_expression),
      "span-6",
      `${num(workingMemory.total_salience, "0")} salience`,
    ),
  );
  panels.push(
    panel(
      "Workspace Winners",
      "green",
      renderWorkspaceWinners(((workspace.recent_winners as unknown[]) ?? []) as Json[]),
      "span-6",
      "recent focus",
    ),
  );
  panels.push(
    panel(
      "Worker Supervision",
      "green",
      renderWorkerSupervision(workerSupervision),
      "span-6",
      `${num((((workerSupervision.status as unknown[]) ?? []) as unknown[]).length, "0")} workers`,
    ),
  );
  panels.push(
    panel(
      "Frontier Quality",
      "amber",
      renderFrontierQuality(frontierQuality, activeByDomain),
      "span-6",
      `${num(frontierQuality.unique_solved_seeds, "0")} seeds`,
    ),
  );
  panels.push(
    panel(
      "AGI Roadmap",
      "amber",
      renderRoadmap(agiRoadmap),
      "span-6",
      `${fixed(agiRoadmap.overall_score, 2, "0.00")} overall`,
    ),
  );
  panels.push(
    panel(
      "Active Abstractions",
      "green",
      renderActiveAbstractions(((abstractions.active as unknown[]) ?? []) as Json[]),
      "span-6",
      `${num(byStatus.active, "0")} active`,
    ),
  );
  panels.push(
    panel(
      "Semantic Memory",
      embedderTone(String(embedderTracking.backend ?? semanticStats.semantic_backend ?? "unknown")),
      `${renderAgents(agents, semanticStats, embedderTracking)}<div style="height:12px"></div>${renderPrototypeList(latentPrototypes)}`,
      "span-6",
      String(
        embedderTracking.backend ??
          semanticStats.semantic_backend ??
          `${num(semanticStats.total_docs, "0")} docs`,
      ),
    ),
  );
  panels.push(
    panel(
      "Prediction Ledger",
      "amber",
      renderPredictionLedger(predictionLedger),
      "span-6",
      `${num(predictionLedger.high_surprise_count, "0")} surprise`,
    ),
  );
  panels.push(
    panel(
      "Semantic Graph",
      state.graph ? "green" : "amber",
      renderSemanticGraphPanel(state.graph),
      "span-12",
      state.graph ? String(state.graph.stats.backend ?? "graph") : "loading",
    ),
  );

  const activityBody =
    events.length > 0
      ? `<div class="event-list">${events
          .map((event) => {
            const kind = String(event.event ?? "—").toUpperCase();
            const statusClass = kind === "SOLVED" ? "solved" : kind === "FAILED" ? "failed" : "";
            return `<div class="event">
              <span class="muted">${escapeHtml(String(event.ts ?? "").slice(11, 19) || "—")}</span>
              <span class="${statusClass}">${escapeHtml(kind)}</span>
              <span class="muted">${escapeHtml(String(event.domain ?? "—"))}</span>
              <span>${escapeHtml(String(event.problem ?? "").slice(0, 84))}</span>
              <span class="muted">${num(event.steps, "0")}s</span>
            </div>`;
          })
          .join("")}</div>`
      : `<div class="empty">${state.logs ? "No recent events." : "Loading recent events..."}</div>`;
  panels.push(panel("Live Activity", "green", activityBody, "span-12", `${events.length} events`));

  content.innerHTML = panels.join("");

  document.getElementById("start-daemon")?.addEventListener("click", async () => {
    await post("/api/daemon/start");
    state.lastDashboardFetchAt = 0;
    await refresh();
  });
  document.getElementById("stop-daemon")?.addEventListener("click", async () => {
    await post("/api/daemon/stop");
    state.lastDashboardFetchAt = 0;
    await refresh();
  });
  bindGraphControls();
  mountSemanticGraph();
}

async function refresh() {
  if (refreshInFlight) return;
  refreshInFlight = true;
  try {
    const daemon = await fetchJson("/api/daemon/status", 2500);
    if (daemon) {
      state.daemon = daemon;
      renderApp();
    }

    const status = await fetchJson("/api/mind/status", 3000);
    if (status) {
      state.status = status;
      renderApp();
    }

    const health = await fetchJson("/api/health", 2000);
    if (health) {
      state.health = health;
      renderApp();
    }

    const logs = await fetchJson("/api/logs", 3000);
    if (logs) {
      state.logs = logs;
      renderApp();
    }

    if (Date.now() - state.lastDashboardFetchAt >= FULL_DASHBOARD_INTERVAL_MS) {
      const dashboard = await fetchJson("/api/intelligence/learning-dashboard", 6000);
      if (dashboard) {
        state.dashboard = dashboard;
        state.lastDashboardFetchAt = Date.now();
        renderApp();
      }
    }

    if (Date.now() - state.lastGraphFetchAt >= GRAPH_INTERVAL_MS) {
      const graph = await fetchJson<GraphPayload>("/api/semantic/graph", 15000);
      if (graph) {
        state.graph = graph;
        state.lastGraphFetchAt = Date.now();
        renderApp();
      }
    }
  } finally {
    refreshInFlight = false;
  }
}

renderShell();
renderApp();
void refresh();
window.setInterval(() => {
  void refresh();
}, REFRESH_INTERVAL_MS);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") {
    state.lastDashboardFetchAt = 0;
    state.lastGraphFetchAt = 0;
    void refresh();
  }
});
