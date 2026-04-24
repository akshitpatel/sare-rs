import { createServer } from "node:http";
import { createReadStream, existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { execFile, spawn } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DIST_DIR = path.join(__dirname, "dist");
const DB_PATH = path.join(__dirname, "..", "data", "sare.db");
const DAEMON_BIN = path.join(__dirname, "..", "target", "debug", "sare-cli");
const DAEMON_ARGS = ["daemon", "--db", DB_PATH, "--batch-size", "12", "--forever"];
const PORT = Number(process.env.PORT || 8081);

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".ico": "image/x-icon",
};

const cache = new Map();

function safeParseJson(raw, fallback) {
  try {
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function sendJson(res, payload, statusCode = 200) {
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "Access-Control-Allow-Origin": "*",
  });
  res.end(JSON.stringify(payload));
}

function sendNotFound(res) {
  sendJson(res, { error: "not_found" }, 404);
}

function normalizeStatusKey(value) {
  return String(value || "")
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .replace(/[\s-]+/g, "_")
    .toLowerCase();
}

async function withCache(key, ttlMs, loader) {
  const now = Date.now();
  const hit = cache.get(key);
  if (hit && hit.expiresAt > now) {
    return hit.value;
  }
  const value = await loader();
  cache.set(key, { value, expiresAt: now + ttlMs });
  return value;
}

function invalidateCache(...keys) {
  for (const key of keys) cache.delete(key);
}

async function sqliteJson(sql, maxBuffer = 16 * 1024 * 1024) {
  const { stdout } = await execFileAsync("/usr/bin/sqlite3", ["-json", DB_PATH, sql], {
    maxBuffer,
  });
  return stdout.trim() ? JSON.parse(stdout) : [];
}

async function sqliteText(sql, maxBuffer = 4 * 1024 * 1024) {
  const { stdout } = await execFileAsync("/usr/bin/sqlite3", [DB_PATH, sql], {
    maxBuffer,
  });
  return stdout.trim();
}

async function latestSnapshot(scope) {
  return withCache(`snapshot:${scope}`, 4000, async () => {
    const rows = await sqliteJson(
      `
        SELECT created_at, payload_json
        FROM learning_snapshots
        WHERE scope = '${scope.replace(/'/g, "''")}'
        ORDER BY id DESC
        LIMIT 1;
      `,
      32 * 1024 * 1024,
    );
    const row = rows[0];
    return {
      created_at: row?.created_at ?? null,
      payload: safeParseJson(row?.payload_json, {}),
    };
  });
}

async function latestSnapshotPayloadText(scope, maxBuffer = 128 * 1024 * 1024) {
  const escaped = scope.replace(/'/g, "''");
  const createdAt = await sqliteText(
    `
      SELECT created_at
      FROM learning_snapshots
      WHERE scope = '${escaped}'
      ORDER BY id DESC
      LIMIT 1;
    `,
    1024 * 1024,
  );
  const payloadJson = await sqliteText(
    `
      SELECT payload_json
      FROM learning_snapshots
      WHERE scope = '${escaped}'
      ORDER BY id DESC
      LIMIT 1;
    `,
    maxBuffer,
  );
  return {
    created_at: createdAt || null,
    payload: safeParseJson(payloadJson, {}),
  };
}

function stableHash(text) {
  const value = String(text || "");
  let hash = 2166136261;
  for (let i = 0; i < value.length; i += 1) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function fallbackPoint(seed) {
  const hash = stableHash(seed);
  const x = (((hash & 1023) / 1023) * 2 - 1) * 48;
  const y = ((((hash >> 10) & 1023) / 1023) * 2 - 1) * 48;
  const z = ((((hash >> 20) & 1023) / 1023) * 2 - 1) * 48;
  return { x, y, z };
}

function projectVector(vec, seed = "") {
  if (!Array.isArray(vec) || vec.length === 0) return fallbackPoint(seed);
  let x = 0;
  let y = 0;
  let z = 0;
  for (let i = 0; i < vec.length; i += 1) {
    const value = Number(vec[i] || 0);
    x += value * Math.sin((i + 1) * 0.73);
    y += value * Math.cos((i + 1) * 1.13);
    z += value * Math.sin((i + 1) * 1.97 + 0.5);
  }
  const scale = Math.sqrt(vec.length) || 1;
  return {
    x: Number(((x / scale) * 24).toFixed(3)),
    y: Number(((y / scale) * 24).toFixed(3)),
    z: Number(((z / scale) * 24).toFixed(3)),
  };
}

function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || a.length === 0) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const av = Number(a[i] || 0);
    const bv = Number(b[i] || 0);
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  if (normA <= 1e-12 || normB <= 1e-12) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function sampleDocsForGraph(entries, limit = 220) {
  const buckets = new Map();
  for (const entry of entries) {
    const domain = String(entry.domain || "unknown");
    const bucket = buckets.get(domain) || [];
    bucket.push(entry);
    buckets.set(domain, bucket);
  }
  for (const bucket of buckets.values()) {
    bucket.sort((a, b) => {
      const scoreA = Number(a.transfer_value || 0) + Number(a.learning_value || 0);
      const scoreB = Number(b.transfer_value || 0) + Number(b.learning_value || 0);
      return scoreB - scoreA || String(a.id).localeCompare(String(b.id));
    });
  }
  const domains = [...buckets.keys()].sort();
  const sampled = [];
  let progress = true;
  while (sampled.length < limit && progress) {
    progress = false;
    for (const domain of domains) {
      const bucket = buckets.get(domain);
      if (bucket && bucket.length > 0 && sampled.length < limit) {
        sampled.push(bucket.shift());
        progress = true;
      }
    }
  }
  return sampled;
}

function averagePoint(points, seed = "") {
  if (!points.length) return fallbackPoint(seed);
  const total = points.reduce(
    (acc, point) => {
      acc.x += Number(point.x || 0);
      acc.y += Number(point.y || 0);
      acc.z += Number(point.z || 0);
      return acc;
    },
    { x: 0, y: 0, z: 0 },
  );
  return {
    x: Number((total.x / points.length).toFixed(3)),
    y: Number((total.y / points.length).toFixed(3)),
    z: Number((total.z / points.length).toFixed(3)),
  };
}

async function semanticGraphPayload() {
  return withCache("semanticGraph", 30000, async () => {
    const snapshot = await latestSnapshotPayloadText("embeddings_index", 192 * 1024 * 1024);
    const state = snapshot.payload || {};
    const semanticIndex = state.semantic_index || {};
    const metadata = state.metadata || {};
    const prototypes = Array.isArray(state.prototypes) ? state.prototypes : [];
    const docEntries = Object.entries(metadata)
      .map(([id, meta]) => ({
        id,
        label: String(meta.snippet || id).slice(0, 120),
        domain: meta.domain || "unknown",
        source_kind: meta.source_kind || "unknown",
        representation_family: meta.representation_family || "unknown",
        learning_value: Number(meta.learning_value || 0),
        transfer_value: Number(meta.transfer_value || 0),
        prototype_key: meta.prototype_key || null,
        vector: semanticIndex[id],
      }))
      .filter((entry) => Array.isArray(entry.vector) && entry.vector.length >= 3);

    const sampledDocs = sampleDocsForGraph(docEntries, 220);
    const docNodes = sampledDocs.map((entry) => {
      const point = projectVector(entry.vector, entry.id);
      return {
        id: entry.id,
        label: entry.label,
        domain: entry.domain,
        source_kind: entry.source_kind,
        representation_family: entry.representation_family,
        node_type: "doc",
        learning_value: Number(entry.learning_value.toFixed(3)),
        transfer_value: Number(entry.transfer_value.toFixed(3)),
        prototype_key: entry.prototype_key,
        x: point.x,
        y: point.y,
        z: point.z,
      };
    });
    const docNodeMap = new Map(docNodes.map((node) => [node.id, node]));
    const prototypeNodes = prototypes
      .slice()
      .sort((a, b) => Number(b.support || 0) - Number(a.support || 0))
      .slice(0, 20)
      .map((prototype) => {
        const members = docNodes.filter((node) => node.prototype_key === prototype.key);
        const point = averagePoint(members, prototype.key);
        return {
          id: `prototype::${prototype.key}`,
          label: prototype.key,
          domain: prototype.domain_family || "unknown",
          source_kind: "prototype",
          representation_family: prototype.representation_family || "unknown",
          node_type: "prototype",
          learning_value: Number(Number(prototype.learning_value || 0).toFixed(3)),
          transfer_value: Number(Number(prototype.transfer_value || 0).toFixed(3)),
          prototype_key: prototype.key,
          x: point.x,
          y: point.y,
          z: point.z,
          support: Number(prototype.support || 0),
        };
      });

    const activeAbstractions = await sqliteJson(`
      SELECT id, domain, kind, representation_family, reuse_count, transfer_pass_rate
      FROM abstractions
      WHERE status = 'Active'
      ORDER BY reuse_count DESC, transfer_pass_rate DESC
      LIMIT 32;
    `);
    const abstractionNodes = activeAbstractions.map((row) => {
      const matchingDocs = docNodes.filter(
        (node) =>
          node.domain === row.domain &&
          node.representation_family === row.representation_family,
      );
      const point = averagePoint(matchingDocs, row.id);
      return {
        id: `abstraction::${row.id}`,
        label: row.id,
        domain: row.domain || "unknown",
        source_kind: "abstraction",
        representation_family: row.representation_family || "unknown",
        node_type: "abstraction",
        learning_value: Number(row.reuse_count || 0),
        transfer_value: Number(row.transfer_pass_rate || 0),
        prototype_key: `${row.domain}::${row.representation_family}`,
        abstraction_id: row.id,
        x: point.x,
        y: point.y,
        z: point.z,
      };
    });

    const edges = [];
    let crossDomainEdgeCount = 0;
    for (let i = 0; i < sampledDocs.length; i += 1) {
      const source = sampledDocs[i];
      const neighbors = [];
      for (let j = 0; j < sampledDocs.length; j += 1) {
        if (i === j) continue;
        const target = sampledDocs[j];
        const similarity = cosineSimilarity(source.vector, target.vector);
        if (similarity < 0.55) continue;
        neighbors.push({ id: target.id, similarity, domain: target.domain });
      }
      neighbors.sort((a, b) => b.similarity - a.similarity);
      for (const neighbor of neighbors.slice(0, 3)) {
        const edgeKey = [source.id, neighbor.id].sort().join("::");
        if (edges.some((edge) => edge.key === edgeKey)) continue;
        if (source.domain !== neighbor.domain) crossDomainEdgeCount += 1;
        edges.push({
          key: edgeKey,
          source: source.id,
          target: neighbor.id,
          edge_type: "nearest_neighbor",
          strength: Number(neighbor.similarity.toFixed(3)),
        });
      }
    }

    for (const node of docNodes) {
      if (!node.prototype_key) continue;
      const prototypeId = `prototype::${node.prototype_key}`;
      if (prototypeNodes.some((prototype) => prototype.id === prototypeId)) {
        edges.push({
          key: `${node.id}::${prototypeId}`,
          source: node.id,
          target: prototypeId,
          edge_type: "prototype_member",
          strength: 0.92,
        });
      }
    }

    for (const node of abstractionNodes) {
      const prototypeId = `prototype::${node.prototype_key}`;
      if (prototypeNodes.some((prototype) => prototype.id === prototypeId)) {
        edges.push({
          key: `${node.id}::${prototypeId}`,
          source: node.id,
          target: prototypeId,
          edge_type: "abstraction_link",
          strength: 0.96,
        });
      } else {
        const match = docNodes.find(
          (doc) =>
            doc.domain === node.domain &&
            doc.representation_family === node.representation_family,
        );
        if (match) {
          edges.push({
            key: `${node.id}::${match.id}`,
            source: node.id,
            target: match.id,
            edge_type: "abstraction_link",
            strength: 0.82,
          });
        }
      }
    }

    const farTransferLinkedAbstractionsRows = await sqliteJson(`
      SELECT COUNT(DISTINCT abstraction_id) AS count
      FROM transfer_opportunities
      WHERE status = 'verified'
        AND distance = 'Far'
        AND abstraction_id IS NOT NULL;
    `);
    return {
      nodes: [...docNodes, ...prototypeNodes, ...abstractionNodes],
      edges: edges.map(({ key, ...edge }) => edge),
      stats: {
        sampled_docs: docNodes.length,
        prototypes: prototypeNodes.length,
        active_abstractions: abstractionNodes.length,
        average_neighbor_similarity:
          edges.length > 0
            ? Number(
                (
                  edges
                    .filter((edge) => edge.edge_type === "nearest_neighbor")
                    .reduce((sum, edge) => sum + Number(edge.strength || 0), 0) /
                  Math.max(
                    1,
                    edges.filter((edge) => edge.edge_type === "nearest_neighbor").length,
                  )
                ).toFixed(3),
              )
            : 0,
        cross_domain_edge_ratio:
          edges.filter((edge) => edge.edge_type === "nearest_neighbor").length > 0
            ? Number(
                (
                  crossDomainEdgeCount /
                  edges.filter((edge) => edge.edge_type === "nearest_neighbor").length
                ).toFixed(3),
              )
            : 0,
        far_transfer_linked_abstractions: Number(
          farTransferLinkedAbstractionsRows[0]?.count || 0,
        ),
        backend: state.semantic_backend || null,
        dim: Number(state.semantic_dim || 0),
        snapshot_created_at: snapshot.created_at,
      },
    };
  });
}

async function healthPayload() {
  return withCache("health", 2000, async () => {
    const schemaVersion = await sqliteText("PRAGMA user_version;");
    return {
      status: "ok",
      db_ok: existsSync(DB_PATH),
      schema_version: Number(schemaVersion || 13),
      db_path: DB_PATH,
    };
  });
}

async function daemonStatusPayload() {
  return withCache("daemonStatus", 2000, async () => {
    const rows = await sqliteJson(`
      SELECT role, pid, status, healthy, updated_at, payload_json
      FROM runtime_heartbeats
      WHERE role = 'daemon'
      LIMIT 1;
    `);
    const row = rows[0] || {};
    const payload = safeParseJson(row.payload_json, {});
    const updatedAt = row.updated_at ? Date.parse(row.updated_at) : NaN;
    const lastSeenSeconds = Number.isFinite(updatedAt)
      ? Math.max(0, Math.floor((Date.now() - updatedAt) / 1000))
      : null;
    return {
      running: row.status === "running",
      pid: row.pid ?? null,
      status: row.status ?? "unknown",
      healthy: row.healthy ?? 0,
      updated_at: row.updated_at ?? null,
      last_seen_seconds: lastSeenSeconds,
      phase: payload.phase ?? "unknown",
    };
  });
}

async function mindStatusPayload() {
  return withCache("mindStatus", 4000, async () => {
    const [statsRows, factsRows, groundedRows, daemon] = await Promise.all([
      sqliteJson(`
        SELECT
          COUNT(*) AS total,
          COALESCE(SUM(CASE WHEN solved = 1 THEN 1 ELSE 0 END), 0) AS solved,
          COUNT(DISTINCT domain) AS domains
        FROM episodes;
      `),
      sqliteJson(`SELECT COUNT(*) AS facts FROM facts;`),
      sqliteJson(`
        SELECT COUNT(*) AS verified
        FROM abstractions
        WHERE representation_family != 'symbolic'
          AND status IN ('EvalVerified', 'TransferVerified', 'Active');
      `),
      daemonStatusPayload(),
    ]);
    const total = Number(statsRows[0]?.total || 0);
    const solved = Number(statsRows[0]?.solved || 0);
    return {
      phase: daemon.phase || "unknown",
      episodes: {
        total,
        solved,
        solve_rate: total > 0 ? solved / total : 0,
      },
      knowledge: {
        facts: Number(factsRows[0]?.facts || 0),
        domains: Number(statsRows[0]?.domains || 0),
      },
      grounding: {
        verified: Number(groundedRows[0]?.verified || 0),
      },
    };
  });
}

async function logsPayload() {
  return withCache("logs", 3000, async () => {
    const rows = await sqliteJson(`
      SELECT
        created_at AS ts,
        CASE WHEN solved = 1 THEN 'solved' ELSE 'failed' END AS event,
        domain,
        problem,
        steps
      FROM episodes
      ORDER BY id DESC
      LIMIT 56;
    `);
    return { events: rows };
  });
}

async function domainRatesPayload() {
  return withCache("domainRates", 5000, async () => {
    const rows = await sqliteJson(`
      SELECT
        domain,
        COUNT(*) AS total,
        COALESCE(SUM(CASE WHEN solved = 1 THEN 1 ELSE 0 END), 0) AS solved
      FROM episodes
      GROUP BY domain
      ORDER BY total DESC;
    `);
    return rows.map((row) => {
      const total = Number(row.total || 0);
      const solved = Number(row.solved || 0);
      const solveRate = total > 0 ? solved / total : 0;
      return {
        domain: row.domain,
        total,
        solved,
        solve_rate: solveRate,
        status: solveRate >= 0.95 ? "mastered" : "zpd",
      };
    });
  });
}

async function learningDashboardPayload() {
  return withCache("learningDashboard", 5000, async () => {
    const [
      truthRows,
      activeRows,
      abstractionStatusRows,
      transferRows,
      taskRows,
      predictionSummaryRows,
      predictionLatestRows,
      workingSnap,
      focusHistorySnap,
      runtimeIntelRows,
      embedderRows,
      domainRates,
      workerSupervisionSnap,
      frontierQualitySnap,
      agiRoadmapSnap,
    ] =
      await Promise.all([
        sqliteJson(`
          SELECT
            json_extract(payload_json, '$.truth_gate.status') AS status,
            json_extract(payload_json, '$.truth_gate.score') AS score,
            json_extract(payload_json, '$.truth_gate.passed') AS passed,
            json_extract(payload_json, '$.truth_gate.reasons') AS reasons_json,
            json_extract(payload_json, '$.truth_gate.verified_transfer.score') AS verified_transfer_score,
            json_extract(payload_json, '$.truth_gate.grounded_learning.score') AS grounded_learning_score,
            json_extract(payload_json, '$.truth_gate.repeated_expression_leak.score') AS repeated_expression_leak_score,
            json_extract(payload_json, '$.truth_gate.repeated_expression_leak.hotspot_count') AS hotspot_count,
            json_extract(payload_json, '$.truth_gate.repeated_expression_leak.max_repeat') AS max_repeat,
            json_extract(payload_json, '$.truth_gate.repeated_expression_leak.duplicate_ratio') AS duplicate_ratio,
            json_extract(payload_json, '$.truth_gate.repeated_expression_leak.top_hotspots') AS top_hotspots_json,
            json_extract(payload_json, '$.heldout_pass_rate') AS heldout_pass_rate,
            json_extract(payload_json, '$.grounded_failure_breakdown') AS grounded_failure_breakdown_json
          FROM learning_snapshots
          WHERE scope = 'learning_audit'
          ORDER BY id DESC
          LIMIT 1;
        `),
        sqliteJson(`
          SELECT
            id,
            domain,
            kind,
            representation_family,
            reuse_count,
            transfer_pass_rate,
            retention_pass_rate,
            support_count
          FROM abstractions
          WHERE status = 'Active'
          ORDER BY reuse_count DESC, support_count DESC
          LIMIT 8;
        `),
        sqliteJson(`
          SELECT status, COUNT(*) AS count
          FROM abstractions
          GROUP BY status;
        `),
        sqliteJson(`
          SELECT status, COUNT(*) AS count
          FROM transfer_opportunities
          GROUP BY status;
        `),
        sqliteJson(`
          SELECT
            COALESCE(SUM(CASE WHEN status IN ('pending', 'running') THEN 1 ELSE 0 END), 0) AS live,
            COALESCE(SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END), 0) AS done
          FROM learning_tasks;
        `),
        sqliteJson(`
          SELECT
            COUNT(*) AS count,
            COALESCE(SUM(CASE WHEN surprise >= 0.75 THEN 1 ELSE 0 END), 0) AS high_surprise_count,
            COALESCE(SUM(CASE WHEN abstraction_id IS NOT NULL OR transfer_opportunity_id IS NOT NULL THEN 1 ELSE 0 END), 0) AS linked_count,
            COALESCE(SUM(CASE WHEN solved = 1 AND (abstraction_id IS NOT NULL OR transfer_opportunity_id IS NOT NULL) THEN 1 ELSE 0 END), 0) AS linked_solved_count
          FROM prediction_ledger;
        `),
        sqliteJson(`
          SELECT
            domain,
            expression,
            source_kind,
            solved,
            surprise,
            abstraction_id,
            transfer_opportunity_id,
            created_at
          FROM prediction_ledger
          ORDER BY created_at DESC
          LIMIT 6;
        `),
        latestSnapshot("working_memory"),
        latestSnapshot("workspace_focus_history"),
        sqliteJson(`
          SELECT
            json_extract(payload_json, '$.agents') AS agents_json,
            json_extract(payload_json, '$.semantic_memory.stats') AS semantic_stats_json,
            json_extract(payload_json, '$.latent_memory.prototypes') AS prototypes_json,
            json_extract(payload_json, '$.metacognition') AS metacognition_json
          FROM learning_snapshots
          WHERE scope = 'runtime_intelligence'
          ORDER BY id DESC
          LIMIT 1;
        `, 32 * 1024 * 1024),
        sqliteJson(`
          SELECT
            created_at,
            json_extract(payload_json, '$.semantic_backend') AS semantic_backend,
            json_extract(payload_json, '$.semantic_dim') AS semantic_dim,
            json_extract(payload_json, '$.total_docs') AS total_docs,
            json_extract(payload_json, '$.index_size') AS index_size
          FROM learning_snapshots
          WHERE scope = 'embeddings_index'
          ORDER BY id DESC
          LIMIT 1;
        `),
        domainRatesPayload(),
        latestSnapshot("worker_supervision"),
        latestSnapshot("frontier_quality"),
        latestSnapshot("agi_roadmap_status"),
      ]);

    const truthRow = truthRows[0] || {};
    const workingMemory = workingSnap.payload || {};
    const focusHistory = Array.isArray(focusHistorySnap.payload)
      ? focusHistorySnap.payload
      : [];
    const workspaceWinners = focusHistory;
    const semanticStats = safeParseJson(
      runtimeIntelRows[0]?.semantic_stats_json,
      {},
    );
    const latentPrototypes = safeParseJson(
      runtimeIntelRows[0]?.prototypes_json,
      [],
    ).slice(0, 6);
    const metacognition = safeParseJson(
      runtimeIntelRows[0]?.metacognition_json,
      [],
    ).slice(0, 6);
    const agents = safeParseJson(runtimeIntelRows[0]?.agents_json, []);
    const embedderSnapshot = embedderRows[0] || {};
    const embedderBackend =
      semanticStats.semantic_backend ?? embedderSnapshot.semantic_backend ?? null;
    const embedderDim = Number(
      semanticStats.semantic_dim || embedderSnapshot.semantic_dim || 0,
    );
    const embedderDocs = Number(
      semanticStats.total_docs || embedderSnapshot.total_docs || 0,
    );
    const embedderIndexSize = Number(
      semanticStats.index_size || embedderSnapshot.index_size || 0,
    );
    const embedderDenseReady =
      typeof semanticStats.dense_embedder_available === "boolean"
        ? semanticStats.dense_embedder_available
        : String(embedderBackend || "").startsWith("dense:");
    const abstractionsByStatus = {};
    let activeCount = 0;
    for (const row of abstractionStatusRows) {
      const key = normalizeStatusKey(row.status);
      const count = Number(row.count || 0);
      abstractionsByStatus[key] = count;
      if (key === "active") activeCount = count;
    }
    const transferByStatus = {};
    for (const row of transferRows) {
      transferByStatus[normalizeStatusKey(row.status)] = Number(row.count || 0);
    }
    const truthGate = {
      status: truthRow.status ?? "unknown",
      score: Number(truthRow.score || 0),
      passed: Boolean(Number(truthRow.passed || 0)),
      reasons: safeParseJson(truthRow.reasons_json, []),
      verified_transfer: {
        score: Number(truthRow.verified_transfer_score || 0),
      },
      grounded_learning: {
        score: Number(truthRow.grounded_learning_score || 0),
      },
      repeated_expression_leak: {
        score: Number(truthRow.repeated_expression_leak_score || 0),
        hotspot_count: Number(truthRow.hotspot_count || 0),
        max_repeat: Number(truthRow.max_repeat || 0),
        duplicate_ratio: Number(truthRow.duplicate_ratio || 0),
      },
    };
    const workerSupervision = workerSupervisionSnap.payload || {};
    const frontierQuality = frontierQualitySnap.payload || {};
    const agiRoadmap = agiRoadmapSnap.payload || {};
    const transferByDistanceRows = await sqliteJson(`
      SELECT distance, COUNT(*) AS count
      FROM transfer_opportunities
      GROUP BY distance;
    `);
    const transferByDistance = {};
    for (const row of transferByDistanceRows) {
      transferByDistance[String(row.distance || "").toLowerCase()] = Number(row.count || 0);
    }
    const activeByDomainRows = await sqliteJson(`
      SELECT domain, COUNT(*) AS count
      FROM abstractions
      WHERE status = 'Active'
      GROUP BY domain
      ORDER BY count DESC, domain ASC;
    `);

    return {
      learning_audit: {
        truth_gate: truthGate,
        heldout_pass_rate: Number(truthRow.heldout_pass_rate || 0),
        grounded_failure_breakdown: safeParseJson(
          truthRow.grounded_failure_breakdown_json,
          {},
        ),
      },
      replay: {
        top_hotspots: safeParseJson(truthRow.top_hotspots_json, []).slice(0, 8),
      },
      generalization: {
        abstractions: {
          by_status: abstractionsByStatus,
          active: activeRows,
        },
        transfer_opportunities: {
          by_status: transferByStatus,
          by_distance: transferByDistance,
        },
        task_flow: {
          live: Number(taskRows[0]?.live || 0),
          done: Number(taskRows[0]?.done || 0),
        },
        active_by_domain: activeByDomainRows,
        generalization_health: {
          active_count: activeCount,
          candidate_count: Number(abstractionsByStatus.candidate || 0),
          transfer_queued_count: Number(abstractionsByStatus.transfer_queued || 0),
          pending_transfer_count: Number(transferByStatus.pending || 0),
          score: activeCount > 0 ? 1 : 0,
        },
      },
      worker_supervision: workerSupervision,
      frontier_quality: frontierQuality,
      agi_roadmap_status: agiRoadmap,
      prediction_ledger: {
        count: Number(predictionSummaryRows[0]?.count || 0),
        high_surprise_count: Number(predictionSummaryRows[0]?.high_surprise_count || 0),
        latest: predictionLatestRows,
        linked_count: Number(predictionSummaryRows[0]?.linked_count || 0),
        linked_solved_count: Number(predictionSummaryRows[0]?.linked_solved_count || 0),
      },
      domain_rates: domainRates,
      working_memory: {
        focus_domain: workingMemory.focus_domain || null,
        focus_expression: workingMemory.focus_expression || null,
        total_salience: Number(workingMemory.total_salience || 0),
        items: Array.isArray(workingMemory.items) ? workingMemory.items.slice(0, 8) : [],
      },
      workspace: {
        recent_winners: workspaceWinners.slice(0, 8),
      },
      runtime_intelligence: {
        agents,
        semantic_memory: {
          stats: semanticStats,
          embedder: {
            backend: embedderBackend,
            dense_ready: embedderDenseReady,
            dim: embedderDim,
            docs: embedderDocs,
            index_size: embedderIndexSize,
            snapshot_backend: embedderSnapshot.semantic_backend ?? null,
            snapshot_created_at: embedderSnapshot.created_at ?? null,
          },
        },
        latent_memory: {
          prototypes: latentPrototypes,
        },
        metacognition,
      },
    };
  });
}

async function startDaemon() {
  if (!existsSync(DAEMON_BIN)) {
    throw new Error(`daemon binary not found: ${DAEMON_BIN}`);
  }
  const current = await daemonStatusPayload();
  if (current.running) {
    return { ok: true, already_running: true, daemon: current };
  }
  const child = spawn(DAEMON_BIN, DAEMON_ARGS, {
    cwd: path.join(__dirname, ".."),
    detached: true,
    stdio: "ignore",
  });
  child.unref();
  invalidateCache("daemonStatus");
  return { ok: true, pid: child.pid ?? null };
}

async function stopDaemon() {
  try {
    await execFileAsync("/usr/bin/pkill", [
      "-f",
      `${DAEMON_BIN} daemon --db ${DB_PATH}`,
    ]);
  } catch (error) {
    if (error.code !== 1) throw error;
  }
  invalidateCache("daemonStatus");
  return { ok: true };
}

async function handleApi(req, res, pathname) {
  try {
    if (pathname === "/api/health") {
      return sendJson(res, await healthPayload());
    }
    if (pathname === "/api/daemon/status") {
      return sendJson(res, await daemonStatusPayload());
    }
    if (pathname === "/api/daemon/start" && req.method === "POST") {
      return sendJson(res, await startDaemon());
    }
    if (pathname === "/api/daemon/stop" && req.method === "POST") {
      return sendJson(res, await stopDaemon());
    }
    if (pathname === "/api/mind/status") {
      return sendJson(res, await mindStatusPayload());
    }
    if (pathname === "/api/logs") {
      return sendJson(res, await logsPayload());
    }
    if (pathname === "/api/intelligence/learning-dashboard") {
      return sendJson(res, await learningDashboardPayload());
    }
    if (pathname === "/api/semantic/graph") {
      return sendJson(res, await semanticGraphPayload());
    }
    return sendNotFound(res);
  } catch (error) {
    return sendJson(
      res,
      { error: "internal_error", message: String(error?.message || error) },
      500,
    );
  }
}

function serveStatic(res, pathname) {
  const cleanPath = pathname === "/" ? "/index.html" : pathname;
  const target = path.normalize(path.join(DIST_DIR, cleanPath));
  if (!target.startsWith(DIST_DIR) || !existsSync(target)) {
    const indexPath = path.join(DIST_DIR, "index.html");
    if (!existsSync(indexPath)) {
      res.writeHead(503, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Dashboard build not found. Run npm run build in dashboard.");
      return;
    }
    res.writeHead(200, { "Content-Type": MIME_TYPES[".html"] });
    createReadStream(indexPath).pipe(res);
    return;
  }
  const ext = path.extname(target).toLowerCase();
  res.writeHead(200, {
    "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
    "Cache-Control": ext === ".html" ? "no-cache" : "public, max-age=300",
  });
  createReadStream(target).pipe(res);
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url || "/", `http://${req.headers.host || "127.0.0.1"}`);
  if (url.pathname.startsWith("/api/")) {
    return handleApi(req, res, url.pathname);
  }
  return serveStatic(res, url.pathname);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`dashboard server listening on http://127.0.0.1:${PORT}`);
});
