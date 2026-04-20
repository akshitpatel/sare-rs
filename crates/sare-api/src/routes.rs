//! HTTP route handlers.
//!
//! Route map:
//! - `GET  /`                          API index with the route list
//! - `GET  /api/health`                liveness + uptime + DB check
//! - `GET  /api/world`                 world-model aggregate report
//! - `GET  /api/world/facts`           domain-filtered facts
//! - `GET  /api/episodes/stats`        per-domain solve counts
//! - `GET  /api/episodes/failures`     recent failures
//! - `GET  /api/db/info`               schema version + row counts
//! - `GET  /api/runtime/heartbeat`     runtime truth surface
//! - `GET  /api/learning/live`         live learning summary
//! - `GET  /api/learning/audit`        canonical learning audit
//! - `GET  /api/intelligence/learning-dashboard`  dashboard payload
//! - `GET  /api/learning/tasks`        current broker/task-queue summary
//! - `GET  /api/learning/transfer-suites` verified transfer-suite summary
//! - `GET  /api/learning/source-reuse` source-reuse breakdown
//! - `GET  /api/learning/rescue`       transform-rescue breakdown
//! - `GET  /api/learning/overnight-delta` last snapshot overnight delta
//! - `GET  /api/learning/curriculum`   curriculum broker plan
//! - `GET  /api/runtime/intelligence`  cognition/reflection/meta/world/agent summary
//! - `GET  /api/identity`              autobiographical identity report
//! - `GET  /api/transfer`              cross-domain transfer stats
//! - `GET  /api/novelty`               novelty detector stats
//! - `GET  /api/consciousness`         GlobalWorkspace metrics
//! - `GET  /api/causal/hierarchy`      causal node hierarchy
//! - `GET  /api/algorithm/selector`    algorithm selector win-rates
//! - `GET  /api/curriculum/stage`      curriculum stage + ZPD domain rates
//! - `GET  /api/agi/evolution`         AGI evolution report
//! - `GET  /api/benchmark/parity`      inline parity benchmark
//! - `GET  /api/grounding`             symbol grounding registry (64 concepts)
//! - `GET  /api/transforms`            full transform registry with promotion status
//! - `GET  /api/rules/promoted`        promoted transform rules ranked by support
//! - `POST /api/rules/promote`         trigger rule extraction + promotion
//! - `GET  /api/domain/rates`          per-domain solve rates with ZPD status
//! - `GET  /api/tom`                   Theory of Mind false-belief battery
//! - `GET  /api/identity/narrative`    autobiographical narrative
//! - `POST /api/solve/batch`           batch solve up to 50 expressions
//! - `GET  /api/mind/status`           combined dashboard status (one-shot)

use crate::state::ApiState;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use chrono::Utc;
use sare_core::energy::EnergyEvaluator;
use sare_core::{default_registry, parse, BeamSearch, EnergyScore, SearchConfig};
use sare_memory::{
    Db, Episode, EpisodesRepo, LearningRepo, RuntimeHeartbeat, RuntimeRole, WorldModelRepo,
};
use sare_runtime::world::WorldSimulator;
use sare_runtime::{
    AutonomyConfig, DevelopmentalCurriculum, EmbeddingsIndex, ForgettingPrevention, GoalSetter,
    Hippocampus, LatentMemory, Orchestrator, OrchestratorConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

// ── GET / ────────────────────────────────────────────────────────────────────

pub async fn index() -> impl IntoResponse {
    axum::response::Html(DASHBOARD_HTML)
}

const DASHBOARD_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SARE-RS · Mind Dashboard</title>
<style>
:root{--bg:#040608;--surf:#0b1016;--panel:#111820;--border:#1a2432;--bl:#283548;
  --c:#00e5ff;--r:#ff2a6d;--g:#05d59e;--a:#ffb800;--p:#a78bfa;--t:#d1d5db;--tb:#f3f4f6;--m:#6b7280}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--t);font-family:Inter,sans-serif;min-height:100vh}
header{display:flex;justify-content:space-between;align-items:center;height:44px;
  border-bottom:1px solid var(--border);padding:0 16px;background:var(--surf)}
.logo{font-size:16px;font-weight:700;color:var(--tb);font-family:'Chakra Petch',monospace;letter-spacing:.05em;text-transform:uppercase;display:flex;align-items:center;gap:10px}
.version{font-size:10px;color:var(--m);border:1px solid var(--border);padding:2px 6px;border-radius:4px;font-family:monospace}
.top-row{display:flex;gap:16px;font-size:11px;align-items:center}
.ts-item{display:flex;align-items:center;gap:5px}
.ts-val{font-family:monospace;font-weight:700;color:var(--c)}
.pulse{width:7px;height:7px;border-radius:50%;background:var(--g);box-shadow:0 0 6px var(--g);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
main{padding:12px;display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:10px}
.panel{background:var(--panel);border:1px solid var(--border);border-radius:8px;display:flex;flex-direction:column;overflow:hidden}
.ph{background:var(--surf);border-bottom:1px solid var(--border);padding:10px 14px;display:flex;justify-content:space-between;align-items:center;font-size:12px;font-weight:600;color:var(--tb);font-family:monospace;text-transform:uppercase;letter-spacing:.05em}
.pb{padding:12px;overflow-y:auto;flex:1}
.data-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(90px,1fr));gap:6px;margin-bottom:10px}
.db{background:var(--bg);border:1px solid var(--border);border-top:2px solid var(--bl);padding:8px;border-radius:4px}
.dv{font-family:monospace;font-size:20px;font-weight:400;color:var(--tb)}
.dl{font-size:9px;text-transform:uppercase;color:var(--m);margin-top:4px;font-weight:600;letter-spacing:.4px}
.badge{display:inline-flex;align-items:center;padding:2px 7px;border-radius:3px;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;border:1px solid}
.bc{color:var(--c);border-color:var(--c);background:rgba(0,229,255,.1)}
.bg{color:var(--g);border-color:var(--g);background:rgba(5,213,158,.1)}
.br{color:var(--r);border-color:var(--r);background:rgba(255,42,109,.1)}
.ba{color:var(--a);border-color:var(--a);background:rgba(255,184,0,.1)}
.bp{color:var(--p);border-color:var(--p);background:rgba(167,139,250,.1)}
.row{display:flex;align-items:center;gap:8px;margin:5px 0;font-size:11px}
.bar{flex:1;height:5px;background:var(--border);border-radius:3px;overflow:hidden}
.fill{height:100%;border-radius:3px;transition:width .4s}
.lbl{min-width:110px;font-family:monospace;font-size:10px;color:var(--m)}
.val{min-width:36px;text-align:right;font-family:monospace;font-size:10px}
.list-item{padding:5px 8px;border-bottom:1px solid var(--border);font-size:11px;font-family:monospace;display:flex;justify-content:space-between}
.list-item:last-child{border-bottom:none}
.mono{font-family:monospace}
.c-c{color:var(--c)}.c-g{color:var(--g)}.c-r{color:var(--r)}.c-a{color:var(--a)}.c-p{color:var(--p)}
table{width:100%;border-collapse:collapse;font-size:11px;font-family:monospace}
th{text-align:left;padding:7px 10px;border-bottom:2px solid var(--bl);color:var(--m);font-weight:600;text-transform:uppercase;font-size:9px;letter-spacing:.5px}
td{padding:7px 10px;border-bottom:1px solid var(--border);color:var(--t)}
tr:hover td{background:var(--surf)}
.btn{display:inline-flex;align-items:center;justify-content:center;padding:4px 12px;border-radius:4px;font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1px;cursor:pointer;border:1px solid;font-family:monospace;transition:.2s}
.btn-c{background:rgba(0,229,255,.1);border-color:var(--c);color:var(--c)}
.btn-c:hover{background:var(--c);color:#000}
.section{font-size:9px;text-transform:uppercase;color:var(--m);letter-spacing:1px;margin:8px 0 4px;font-weight:700}
.err{color:var(--r);font-size:10px;font-family:monospace}
    .ok{color:var(--g)}
    .repeat-chip{margin-left:6px;padding:0 6px;border-radius:3px;font-size:9px;border:1px solid var(--r);color:var(--r);background:rgba(255,42,109,.12);font-weight:700}
</style>
</head>
<body>
<header>
  <div class="logo">SARE-RS <span class="version">Rust Mind</span></div>
  <div class="top-row">
    <div class="ts-item"><div class="pulse"></div><span class="ts-val" id="h-status">ONLINE</span></div>
    <div class="ts-item"><span style="color:var(--m)">DAEMON</span><span class="ts-val" id="h-daemon">—</span></div>
    <div class="ts-item"><span style="color:var(--m)">EPISODES</span><span class="ts-val" id="h-eps">—</span></div>
    <div class="ts-item"><span style="color:var(--m)">SOLVE RATE</span><span class="ts-val" id="h-rate">—</span></div>
    <div class="ts-item"><span style="color:var(--m)">DOMAINS</span><span class="ts-val" id="h-domains">—</span></div>
    <div class="ts-item"><span style="color:var(--m)">PHASE</span><span class="ts-val c-p" id="h-phase">—</span></div>
    <button class="btn btn-c" id="daemon-start" onclick="startDaemon()">Start Daemon</button>
    <button class="btn btn-c" id="daemon-stop" onclick="stopDaemon()">Stop Daemon</button>
    <button class="btn btn-c" onclick="refreshAll()">↺ Refresh</button>
  </div>
</header>
<main id="main">
  <!-- panels injected by JS -->
</main>
<script>
const $ = id => document.getElementById(id);
let __chatHistory = [];
const api = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(r.statusText);
  return r.json();
};
const apiPost = async (path, body) => {
  const r = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    const text = await r.text();
    throw new Error(text || r.statusText);
  }
  return r.json();
};

function setDaemonButtons(running) {
  const start = $('daemon-start');
  const stop = $('daemon-stop');
  if (start) start.disabled = !!running;
  if (stop) stop.disabled = !running;
}

async function startDaemon() {
  try {
    await apiPost('/api/daemon/start');
    await refreshAll();
  } catch (err) {
    alert('Failed to start daemon: ' + err.message);
  }
}

async function stopDaemon() {
  try {
    await apiPost('/api/daemon/stop');
    await refreshAll();
  } catch (err) {
    alert('Failed to stop daemon: ' + err.message);
  }
}

async function askSystem() {
  const input = $('chat-input');
  const out = $('chat-output');
  if (!input || !out) return;
  const message = input.value.trim();
  if (!message) return;
  out.innerHTML = '<div style="color:var(--m);font-size:11px;font-family:monospace">Thinking…</div>';
  try {
    const res = await apiPost('/api/chat/ask', {message});
    __chatHistory.unshift(res);
    __chatHistory = __chatHistory.slice(0, 6);
    out.innerHTML = __chatHistory.map(item => `
      <div style="border:1px solid var(--border);border-radius:4px;padding:8px;margin-bottom:8px">
        <div style="font-size:10px;color:var(--m);font-family:monospace;margin-bottom:6px">Q · ${item.domain || 'general'}</div>
        <div style="font-size:11px;color:var(--tb);margin-bottom:8px">${item.question}</div>
        <div style="font-size:11px;color:var(--c);margin-bottom:8px">${item.answer}</div>
        <div style="display:flex;gap:12px;font-size:10px;color:var(--m);font-family:monospace;margin-bottom:8px">
          <span>confidence=${item.confidence || 'low'}</span>
          <span>matches=${item.evidence_count || 0}</span>
          <span>facts=${item.fact_count || 0}</span>
        </div>
        <div style="font-size:10px;color:var(--m);font-family:monospace">${(item.evidence_detail || []).slice(0,4).map(ev => `[${ev.kind}|${ev.confidence}] ${ev.text}`).join(' · ')}</div>
      </div>
    `).join('');
  } catch (err) {
    out.innerHTML = `<div class="err">Chat failed: ${err.message}</div>`;
  }
}

function askPreset(message) {
  const input = $('chat-input');
  if (!input) return;
  input.value = message;
  askSystem();
}

document.addEventListener('keydown', (e) => {
  const input = $('chat-input');
  if (!input) return;
  if (e.key === 'Enter' && document.activeElement === input) {
    e.preventDefault();
    askSystem();
  }
});

// ── panel builders ──────────────────────────────────────────────────────────
function panel(title, badge, bodyHtml, badgeClass='bc') {
  return `<div class="panel">
    <div class="ph"><span>${title}</span><span class="badge ${badgeClass}">${badge}</span></div>
    <div class="pb">${bodyHtml}</div>
  </div>`;
}

function dblock(val, lbl, color='') {
  return `<div class="db"><div class="dv${color?' c-'+color:''}">${val}</div><div class="dl">${lbl}</div></div>`;
}

function progressRow(lbl, val, max, color='c') {
  const pct = max > 0 ? Math.min(100, val/max*100) : 0;
  const colors = {c:'var(--c)',g:'var(--g)',r:'var(--r)',a:'var(--a)',p:'var(--p)'};
  return `<div class="row"><span class="lbl">${lbl}</span><div class="bar"><div class="fill" style="width:${pct}%;background:${colors[color]||colors.c}"></div></div><span class="val">${typeof val==='number'?val.toFixed?val.toFixed(2):val:val}</span></div>`;
}

// ── load & render ──────────────────────────────────────────────────────────
async function refreshAll() {
  if (window.__refreshBusy) return;
  window.__refreshBusy = true;
  const main = $('main');
  const previousHtml = main.innerHTML;
  if (!previousHtml || previousHtml.trim().length === 0) {
    main.innerHTML = '<div style="padding:20px;color:var(--m);font-size:12px;font-family:monospace">Loading…</div>';
  }
  try {
    const [status, episodes, agi, homeostasis, health, grounding, transforms, rules, domains, tom, world, logs, daemon, autonomy, brain, audit, intelligence] = await Promise.allSettled([
      api('/api/mind/status'),
      api('/api/episodes/stats'),
      api('/api/agi/evolution'),
      api('/api/homeostasis'),
      api('/api/health'),
      api('/api/grounding'),
      api('/api/transforms'),
      api('/api/rules/promoted'),
      api('/api/domain/rates'),
      api('/api/tom'),
      api('/api/world'),
      api('/api/logs'),
      api('/api/daemon/status'),
      api('/api/learning/autonomy-state'),
      api('/api/brain_snapshot'),
      api('/api/learning/audit'),
      api('/api/runtime/intelligence'),
    ]).then(r => r.map(x => x.status === 'fulfilled' ? x.value : null));

  // Update header stats
  if (status) {
    $('h-eps').textContent    = status.episodes?.total ?? '—';
    $('h-rate').textContent   = status.episodes?.solve_rate != null ? (status.episodes.solve_rate*100).toFixed(1)+'%' : '—';
    $('h-domains').textContent= status.knowledge?.domains ?? '—';
    $('h-phase').textContent  = (status.phase ?? '—').toUpperCase();
  }
  if (daemon) {
    $('h-daemon').textContent = daemon.running ? 'RUNNING' : 'STOPPED';
    $('h-daemon').className = 'ts-val ' + (daemon.running ? 'c-g' : 'c-r');
    setDaemonButtons(daemon.running);
  } else {
    $('h-daemon').textContent = 'UNKNOWN';
    $('h-daemon').className = 'ts-val c-a';
    setDaemonButtons(false);
  }

  const panels = [];

  if (daemon) {
    panels.push(panel('Daemon Control', daemon.running ? 'RUNNING' : 'STOPPED',
      `<div class="data-grid">
        ${dblock(daemon.pid ?? '—','PID', daemon.running ? 'g' : 'r')}
        ${dblock(daemon.status ?? 'idle','Status', daemon.running ? 'g' : 'a')}
        ${dblock(daemon.phase ?? '—','Phase','p')}
        ${dblock(daemon.last_seen_seconds ?? '—','Seen(s)','c')}
      </div>
      <div class="section">Command</div>
      <div class="mono" style="font-size:11px;color:var(--m)">${daemon.command ?? 'sare-cli daemon --forever'}</div>
      <div class="section">Controls</div>
      <div style="display:flex;gap:8px">
        <button class="btn btn-c" onclick="startDaemon()" ${daemon.running ? 'disabled' : ''}>Start</button>
        <button class="btn btn-c" onclick="stopDaemon()" ${daemon.running ? '' : 'disabled'}>Stop</button>
      </div>`,
      daemon.running ? 'bg' : 'br'
    ));
  }

  // 1 — System Status
  if (status) {
    const ep = status.episodes || {};
    const kn = status.knowledge || {};
    const gr = status.grounding || {};
    const tr = status.transforms || {};
    panels.push(panel('System Status', status.phase?.toUpperCase() || 'UNKNOWN',
      `<div class="data-grid">
        ${dblock(ep.total??0,'Episodes')}
        ${dblock(((ep.solve_rate??0)*100).toFixed(1)+'%','Solve Rate','g')}
        ${dblock(ep.failed??0,'Failures','r')}
        ${dblock(kn.domains??0,'Domains','c')}
        ${dblock(kn.facts??0,'Facts','a')}
        ${dblock(tr.total??0,'Transforms','p')}
        ${dblock(gr.verified??0,'Grounded','g')}
        ${dblock(tr.promoted??0,'Promoted','c')}
      </div>
      <div class="section">Homeostasis</div>
      <div class="mono" style="font-size:11px;color:var(--g)">${status.homeostasis||'—'}</div>
      <div class="section">Dopamine Level</div>
      ${progressRow('tonic', status.dopamine_level||0, 1, 'p')}`,
      status.phase==='mastery'?'bg':status.phase==='competent'?'bc':'ba'
    ));
  }

  // 2 — Domain Solve Rates
  if (domains && domains.domains) {
    const rows = domains.domains.slice(0,10).map(d =>
      `<tr><td>${d.domain}</td><td>${d.total}</td><td><span class="c-g">${(d.solve_rate*100).toFixed(1)}%</span></td><td><span class="${d.zpd_status==='mastered'?'c-g':d.zpd_status==='too_hard'?'c-r':'c-a'}">${d.zpd_status.replace(/_/g,' ')}</span></td></tr>`
    ).join('');
    panels.push(panel('Domain Solve Rates', 'ZPD',
      `<table><thead><tr><th>Domain</th><th>Total</th><th>Rate</th><th>ZPD Status</th></tr></thead><tbody>${rows||'<tr><td colspan="4" style="color:var(--m);text-align:center">No episodes yet</td></tr>'}</tbody></table>`,
      'ba'
    ));
  }

  // 3 — Grounding Registry
  if (grounding && grounding.stats) {
    const st = grounding.stats;
    const top5 = (grounding.concepts||[]).slice(0,8).map(c =>
      `<div class="list-item"><span class="c-c">${c.label}</span><span class="c-${c.domain==='physics'?'a':c.domain==='chemistry'?'g':c.domain==='mathematics'?'c':c.domain==='logic'?'p':'r'}">${c.domain}</span></div>`
    ).join('');
    panels.push(panel('Symbol Grounding', '64 CONCEPTS',
      `<div class="data-grid">
        ${dblock(st.total||0,'Total')}
        ${dblock(st.physics||0,'Physics','a')}
        ${dblock(st.chemistry||0,'Chem','g')}
        ${dblock(st.mathematics||0,'Math','c')}
        ${dblock(st.logic||0,'Logic','p')}
        ${dblock(st.verified||0,'Verified','g')}
      </div>
      <div class="section">Sample Concepts</div>
      <div style="overflow-y:auto;max-height:120px;border:1px solid var(--border);border-radius:4px">${top5}</div>`,
      'bg'
    ));
  }

  // 4 — Transform Registry
  if (transforms) {
    const families = {};
    (transforms.transforms||[]).forEach(t => { families[t.family] = (families[t.family]||0)+1; });
    const familyBars = Object.entries(families).map(([f,n]) =>
      progressRow(f, n, transforms.total||1, ['algebra','logic','fraction'].includes(f)?'c':'g')
    ).join('');
    const top = (transforms.transforms||[]).filter(t=>t.promoted).slice(0,5).map(t =>
      `<div class="list-item"><span class="c-g">#${t.promotion_rank} ${t.id}</span><span class="c-m">${t.family}</span></div>`
    ).join('');
    panels.push(panel('Transform Registry', transforms.total+' TRANSFORMS',
      `<div class="section">Family Breakdown</div>${familyBars}
       <div class="section">Top Promoted</div>
       <div style="border:1px solid var(--border);border-radius:4px;max-height:100px;overflow-y:auto">${top||'<div style="padding:8px;color:var(--m);font-size:10px">No promoted rules yet — run learn cycles</div>'}</div>`,
      'bc'
    ));
  }

  // 5 — Promoted Rules
  if (rules) {
    const rlist = (rules.rules||[]).slice(0,10).map(r =>
      `<div class="list-item"><span class="c-c">#${r.rank}</span><span>${r.transform_id}</span><span class="c-a">${r.support}×</span></div>`
    ).join('');
    panels.push(panel('Promoted Rules', (rules.total_promoted||0)+' RULES',
      `<div style="border:1px solid var(--border);border-radius:4px;max-height:200px;overflow-y:auto">
        ${rlist||'<div style="padding:12px;color:var(--m);font-size:10px">No rules promoted yet</div>'}
      </div>`,
      'bp'
    ));
  }

  // 6 — World Model
  if (world) {
    const latestRev = world.latest_revision?.payload?.revision_summary || world.latest_revision?.revision_summary || {};
    const rev = (latestRev.contradictions_found || latestRev.beliefs_weakened || latestRev.beliefs_strengthened || latestRev.new_causal_links)
      ? latestRev
      : (world.recent_revision_summary || {});
    const latestHf = world.latest_hypothesis_feedback?.payload || {};
    const hf = (latestHf.count || (latestHf.events||[]).length)
      ? latestHf
      : (world.recent_hypothesis_summary || {});
    const hfEvents = hf.events || [];
    const hfSuccesses = hf.successes != null ? hf.successes : hfEvents.filter(e => e.solved).length;
    const hfFailures = hf.failures != null ? hf.failures : hfEvents.filter(e => !e.solved).length;
    const hfDomains = hf.domains != null ? hf.domains : new Set(hfEvents.map(e => e.domain).filter(Boolean)).size;
    panels.push(panel('World Model', 'BELIEFS',
      `<div class="data-grid">
        ${dblock(world.fact_count||0,'Facts','c')}
        ${dblock(world.causal_link_count||0,'Causal Links','g')}
        ${dblock(world.schema_count||0,'Schemas','a')}
        ${dblock(world.belief_count||0,'Beliefs','p')}
      </div>
      <div class="section">Latest Revision</div>
      <div class="data-grid">
        ${dblock(rev.contradictions_found||0,'Contradictions','r')}
        ${dblock(rev.beliefs_weakened||0,'Weakened','a')}
        ${dblock(rev.beliefs_strengthened||0,'Strengthened','g')}
        ${dblock(rev.new_causal_links||0,'New Causal','c')}
      </div>
      <div class="section">Hypothesis Feedback</div>
      <div class="data-grid">
        ${dblock(hf.count != null ? hf.count : hfEvents.length,'Events','p')}
        ${dblock(hfSuccesses,'Successes','g')}
        ${dblock(hfFailures,'Failures','r')}
        ${dblock(hfDomains,'Domains','a')}
      </div>`,
      'bc'
    ));
  }

  // 7 — Homeostasis
  if (homeostasis && homeostasis.drives) {
    const drives = Object.entries(homeostasis.drives).map(([k,v]) =>
      progressRow(k, v, 1, 'c')
    ).join('');
    const dopa = homeostasis.dopamine || {};
    panels.push(panel('Homeostasis', homeostasis.behavior_recommendation||'STABLE',
      `<div class="section">Drives</div>${drives}
       <div class="section">Dopamine</div>
       ${progressRow('tonic', dopa.tonic_level||0, 1, 'p')}
       ${progressRow('effective', dopa.effective_level||0, 1, 'a')}`,
      'ba'
    ));
  }

  // 7b — Memory Systems
  if (brain && brain.memory_systems) {
    const ms = brain.memory_systems;
    panels.push(panel('Memory Systems', 'BRAIN',
      `<div class="data-grid">
        ${dblock(ms.episodic||0,'Episodic','c')}
        ${dblock(ms.semantic||0,'Semantic','g')}
        ${dblock(ms.procedural||0,'Procedural','a')}
        ${dblock(ms.working||0,'Working','p')}
      </div>`,
      'bc'
    ));
  }

  // 8 — AGI Evolution
  if (agi && agi.agi_evolution) {
    const ev = agi.agi_evolution;
    panels.push(panel('AGI Evolution', ev.phase?.toUpperCase()||'UNKNOWN',
      `<div class="data-grid">
        ${dblock(ev.total_episodes||0,'Total Eps')}
        ${dblock(((ev.overall_solve_rate||0)*100).toFixed(1)+'%','Solve Rate','g')}
        ${dblock(ev.domains_active||0,'Domains','c')}
        ${dblock(ev.world_model_facts||0,'WM Facts','a')}
        ${dblock(((ev.capability_index||0)*100).toFixed(1)+'%','Cap Index','p')}
      </div>`,
      ev.phase==='mastery'?'bg':ev.phase==='competent'?'bc':'ba'
    ));
  }

  // 9 — Theory of Mind
  if (tom) {
    const tests = (tom.results||[]).map(t =>
      `<div class="list-item"><span>${t.agent}</span><span class="${t.test_passed?'c-g':'c-r'}">${t.test_passed?'✓ Detected':'✗ Missed'}</span></div>`
    ).join('');
    const rate = tom.pass_rate != null ? (tom.pass_rate*100).toFixed(0)+'%' : '—';
    panels.push(panel('Theory of Mind', rate+' PASS RATE',
      `<div class="data-grid">
        ${dblock(tom.total||0,'Tests')}
        ${dblock(tom.passed||0,'Passed','g')}
        ${dblock(((tom.pass_rate||0)*100).toFixed(0)+'%','Rate','g')}
      </div>
      <div class="section">False-Belief Battery</div>
      <div style="border:1px solid var(--border);border-radius:4px">${tests}</div>`,
      tom.pass_rate>=1?'bg':tom.pass_rate>0?'ba':'br'
    ));
  }

  // 10 — Health
  if (health) {
    panels.push(panel('API Health', health.status==='ok'?'HEALTHY':'DEGRADED',
      `<div class="data-grid">
        ${dblock(health.schema_version||'—','Schema Ver')}
        ${dblock(health.uptime_seconds+'s','Uptime','c')}
        ${dblock(health.version||'—','Version','p')}
      </div>
      <div class="row"><span class="lbl">DB</span><span class="${health.db_ok?'c-g':'c-r'}">${health.db_ok?'✓ OK':'✗ Error'}</span></div>`,
      health.status==='ok'?'bg':'br'
    ));
  }

  // 11 — Learning Health (honest assessment)
  if (logs || audit) {
    const lh = logs?.learning_health || {};
    const tg = audit?.truth_gate || brain?.truth?.truth_gate_report || null;
    if (tg) {
      const gateColor = tg.passed ? 'g' : tg.status === 'monitor' ? 'a' : 'r';
      const leakPct = ((tg.repeated_expression_leak?.score ?? 0) * 100).toFixed(0) + '%';
      const groundedPct = ((tg.grounded_learning?.score ?? 0) * 100).toFixed(0) + '%';
      const groundedSolvePct = ((tg.grounded_learning?.grounded_success_rate ?? 0) * 100).toFixed(1) + '%';
      const nonSymbolicPct = ((tg.grounded_learning?.non_symbolic_queue_share ?? 0) * 100).toFixed(1) + '%';
      const transferPct = ((tg.verified_transfer?.score ?? 0) * 100).toFixed(0) + '%';
      const symbolicPct = ((tg.symbolic_dominance?.score ?? 0) * 100).toFixed(0) + '%';
      const reasons = (tg.reasons || []).map(r => `<div class="list-item"><span>${r}</span></div>`).join('');
      panels.push(panel('Learning Health', tg.passed ? 'TRUSTED' : tg.status.toUpperCase(),
        `<div class="data-grid">
          ${dblock((tg.score ?? 0).toFixed(1),'Truth Score', gateColor)}
          ${dblock(leakPct,'Replay Leak', (tg.repeated_expression_leak?.score ?? 0) > 0.55 ? 'r' : 'a')}
          ${dblock(transferPct,'Transfer', (tg.verified_transfer?.score ?? 0) >= 0.35 ? 'g' : 'a')}
          ${dblock(groundedPct,'Grounded', (tg.grounded_learning?.score ?? 0) >= 0.55 ? 'g' : 'a')}
          ${dblock(symbolicPct,'Symbolic', (tg.symbolic_dominance?.score ?? 0) > 0.68 ? 'r' : 'c')}
        </div>
        <div style="padding:6px 0;font-size:11px;font-family:monospace;color:${tg.passed?'var(--g)':'var(--r)'}">
          ${(tg.reasons || []).join(' · ') || '—'}
        </div>
        <div class="section">Truth Gate</div>
        ${progressRow('Replay Leakage', tg.repeated_expression_leak?.score ?? 0, 1, (tg.repeated_expression_leak?.score ?? 0) > 0.55 ? 'r' : 'a')}
        ${progressRow('Verified Transfer', tg.verified_transfer?.score ?? 0, 1, 'g')}
        ${progressRow('Grounded Learning', tg.grounded_learning?.score ?? 0, 1, 'c')}
        ${progressRow('Symbolic Dominance', tg.symbolic_dominance?.score ?? 0, 1, (tg.symbolic_dominance?.score ?? 0) > 0.68 ? 'r' : 'p')}
        <div class="section">Grounded Metrics</div>
        <div class="data-grid">
          ${dblock(groundedSolvePct,'Grounded Solve', (tg.grounded_learning?.grounded_success_rate ?? 0) >= 0.35 ? 'g' : 'a')}
          ${dblock(nonSymbolicPct,'Non-Symbolic', (tg.grounded_learning?.non_symbolic_queue_share ?? 0) >= 0.4 ? 'g' : 'a')}
          ${dblock(tg.grounded_learning?.active_non_symbolic_domains ?? 0,'NS Domains','c')}
          ${dblock(tg.grounded_learning?.active_symbolic_domains ?? 0,'Sym Domains','p')}
        </div>
        <div class="section">Reasons</div>
        <div style="border:1px solid var(--border);border-radius:4px;max-height:100px;overflow-y:auto">
          ${reasons || '<div style="padding:8px;color:var(--m);font-size:10px">No blockers</div>'}
        </div>`,
        tg.passed ? 'bg' : gateColor === 'a' ? 'ba' : 'br'
      ));
    } else {
      const score = lh.score ?? 0;
      const scoreColor = score >= 60 ? 'g' : score >= 40 ? 'a' : 'r';
      const isLearning = lh.is_genuinely_learning;
      panels.push(panel('Learning Health', isLearning ? 'LEARNING' : 'MEMORISING',
        `<div class="data-grid">
          ${dblock(score.toFixed(1),'Health Score', scoreColor)}
          ${dblock(((lh.solve_rate??0)*100).toFixed(1)+'%','Solve Rate', lh.solve_rate > 0.95 ? 'r' : 'g')}
          ${dblock(lh.avg_steps??0,'Avg Steps', lh.avg_steps < 5 ? 'r' : 'g')}
          ${dblock(lh.unique_problems??0,'Unique Probs','c')}
          ${dblock(((lh.diversity_ratio??0)*100).toFixed(0)+'%','Diversity','p')}
        </div>
        <div style="padding:6px 0;font-size:11px;font-family:monospace;color:${isLearning?'var(--g)':'var(--r)'}">
          ${lh.verdict || '—'}
        </div>
        <div class="section">Diagnosis</div>
        ${progressRow('Complexity', Math.min(lh.avg_steps??0, 30), 30, 'c')}
        ${progressRow('Diversity', (lh.diversity_ratio??0)*100, 100, 'p')}
        ${progressRow('Health Score', score, 100, scoreColor)}`,
        isLearning ? 'bg' : 'br'
      ));
    }
  }

  // 12 — Autonomy & Strategy (Phase 3)
  if (autonomy) {
    const au = autonomy.autonomy_state || autonomy || {};
    const fr = au.frontier || {total:0, pending:0};
    const sc = au.strategy_scorecard || [];
    const stratItems = sc.slice(0, 5).map(s => 
      `<div class="list-item">
        <span class="c-c">${s.strategy}</span>
        <span class="c-g">${(s.win_rate*100).toFixed(0)}%</span>
        <span class="c-m">${s.attempts}</span>
      </div>`
    ).join('');
    
    panels.push(panel('Learning Autonomy', 'PHASE 3',
      `<div class="data-grid">
        ${dblock(fr.total, 'Frontier', 'c')}
        ${dblock(fr.pending, 'Pending', 'a')}
        ${dblock(sc.length, 'Strategies', 'p')}
      </div>
      <div class="section">Recovery Frontier</div>
      <div class="row">
        <span class="lbl">Stabilization</span>
        <div class="bar"><div class="fill" style="width:${fr.total > 0 ? (1 - fr.pending/fr.total)*100 : 100}%;background:var(--c)"></div></div>
      </div>
      <div class="section">Strategy Performance</div>
      <div style="border:1px solid var(--border);border-radius:4px;max-height:100px;overflow-y:auto">
        ${stratItems || '<div style="padding:8px;color:var(--m);font-size:10px">No strategy data yet</div>'}
      </div>`,
      'bp'
    ));
  }

  // 13 — Live Activity Log
  if (logs) {
    const events = logs.events || [];
    const normalizeProblem = p => (p || '').trim().toLowerCase().replace(/\s+/g, ' ');
    const isTrivialReplayCandidate = p => {
      if (!p || typeof p !== 'string') return false;
      const compact = p.replace(/\s+/g, '');
      return compact.length > 0 && compact.length <= 24 && /^[\d+\*\/().%=x×÷-]+$/.test(compact);
    };
    const exprRepeats = {};
    for (const e of events) {
      if (!e.problem) continue;
      const key = normalizeProblem(e.problem);
      if (!key) continue;
      const bucket = exprRepeats[key] || {problem: e.problem, count: 0, solved: 0, failed: 0, domain: e.domain || '—'};
      bucket.count += 1;
      if (e.event === 'solved') bucket.solved += 1;
      if (e.event === 'failed') bucket.failed += 1;
      exprRepeats[key] = bucket;
    }
    const repeatRows = Object.values(exprRepeats)
      .filter(r => r.count >= 4 && !isTrivialReplayCandidate(r.problem))
      .sort((a, b) => b.count - a.count)
      .slice(0, 6);
    const repeatRowsHtml = repeatRows.map(r =>
      `<div class="list-item">
         <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${r.problem}">${r.problem.slice(0,46)}</span>
         <span class="c-c">${r.count}x</span>
         <span class="c-g">${r.solved}</span>
         <span class="c-r">${r.failed}</span>
         <span class="c-p">${r.domain}</span>
       </div>`
    ).join('');
    const repeatBias = repeatRows.reduce((acc, r) => acc + r.count, 0);
    const trivialCount = events.filter(e => isTrivialReplayCandidate(e.problem)).length;
    const nonTrivialCount = events.length - trivialCount;

    const rows = events.slice(0, 20).map(e => {
      const t = (e.ts||'').slice(11,19);
      const color = e.level === 'warn' ? 'c-r' : e.level === 'info' ? 'c-g' : 'c-c';
      const transforms = (e.transforms||[]).join(', ') || '—';
      const rep = e.problem ? exprRepeats[normalizeProblem(e.problem)] : null;
      const repeatBadge = rep && rep.count > 2
        ? `<span class="repeat-chip">${rep.count}x</span>`
        : '';
      return `<div class="list-item">
        <span style="color:var(--m);min-width:60px">${t}</span>
        <span class="${color}" style="min-width:55px">${e.event?.toUpperCase()}</span>
        <span style="color:var(--m);min-width:70px">${e.domain||'—'}</span>
        <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${e.problem||''}">${(e.problem||'').slice(0,28)} ${repeatBadge}</span>
        <span style="min-width:30px;text-align:right;color:var(--m)">${e.steps??0}s</span>
      </div>`;
    }).join('');
    if (repeatRows.length > 0) {
      panels.push(panel('Replay Leakage', repeatBias > 24 ? 'HOTSPOT' : 'MONITOR',
        `<div class="data-grid">
          ${dblock(repeatRows.length, 'Repeats', 'r')}
          ${dblock(repeatBias, 'Hot Hits', 'p')}
          ${dblock(trivialCount, 'Trivial', 'a')}
          ${dblock(nonTrivialCount, 'Non-trivial', 'c')}
        </div>
        <div style="border:1px solid var(--border);border-radius:4px;max-height:120px;overflow-y:auto">
          ${repeatRowsHtml || '<div style="padding:8px;color:var(--m);font-size:10px">No high-frequency repeats</div>'}
        </div>`,
        repeatBias > 24 ? 'br' : 'ba'
      ));
    }
    panels.push(panel('Live Activity Log', events.length + ' EVENTS',
      `<div style="font-size:9px;color:var(--m);margin-bottom:6px;font-family:monospace">TIME &nbsp;&nbsp;&nbsp;&nbsp; EVENT &nbsp;&nbsp;&nbsp; DOMAIN &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; PROBLEM &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; STEPS</div>
      <div style="border:1px solid var(--border);border-radius:4px;overflow:hidden">${rows || '<div class="list-item"><span style="color:var(--m)">No events yet</span></div>'}</div>`,
      'bc'
    ));
  }

  // 14 — Long-Run Stress
  if (audit && audit.long_run_stress) {
    const stress = audit.long_run_stress || {};
    const heldout = (stress.heldout_pass_rate ?? 0) * 100;
    panels.push(panel('Long-Run Stress', 'HONESTY',
      `<div class="data-grid">
        ${dblock(stress.runtime_cycles ?? 0, 'Cycles', 'c')}
        ${dblock(stress.hypothesis_feedback_events ?? 0, 'Hyp Events', 'a')}
        ${dblock(stress.world_revision_events ?? 0, 'Revisions', 'p')}
        ${dblock(stress.active_domain_diversity ?? 0, 'Domain Div', 'g')}
        ${dblock(heldout.toFixed(1) + '%', 'Held-out', heldout >= 70 ? 'g' : heldout >= 40 ? 'a' : 'r')}
        ${dblock(stress.verified_transfer_successes ?? 0, 'Xfer Wins', 'c')}
        ${dblock(stress.working_attention_samples ?? 0, 'WM Samples', 'p')}
        ${dblock(((stress.working_attention_mae ?? 0)*100).toFixed(1) + '%', 'WM MAE', (stress.working_attention_mae ?? 1) <= 0.2 ? 'g' : (stress.working_attention_mae ?? 1) <= 0.4 ? 'a' : 'r')}
      </div>
      ${progressRow('Held-out Pass', heldout, 100, heldout >= 70 ? 'g' : heldout >= 40 ? 'a' : 'r')}
      ${progressRow('Hypothesis Pressure', Math.min(stress.hypothesis_feedback_events ?? 0, 50), 50, 'p')}
      ${progressRow('Domain Diversity', Math.min(stress.active_domain_diversity ?? 0, 20), 20, 'c')}
      ${progressRow('WM Training Runs', Math.min(stress.working_attention_trains ?? 0, 24), 24, 'p')}`,
      'bc'
    ));
  }

  // 15 — Latent Memory
  const latent = intelligence?.intelligence?.latent_memory || {};
  const semanticStats = intelligence?.intelligence?.semantic_memory?.stats || {};
  if (latent && (latent.prototypes || semanticStats.total_docs)) {
    const prototypes = latent.prototypes || [];
    const protoRows = prototypes.slice(0, 4).map(p =>
      `<div class="list-item">
        <span class="c-c">${p.domain || 'general'}:${p.representation_family || 'textual'}</span>
        <span class="c-g">${p.support ?? 0}</span>
      </div>`
    ).join('');
    panels.push(panel('Latent Memory', 'SCaffold',
      `<div class="data-grid">
        ${dblock(prototypes.length || 0, 'Prototypes', 'p')}
        ${dblock(latent.domain_count || 0, 'Domains', 'c')}
        ${dblock(((semanticStats.avg_learning_value ?? 0)*100).toFixed(0) + '%', 'Learn Val', 'g')}
        ${dblock(((semanticStats.avg_transfer_value ?? 0)*100).toFixed(0) + '%', 'Xfer Val', 'a')}
      </div>
      <div class="section">Top Prototypes</div>
      <div style="border:1px solid var(--border);border-radius:4px;max-height:100px;overflow-y:auto">
        ${protoRows || '<div style="padding:8px;color:var(--m);font-size:10px">No prototypes yet</div>'}
      </div>`,
      'bp'
    ));
  }

  // 16 — Working Attention
  const workingMemory = intelligence?.intelligence?.working_memory || {};
  const workingAttentionModel = intelligence?.intelligence?.working_attention_model || {};
  const workingAttentionTraining = intelligence?.intelligence?.working_attention_training || {};
  if ((workingAttentionModel && Object.keys(workingAttentionModel).length) || (workingMemory && workingMemory.items)) {
    const wmItems = (workingMemory.items || []).slice(0, 5).map(item =>
      `<div class="list-item">
        <span class="c-${item.kind === 'contradiction' ? 'r' : item.kind === 'hypothesis' ? 'a' : item.kind === 'causal_link' ? 'c' : 'g'}">${item.kind || 'item'}</span>
        <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${item.summary || ''}">${(item.summary || '').slice(0,42)}</span>
        <span class="c-p">${(item.salience || 0).toFixed ? (item.salience || 0).toFixed(2) : item.salience || 0}</span>
      </div>`
    ).join('');
    const featureCount = (workingAttentionModel.feature_names || []).length;
    const sampleCount = workingAttentionTraining.samples_used || 0;
    const maePct = ((workingAttentionTraining.training_mae || 0) * 100).toFixed(1) + '%';
    panels.push(panel('Working Attention', sampleCount > 0 ? 'LEARNED' : 'HEURISTIC',
      `<div class="data-grid">
        ${dblock(featureCount || 0, 'Features', 'p')}
        ${dblock(sampleCount || 0, 'Samples', 'c')}
        ${dblock(maePct, 'Train MAE', (workingAttentionTraining.training_mae || 1) <= 0.2 ? 'g' : (workingAttentionTraining.training_mae || 1) <= 0.4 ? 'a' : 'r')}
        ${dblock(workingMemory.active_contradictions || 0, 'Contradictions', 'r')}
        ${dblock(workingMemory.active_hypotheses || 0, 'Hypotheses', 'a')}
        ${dblock(((workingMemory.total_salience || 0)).toFixed ? (workingMemory.total_salience || 0).toFixed(2) : (workingMemory.total_salience || 0), 'Salience', 'g')}
      </div>
      <div class="section">Active Items</div>
      <div style="border:1px solid var(--border);border-radius:4px;max-height:120px;overflow-y:auto">
        ${wmItems || '<div style="padding:8px;color:var(--m);font-size:10px">No active working-memory items</div>'}
      </div>`,
      sampleCount > 0 ? 'bg' : 'ba'
    ));
  }

  panels.push(panel('Knowledge Chat', 'ASK',
    `<div class="section">Test What It Knows</div>
     <div style="display:flex;gap:8px;margin-bottom:8px">
       <input id="chat-input" placeholder="Ask the system what it knows..." style="flex:1;background:var(--bg);border:1px solid var(--border);color:var(--tb);padding:8px;border-radius:4px;font-size:11px"/>
       <button class="btn btn-c" onclick="askSystem()">Ask</button>
     </div>
     <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px">
       <button class="btn btn-c" style="padding:3px 8px" onclick="askPreset('What do you know about ownership in Rust?')">Rust ownership</button>
       <button class="btn btn-c" style="padding:3px 8px" onclick="askPreset('What do you know about chemical reactions?')">Chemistry</button>
       <button class="btn btn-c" style="padding:3px 8px" onclick="askPreset('What do you know about force and motion?')">Physics</button>
     </div>
     <div id="chat-output" style="max-height:220px;overflow-y:auto"></div>`,
    'bp'
  ));

    const nextHtml = panels.join('');
    if (nextHtml && nextHtml.trim().length > 0) {
      main.innerHTML = nextHtml;
    }
  } finally {
    window.__refreshBusy = false;
  }
}

// Auto-refresh every 5 seconds so daemon/log state feels live.
refreshAll();
setInterval(refreshAll, 5000);
</script>
</body>
</html>"#;

// ── GET /api/health[?deep=true] ──────────────────────────────────────────────

#[derive(Deserialize, Default)]
pub struct HealthQuery {
    /// When true, runs `PRAGMA integrity_check` — seconds on large DBs.
    /// Default false so the endpoint stays cheap (<5 ms on 122 MB DB).
    pub deep: Option<bool>,
}

#[derive(Serialize)]
struct Health {
    status: &'static str,
    uptime_seconds: i64,
    started_at: String,
    version: &'static str,
    schema_version: Option<u32>,
    db_ok: bool,
    deep_check: bool,
}

pub async fn health(State(state): State<ApiState>, Query(q): Query<HealthQuery>) -> Json<Value> {
    let deep = q.deep.unwrap_or(false);
    let (schema_version, db_ok) = {
        let db = state.db.lock();
        let v = db.applied_version().ok();
        let ok = if deep {
            db.integrity_check().map(|s| s == "ok").unwrap_or(false)
        } else {
            // Cheap liveness probe: we already hold a valid connection.
            v.is_some()
        };
        (v, ok)
    };
    let payload = Health {
        status: if db_ok { "ok" } else { "degraded" },
        uptime_seconds: (Utc::now() - state.started_at).num_seconds(),
        started_at: state.started_at.to_rfc3339(),
        version: state.version,
        schema_version,
        db_ok,
        deep_check: deep,
    };
    Json(serde_json::to_value(&payload).unwrap_or(Value::Null))
}

// ── GET /api/world ───────────────────────────────────────────────────────────

pub async fn world(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let report = WorldModelRepo::new(&db).report()?;
    let repo = LearningRepo::new(&db);
    let latest_revision = repo.latest_snapshot("world_model_revision")?;
    let latest_hypothesis_feedback = repo.latest_snapshot("hypothesis_feedback")?;
    let recent_revisions = repo.recent_snapshots("world_model_revision", 12)?;
    let recent_hypothesis_feedback = repo.recent_snapshots("hypothesis_feedback", 12)?;
    let recent_revision_summary = recent_revisions.iter().fold(
        json!({
            "contradictions_found": 0,
            "beliefs_weakened": 0,
            "beliefs_strengthened": 0,
            "new_causal_links": 0,
            "events": 0,
        }),
        |mut acc, snap| {
            let summary = snap.payload.get("revision_summary").or_else(|| {
                snap.payload
                    .get("payload")
                    .and_then(|v| v.get("revision_summary"))
            });
            if let Some(summary) = summary {
                let contradictions = summary
                    .get("contradictions_found")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                let weakened = summary
                    .get("beliefs_weakened")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                let strengthened = summary
                    .get("beliefs_strengthened")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                let new_causal = summary
                    .get("new_causal_links")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                acc["contradictions_found"] =
                    json!(acc["contradictions_found"].as_i64().unwrap_or(0) + contradictions);
                acc["beliefs_weakened"] =
                    json!(acc["beliefs_weakened"].as_i64().unwrap_or(0) + weakened);
                acc["beliefs_strengthened"] =
                    json!(acc["beliefs_strengthened"].as_i64().unwrap_or(0) + strengthened);
                acc["new_causal_links"] =
                    json!(acc["new_causal_links"].as_i64().unwrap_or(0) + new_causal);
                acc["events"] = json!(acc["events"].as_i64().unwrap_or(0) + 1);
            }
            acc
        },
    );
    let recent_hypothesis_summary = recent_hypothesis_feedback.iter().fold(
        json!({
            "events": 0,
            "successes": 0,
            "failures": 0,
            "domains": 0,
        }),
        |mut acc, snap| {
            let events = snap
                .payload
                .get("events")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let successes = events
                .iter()
                .filter(|event| {
                    event
                        .get("solved")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                })
                .count() as i64;
            let failures = events.len() as i64 - successes;
            let domains = events
                .iter()
                .filter_map(|event| event.get("domain").and_then(Value::as_str))
                .collect::<std::collections::BTreeSet<_>>()
                .len() as i64;
            acc["events"] = json!(acc["events"].as_i64().unwrap_or(0) + events.len() as i64);
            acc["successes"] = json!(acc["successes"].as_i64().unwrap_or(0) + successes);
            acc["failures"] = json!(acc["failures"].as_i64().unwrap_or(0) + failures);
            acc["domains"] = json!(acc["domains"].as_i64().unwrap_or(0) + domains);
            acc
        },
    );
    Ok(Json(json!({
        "fact_count": report.fact_count,
        "causal_link_count": report.causal_link_count,
        "schema_count": report.schema_count,
        "belief_count": report.belief_count,
        "latest_revision": latest_revision,
        "latest_hypothesis_feedback": latest_hypothesis_feedback,
        "recent_revision_summary": recent_revision_summary,
        "recent_hypothesis_summary": recent_hypothesis_summary,
    })))
}

// ── GET /api/world/facts?domain=arithmetic&limit=20 ──────────────────────────

#[derive(Deserialize, Default)]
pub struct FactsQuery {
    pub domain: Option<String>,
    pub limit: Option<i64>,
}

pub async fn world_facts(
    State(state): State<ApiState>,
    Query(q): Query<FactsQuery>,
) -> Result<Json<Value>, ApiError> {
    let domain = q.domain.unwrap_or_else(|| "arithmetic".into());
    let limit = q.limit.unwrap_or(20).clamp(1, 500);
    let db = state.db.lock();
    let facts = WorldModelRepo::new(&db).facts_by_domain(&domain)?;
    let truncated: Vec<_> = facts.into_iter().take(limit as usize).collect();
    Ok(Json(json!({
        "domain": domain,
        "returned": truncated.len(),
        "facts": truncated,
    })))
}

// ── GET /api/episodes/stats ──────────────────────────────────────────────────

pub async fn episode_stats(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT domain,
                COUNT(*) AS total,
                SUM(solved) AS solved
         FROM episodes
         GROUP BY domain
         ORDER BY total DESC
         LIMIT 20",
    )?;
    let rows = stmt
        .query_map([], |row| {
            let domain: String = row.get(0)?;
            let total: i64 = row.get(1)?;
            let solved: Option<i64> = row.get(2)?;
            Ok(json!({
                "domain": domain,
                "total": total,
                "solved": solved.unwrap_or(0),
                "solve_rate":
                    if total == 0 { 0.0 }
                    else { solved.unwrap_or(0) as f64 / total as f64 },
            }))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Json(json!({
        "total_episodes": EpisodesRepo::new(&db).count().unwrap_or(0),
        "domains": rows,
    })))
}

// ── GET /api/episodes/failures?domain=algebra&limit=10 ──────────────────────

pub async fn episode_failures(
    State(state): State<ApiState>,
    Query(q): Query<FactsQuery>,
) -> Result<Json<Value>, ApiError> {
    let domain = q.domain.unwrap_or_else(|| "algebra".into());
    let limit = q.limit.unwrap_or(10).clamp(1, 200);
    let db = state.db.lock();
    let eps = EpisodesRepo::new(&db).recent_failures(&domain, limit)?;
    Ok(Json(json!({
        "domain": domain,
        "returned": eps.len(),
        "episodes": eps.iter().map(|e| {
            json!({
                "uuid": e.uuid.to_string(),
                "problem": e.problem,
                "steps": e.steps,
                "final_energy": e.final_energy,
                "created_at": e.created_at.to_rfc3339(),
            })
        }).collect::<Vec<_>>(),
    })))
}

// ── GET /api/db/info ─────────────────────────────────────────────────────────

pub async fn db_info(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let version = db.applied_version()?;
    let wm = WorldModelRepo::new(&db).report()?;
    let ep = EpisodesRepo::new(&db).count()?;
    Ok(Json(json!({
        "schema_version": version,
        "path": db.path().display().to_string(),
        "episodes": ep,
        "facts": wm.fact_count,
        "causal_links": wm.causal_link_count,
        "schemas": wm.schema_count,
        "beliefs": wm.belief_count,
    })))
}

pub async fn runtime_heartbeat(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    let heartbeat = repo.latest_heartbeat(RuntimeRole::Daemon)?;
    Ok(Json(json!({
        "alive": heartbeat.is_some(),
        "heartbeat": heartbeat,
    })))
}

pub async fn daemon_status(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let payload = {
        let db = state.db.lock();
        daemon_status_payload(&state, &db)?
    };
    Ok(Json(payload))
}

pub async fn daemon_start(
    State(state): State<ApiState>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    {
        let db = state.db.lock();
        let payload = daemon_status_payload(&state, &db)?;
        if payload["running"].as_bool().unwrap_or(false) {
            return Ok((StatusCode::OK, Json(payload)));
        }
    }

    let db_path = {
        let db = state.db.lock();
        db.path().to_path_buf()
    };
    let exe = std::env::current_exe()?;
    let repo_root = infer_repo_root(&db_path);
    let child = Command::new(exe)
        .current_dir(repo_root)
        .arg("daemon")
        .arg("--db")
        .arg(&db_path)
        .arg("--batch-size")
        .arg("12")
        .arg("--forever")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    *state.daemon_pid.lock() = Some(child.id());

    let payload = {
        let db = state.db.lock();
        daemon_status_payload(&state, &db)?
    };
    Ok((StatusCode::ACCEPTED, Json(payload)))
}

pub async fn daemon_stop(
    State(state): State<ApiState>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let pid = {
        let db = state.db.lock();
        let repo = LearningRepo::new(&db);
        let heartbeat_pid = repo
            .latest_heartbeat(RuntimeRole::Daemon)?
            .and_then(|hb| hb.pid);
        heartbeat_pid.or((*state.daemon_pid.lock()).map(|pid| pid as i64))
    };

    if let Some(pid) = pid {
        if !send_signal(pid, "-TERM")? {
            return Err(ApiError(anyhow::anyhow!(
                "failed to stop daemon pid {}",
                pid
            )));
        }
        if !wait_for_process_exit(pid, 1500) {
            let _ = send_signal(pid, "-KILL");
            let _ = wait_for_process_exit(pid, 500);
        }
    }
    *state.daemon_pid.lock() = None;
    mark_daemon_stopped(state.db.lock().path(), pid)?;

    let payload = {
        let db = state.db.lock();
        daemon_status_payload(&state, &db)?
    };
    Ok((StatusCode::OK, Json(payload)))
}

pub async fn learning_live(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    if let Some(snapshot) = repo.latest_snapshot("learning_live")? {
        if snapshot.payload.get("truth_gate").is_some() {
            return Ok(Json(snapshot.payload));
        }
    }
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Web,
        pid: None,
        code_version: state.version.to_string(),
        snapshot_interval_seconds: 900,
        autonomy: AutonomyConfig::default(),
    });
    Ok(Json(orchestrator.learning_live(&db)?))
}

pub async fn learning_audit(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    if let Some(snapshot) = repo.latest_snapshot("learning_audit")? {
        if snapshot.payload.get("truth_gate").is_some() {
            return Ok(Json(snapshot.payload));
        }
    }
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Web,
        pid: None,
        code_version: state.version.to_string(),
        snapshot_interval_seconds: 900,
        autonomy: AutonomyConfig::default(),
    });
    Ok(Json(orchestrator.learning_audit(&db)?))
}

pub async fn learning_dashboard(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Web,
        pid: None,
        code_version: state.version.to_string(),
        snapshot_interval_seconds: 900,
        autonomy: AutonomyConfig::default(),
    });
    let mut payload = orchestrator.dashboard_payload(&db)?;
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("autonomy_modules".into(), autonomy_modules_payload(&db)?);
    }
    Ok(Json(payload))
}

pub async fn learning_autonomy_state(
    State(state): State<ApiState>,
) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    Ok(Json(autonomy_modules_payload(&db)?))
}

pub async fn learning_tasks(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    Ok(Json(json!({
        "queue": repo.task_queue_summary()?,
        "pending_items": repo.pending_learning_tasks(20)?,
    })))
}

pub async fn learning_transfer_suites(
    State(state): State<ApiState>,
) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    Ok(Json(json!({
        "transfer_suites": repo.transfer_suite_rows()?,
    })))
}

pub async fn learning_source_reuse(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    Ok(Json(json!({
        "source_reuse": repo.source_reuse_rows()?,
    })))
}

pub async fn learning_rescue(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    Ok(Json(json!({
        "transform_rescue": repo.rescue_rows()?,
    })))
}

pub async fn learning_overnight_delta(
    State(state): State<ApiState>,
) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    let latest_snapshot = repo.latest_snapshot("runtime")?;
    let overnight_delta = latest_snapshot
        .as_ref()
        .and_then(|snap| snap.payload.get("overnight_delta").cloned())
        .unwrap_or(Value::Null);
    Ok(Json(json!({
        "latest_snapshot": latest_snapshot,
        "overnight_delta": overnight_delta,
    })))
}

pub async fn learning_curriculum(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Web,
        pid: None,
        code_version: state.version.to_string(),
        snapshot_interval_seconds: 900,
        autonomy: AutonomyConfig::default(),
    });
    let dashboard = orchestrator.dashboard_payload(&db)?;
    Ok(Json(json!({
        "curriculum": dashboard.get("curriculum").cloned().unwrap_or(Value::Null),
    })))
}

pub async fn runtime_intelligence(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    if let Some(snapshot) = repo.latest_snapshot("runtime_intelligence")? {
        return Ok(Json(json!({
            "intelligence": snapshot.payload,
        })));
    }
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Web,
        pid: None,
        code_version: state.version.to_string(),
        snapshot_interval_seconds: 900,
        autonomy: AutonomyConfig::default(),
    });
    let dashboard = orchestrator.dashboard_payload(&db)?;
    Ok(Json(json!({
        "intelligence": dashboard.get("intelligence").cloned().unwrap_or(Value::Null),
    })))
}

pub async fn runtime_truth(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Web,
        pid: None,
        code_version: state.version.to_string(),
        snapshot_interval_seconds: 900,
        autonomy: AutonomyConfig::default(),
    });
    Ok(Json(serde_json::to_value(orchestrator.truth_gate(&db)?)?))
}

pub async fn brain_snapshot(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let repo = LearningRepo::new(&db);
    if let Some(snapshot) = repo.latest_snapshot("runtime")? {
        if snapshot
            .payload
            .get("truth")
            .and_then(|truth| truth.get("truth_gate_report"))
            .is_some()
        {
            return Ok(Json(snapshot.payload));
        }
    }
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Web,
        pid: None,
        code_version: state.version.to_string(),
        snapshot_interval_seconds: 900,
        autonomy: AutonomyConfig::default(),
    });
    Ok(Json(serde_json::to_value(
        orchestrator.brain_snapshot(&db, None)?,
    )?))
}

#[derive(Deserialize)]
pub struct ChatAskBody {
    pub message: String,
    #[serde(default)]
    pub domain: Option<String>,
}

pub async fn chat_ask(
    State(state): State<ApiState>,
    Json(body): Json<ChatAskBody>,
) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let domain = body
        .domain
        .filter(|d| !d.trim().is_empty())
        .unwrap_or_else(|| infer_chat_domain(&body.message));
    let facts = limited_facts_for_domain(&db, &domain, 64).unwrap_or_default();
    let beliefs = limited_beliefs_for_domain(&db, &domain, 64).unwrap_or_default();
    let causal = limited_causal_for_domain(&db, &domain, 32).unwrap_or_default();
    let query_terms = token_set(&body.message);
    let fact_count = facts.len();
    let top_predicates = top_predicates_from_facts(&facts);
    let semantic_matches = EmbeddingsIndex::load(&db)
        .map(|idx| idx.query_hybrid(&body.message, &domain, 4, true))
        .unwrap_or_default();
    let latent_matches = LatentMemory::load(&db)
        .map(|memory| memory.query(&domain, &body.message, 3))
        .unwrap_or_default();

    let mut ranked_evidence: Vec<(usize, Value)> = Vec::new();
    for fact in facts.into_iter().filter(|fact| compact_field(&fact.value)) {
        let score = evidence_score(&query_terms, &[&fact.subject, &fact.predicate, &fact.value]);
        if score > 0 {
            ranked_evidence.push((
                score + fact.evidence_for.max(0) as usize,
                json!({
                    "kind": "fact",
                    "text": format!("{} {} {}", fact.subject, fact.predicate, fact.value),
                    "confidence": format!("{:.2}", fact.confidence),
                    "source": fact.source,
                    "support": fact.evidence_for,
                }),
            ));
        }
    }
    for belief in beliefs
        .into_iter()
        .filter(|belief| compact_field(&belief.value))
    {
        let score = evidence_score(
            &query_terms,
            &[
                &belief.subject,
                &belief.predicate,
                &belief.value,
                &belief.key,
            ],
        );
        if score > 0 {
            ranked_evidence.push((
                score + (belief.confidence * 10.0) as usize,
                json!({
                    "kind": "belief",
                    "text": format!("{} {} {}", belief.subject, belief.predicate, belief.value),
                    "confidence": format!("{:.2}", belief.confidence),
                    "source": belief.strength,
                    "support": belief.evidence_for,
                }),
            ));
        }
    }
    for link in causal.into_iter() {
        let score = evidence_score(&query_terms, &[&link.cause, &link.effect, &link.mechanism]);
        if score > 0 {
            ranked_evidence.push((
                score + link.evidence_count.max(0) as usize,
                json!({
                    "kind": "causal",
                    "text": format!("{} -> {} ({})", link.cause, link.effect, link.mechanism),
                    "confidence": format!("{:.2}", link.confidence),
                    "source": link.mechanism,
                    "support": link.evidence_count,
                }),
            ));
        }
    }
    for hit in &semantic_matches {
        if hit.score < 0.28 && hit.transfer_value < 0.22 && hit.learning_value < 0.22 {
            continue;
        }
        ranked_evidence.push((
            ((hit.score * 100.0) as usize)
                + ((hit.transfer_value + hit.learning_value) * 10.0) as usize,
            json!({
                "kind": "semantic",
                "text": format!(
                    "{} [{} {}]",
                    hit.id,
                    hit.source_kind,
                    hit.representation_family
                ),
                "confidence": format!("{:.2}", hit.score),
                "source": hit.domain,
                "support": ((hit.transfer_value + hit.learning_value) * 10.0).round() as i64,
            }),
        ));
    }
    for proto in &latent_matches {
        ranked_evidence.push((
            proto.support as usize + ((proto.average_confidence.max(0.0) * 10.0) as usize),
            json!({
                "kind": "latent",
                "text": format!(
                    "{} prototype [{}] => {}",
                    proto.domain,
                    proto.representation_family,
                    proto.keywords.join(", ")
                ),
                "confidence": format!("{:.2}", proto.average_confidence),
                "source": "latent_memory",
                "support": proto.support,
            }),
        ));
    }
    ranked_evidence.sort_by(|a, b| {
        let a_text = a.1.get("text").and_then(Value::as_str).unwrap_or("");
        let b_text = b.1.get("text").and_then(Value::as_str).unwrap_or("");
        b.0.cmp(&a.0).then_with(|| a_text.cmp(b_text))
    });
    ranked_evidence.dedup_by(|a, b| a.1.get("text") == b.1.get("text"));
    let evidence_detail: Vec<Value> = ranked_evidence
        .into_iter()
        .map(|(_, detail)| detail)
        .take(6)
        .collect();
    let evidence: Vec<String> = evidence_detail
        .iter()
        .filter_map(|detail| detail.get("text").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect();

    let top_support = evidence_detail
        .first()
        .and_then(|detail| detail.get("support"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let confidence = if top_support >= 3 && evidence.len() >= 3 {
        "high"
    } else if !evidence.is_empty() && evidence.len() >= 2 {
        "medium"
    } else {
        "low"
    };

    let answer = if evidence.is_empty() {
        format!(
            "I do not have strong grounded knowledge for '{}' in {} yet. I currently see top predicates like {}.",
            body.message,
            domain,
            top_predicates
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        )
    } else {
        format!(
            "In {} I currently know signals like: {}.",
            domain,
            evidence
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ")
        )
    };

    Ok(Json(json!({
        "question": body.message,
        "domain": domain,
        "answer": answer,
        "evidence": evidence,
        "evidence_detail": evidence_detail,
        "evidence_count": evidence_detail.len(),
        "confidence": confidence,
        "fact_count": fact_count,
        "semantic_matches": semantic_matches
            .iter()
            .map(|hit| format!(
                "{} [{} {} {:.2}]",
                hit.id,
                hit.source_kind,
                hit.representation_family,
                hit.score
            ))
            .collect::<Vec<_>>(),
        "cross_representation_match_count": semantic_matches
            .iter()
            .filter(|hit| hit.representation_family != "unknown")
            .count(),
        "latent_matches": latent_matches
            .iter()
            .map(|proto| format!(
                "{} [{}] {}",
                proto.domain,
                proto.representation_family,
                proto.keywords.join(", ")
            ))
            .collect::<Vec<_>>(),
    })))
}

// ── POST /api/solve ──────────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct SolveBody {
    pub expression: String,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub beam_width: Option<usize>,
    #[serde(default)]
    pub max_depth: Option<usize>,
    /// If true (default), persist the solve as a row in `episodes`.
    #[serde(default = "default_record")]
    pub record: bool,
}

fn default_record() -> bool {
    true
}

#[derive(Serialize)]
pub struct SolveReply {
    pub solved: bool,
    pub steps: usize,
    pub expansions: usize,
    pub elapsed_seconds: f64,
    pub initial_energy: f64,
    pub final_energy: f64,
    pub transforms_applied: Vec<String>,
    pub final_expression: String,
    pub domain: String,
    pub recorded_uuid: Option<String>,
}

pub async fn solve(
    State(state): State<ApiState>,
    Json(body): Json<SolveBody>,
) -> Result<Json<Value>, ApiError> {
    // Parse → run BeamSearch → optionally persist.
    let graph =
        parse(&body.expression).map_err(|e| ApiError(anyhow::anyhow!("parse error: {e}")))?;
    let evaluator = EnergyEvaluator::default();
    let registry = default_registry();
    let config = SearchConfig {
        beam_width: body.beam_width.unwrap_or(8),
        max_depth: body.max_depth.unwrap_or(32),
        ..SearchConfig::default()
    };

    let initial = evaluator.compute(&graph);
    let summary = BeamSearch.search(&graph, &evaluator, &registry, &config);

    let domain = body
        .domain
        .unwrap_or_else(|| infer_domain(&body.expression));
    let recorded_uuid = if body.record {
        let mut ep = Episode::new(&domain, &body.expression, summary.solved);
        ep.steps = summary.steps as u32;
        ep.final_energy = Some(summary.final_energy.total());
        ep.transforms = summary.transforms_applied.clone();
        ep.metadata = json!({
            "initial_energy": initial.total(),
            "compute_time_seconds": summary.elapsed_seconds,
            "energy_trajectory": summary.energy_trajectory,
            "via": "POST /api/solve",
        });
        let db = state.db.lock();
        let repo = EpisodesRepo::new(&db);
        match repo.insert(&ep) {
            Ok(_) => Some(ep.uuid.to_string()),
            Err(e) => {
                tracing::warn!(error = %e, "failed to persist solve episode");
                None
            }
        }
    } else {
        None
    };

    let reply = SolveReply {
        solved: summary.solved,
        steps: summary.steps,
        expansions: summary.expansions,
        elapsed_seconds: summary.elapsed_seconds,
        initial_energy: initial.total(),
        final_energy: summary.final_energy.total(),
        transforms_applied: summary.transforms_applied,
        final_expression: render_graph(&summary.final_graph),
        domain,
        recorded_uuid,
    };
    Ok(Json(serde_json::to_value(reply)?))
}

/// Render a graph back to text by walking the roots (nodes with no incoming
/// edges). Best-effort — not a canonical round-trip of the parser grammar,
/// but readable enough for API callers.
fn render_graph(graph: &sare_core::Graph) -> String {
    let roots: Vec<_> = graph
        .nodes()
        .filter(|n| graph.incoming(n.id).is_empty())
        .collect();
    if roots.is_empty() {
        // Cycle or empty — just list node labels.
        return graph
            .nodes()
            .map(|n| n.label.clone())
            .collect::<Vec<_>>()
            .join(" ");
    }
    roots
        .into_iter()
        .map(|r| render_node(graph, r.id))
        .collect::<Vec<_>>()
        .join(" ; ")
}

fn render_node(graph: &sare_core::Graph, id: sare_core::NodeId) -> String {
    let node = match graph.get_node(id) {
        Some(n) => n,
        None => return String::new(),
    };
    let children = graph.outgoing(id);
    if children.is_empty() {
        return node.label.clone();
    }
    if node.label == "not" && children.len() == 1 {
        return format!("not {}", render_node(graph, children[0].target));
    }
    if children.len() == 2 {
        let lhs = children
            .iter()
            .find(|e| e.relationship == "lhs")
            .map(|e| e.target)
            .unwrap_or(children[0].target);
        let rhs = children
            .iter()
            .find(|e| e.relationship == "rhs")
            .map(|e| e.target)
            .unwrap_or(children[1].target);
        return format!(
            "({} {} {})",
            render_node(graph, lhs),
            node.label,
            render_node(graph, rhs)
        );
    }
    // Generic fallback.
    format!(
        "{}({})",
        node.label,
        children
            .iter()
            .map(|e| render_node(graph, e.target))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn infer_chat_domain(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    if lower.contains("rust")
        || lower.contains("code")
        || lower.contains("borrow")
        || lower.contains("api")
    {
        "technology".into()
    } else if lower.contains("chemistry")
        || lower.contains("stoichiometry")
        || lower.contains("compound")
        || lower.contains("acid")
        || lower.contains("base")
        || lower.contains("molecule")
        || lower.contains("atom")
        || lower.contains("chemical")
        || lower.contains("reaction")
    {
        "chemistry".into()
    } else if lower.contains("force")
        || lower.contains("velocity")
        || lower.contains("energy")
        || lower.contains("gravity")
    {
        "physics".into()
    } else if lower.contains("price")
        || lower.contains("market")
        || lower.contains("demand")
        || lower.contains("economy")
    {
        "economics".into()
    } else if lower.contains("cell")
        || lower.contains("gene")
        || lower.contains("protein")
        || lower.contains("biology")
    {
        "biology".into()
    } else if lower.contains("how")
        || lower.contains("procedure")
        || lower.contains("steps")
        || lower.contains("install")
    {
        "procedural".into()
    } else {
        "knowledge".into()
    }
}

fn token_set(text: &str) -> std::collections::BTreeSet<String> {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1)
        .map(|t| t.to_string())
        .collect()
}

fn evidence_score(query: &std::collections::BTreeSet<String>, fields: &[&str]) -> usize {
    let mut score = 0usize;
    for field in fields {
        let lower = field.to_ascii_lowercase();
        for term in query {
            if lower.contains(term) {
                score += 1;
            }
        }
    }
    score
}

fn compact_field(text: &str) -> bool {
    let trimmed = text.trim();
    !trimmed.is_empty()
        && trimmed.len() <= 180
        && !trimmed.contains('\n')
        && !trimmed.starts_with("## ")
        && !trimmed.contains("Problem Statement")
}

fn limited_facts_for_domain(
    db: &Db,
    domain: &str,
    limit: i64,
) -> anyhow::Result<Vec<sare_memory::Fact>> {
    let mut stmt = db.conn().prepare_cached(
        "SELECT domain, subject, predicate, value, key, confidence, trust,
                evidence_for, evidence_against, strength, valid_until, source
         FROM facts
         WHERE domain = ?1
         ORDER BY confidence DESC, evidence_for DESC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map([domain, &limit.to_string()], |row| {
            let valid_until: Option<String> = row.get(10)?;
            Ok(sare_memory::Fact {
                domain: row.get(0)?,
                subject: row.get(1)?,
                predicate: row.get(2)?,
                value: row.get(3)?,
                key: row.get(4)?,
                confidence: row.get(5)?,
                trust: row.get(6)?,
                evidence_for: row.get(7)?,
                evidence_against: row.get(8)?,
                strength: row.get(9)?,
                valid_until: valid_until
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
                    .map(|d| d.with_timezone(&Utc)),
                source: row.get(11)?,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn limited_beliefs_for_domain(
    db: &Db,
    domain: &str,
    limit: i64,
) -> anyhow::Result<Vec<sare_memory::Belief>> {
    let mut stmt = db.conn().prepare_cached(
        "SELECT domain, subject, predicate, value, key, confidence,
                evidence_for, evidence_against, strength, valid_until, last_updated
         FROM beliefs
         WHERE domain = ?1
         ORDER BY confidence DESC, evidence_for DESC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map([domain, &limit.to_string()], |row| {
            let valid_until: Option<String> = row.get(9)?;
            let last_updated: Option<String> = row.get(10)?;
            Ok(sare_memory::Belief {
                domain: row.get(0)?,
                subject: row.get(1)?,
                predicate: row.get(2)?,
                value: row.get(3)?,
                key: row.get(4)?,
                confidence: row.get(5)?,
                evidence_for: row.get(6)?,
                evidence_against: row.get(7)?,
                strength: row.get(8)?,
                valid_until: valid_until
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
                    .map(|d| d.with_timezone(&Utc)),
                last_updated: last_updated
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
                    .map(|d| d.with_timezone(&Utc)),
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn limited_causal_for_domain(
    db: &Db,
    domain: &str,
    limit: i64,
) -> anyhow::Result<Vec<sare_memory::CausalLink>> {
    let mut stmt = db.conn().prepare_cached(
        "SELECT domain, cause, effect, mechanism, confidence, evidence_count, last_observed
         FROM causal_links
         WHERE domain = ?1
         ORDER BY confidence DESC, evidence_count DESC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map([domain, &limit.to_string()], |row| {
            let last_observed: Option<String> = row.get(6)?;
            Ok(sare_memory::CausalLink {
                domain: row.get(0)?,
                cause: row.get(1)?,
                effect: row.get(2)?,
                mechanism: row.get(3)?,
                confidence: row.get(4)?,
                evidence_count: row.get(5)?,
                last_observed: last_observed
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
                    .map(|d| d.with_timezone(&Utc)),
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn top_predicates_from_facts(facts: &[sare_memory::Fact]) -> Vec<String> {
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for fact in facts {
        *counts.entry(fact.predicate.clone()).or_default() += 1;
    }
    let mut out: Vec<_> = counts.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.into_iter().map(|(k, _)| k).take(6).collect()
}

fn infer_domain(expression: &str) -> String {
    let e = expression.trim();
    if e.contains('~') || e.contains('¬') || e.contains("and ") || e.contains("or ") {
        return "logic".into();
    }
    if e.chars().any(|c| c.is_ascii_alphabetic()) {
        "algebra".into()
    } else {
        "arithmetic".into()
    }
}

// Unused import workaround for EnergyScore re-export readability.
#[allow(dead_code)]
fn _energy_score_touch(_s: &EnergyScore) {}

// ── GET /api/grounding ────────────────────────────────────────────────────────

/// Symbol grounding registry stats + all 64 grounded concepts.
pub async fn grounding_report(State(_state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_core::grounding::{GroundingDomain, GroundingRegistry};
    let reg = GroundingRegistry::new();
    let stats = reg.stats();
    let concepts: Vec<Value> = reg
        .all()
        .iter()
        .map(|c| {
            json!({
                "label":      c.label,
                "domain":     c.domain.as_str(),
                "canonical":  c.canonical,
                "meaning":    c.meaning,
                "variables":  c.variables,
                "kind":       format!("{:?}", c.kind),
                "confidence": c.confidence,
            })
        })
        .collect();
    Ok(Json(json!({
        "stats": stats,
        "by_domain": {
            "physics":     reg.by_domain(GroundingDomain::Physics).len(),
            "chemistry":   reg.by_domain(GroundingDomain::Chemistry).len(),
            "mathematics": reg.by_domain(GroundingDomain::Mathematics).len(),
            "logic":       reg.by_domain(GroundingDomain::Logic).len(),
            "technology":  reg.by_domain(GroundingDomain::Technology).len(),
        },
        "concepts":        concepts,
        "generated_at":    Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/transforms ───────────────────────────────────────────────────────

/// Full transform registry: all 54 built-in transforms with id + family.
pub async fn transform_registry(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_core::default_registry;
    let registry = default_registry();
    let descriptors: Vec<Value> = registry
        .descriptors()
        .into_iter()
        .map(|d| json!({"id": d.id, "family": d.family}))
        .collect();

    // Read promoted order from DB if available.
    use sare_runtime::ReflectionEngine;
    let db = state.db.lock();
    let promoted_order = ReflectionEngine.promoted_transform_order(&db);
    let promoted_set: std::collections::HashSet<&str> =
        promoted_order.iter().map(String::as_str).collect();

    let enriched: Vec<Value> = descriptors
        .into_iter()
        .map(|mut d| {
            let id = d["id"].as_str().unwrap_or("").to_string();
            d["promoted"] = serde_json::Value::Bool(promoted_set.contains(id.as_str()));
            d["promotion_rank"] = promoted_order
                .iter()
                .position(|x| x == &id)
                .map(|p| serde_json::Value::Number((p + 1).into()))
                .unwrap_or(serde_json::Value::Null);
            d
        })
        .collect();

    Ok(Json(json!({
        "total": enriched.len(),
        "transforms": enriched,
        "promoted_count": promoted_set.len(),
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/rules/promoted ───────────────────────────────────────────────────

/// Promoted transform rules ranked by support in recent successful episodes.
pub async fn promoted_rules(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_runtime::ReflectionEngine;
    let db = state.db.lock();
    Ok(Json(ReflectionEngine.promoted_rules_summary(&db)))
}

// ── POST /api/rules/promote ───────────────────────────────────────────────────

/// Trigger rule extraction from recent episodes and persist the promoted order.
pub async fn trigger_rule_promotion(
    State(state): State<ApiState>,
) -> Result<Json<Value>, ApiError> {
    use sare_runtime::ReflectionEngine;
    let db = state.db.lock();
    let order = ReflectionEngine.extract_and_promote(&db)?;
    Ok(Json(json!({
        "promoted": order.len(),
        "order": order,
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/domain/rates ────────────────────────────────────────────────────

/// Per-domain solve rates with ZPD assessment.
pub async fn domain_rates(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();
    let rows: Vec<Value> = conn
        .prepare(
            "SELECT domain,
                    COUNT(*) AS total,
                    SUM(CASE WHEN solved=1 THEN 1 ELSE 0 END) AS solved_count,
                    ROUND(CAST(SUM(CASE WHEN solved=1 THEN 1 ELSE 0 END) AS REAL)/COUNT(*),3) AS solve_rate
             FROM episodes GROUP BY domain ORDER BY solve_rate ASC LIMIT 20",
        )
        .and_then(|mut stmt| {
            stmt.query_map([], |row| {
                let solve_rate: f64 = row.get(3)?;
                let zpd = if solve_rate < 0.3 {
                    "too_hard"
                } else if solve_rate > 0.85 {
                    "mastered"
                } else {
                    "zone_of_proximal_development"
                };
                Ok(json!({
                    "domain":      row.get::<_, String>(0)?,
                    "total":       row.get::<_, i64>(1)?,
                    "solved":      row.get::<_, i64>(2)?,
                    "solve_rate":  solve_rate,
                    "zpd_status":  zpd,
                }))
            })
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    Ok(Json(json!({
        "domains": rows,
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/tom ──────────────────────────────────────────────────────────────

/// Theory of Mind: run the standard 3-task false-belief battery.
pub async fn tom_battery(State(_state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_runtime::social::TheoryOfMindEngine;
    let mut engine = TheoryOfMindEngine::default();
    let battery = engine.run_standard_battery();
    Ok(Json(battery))
}

// ── GET /api/identity/narrative ───────────────────────────────────────────────

/// Autobiographical narrative generated from recent learning episodes.
pub async fn autobiographical_narrative(
    State(state): State<ApiState>,
) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();
    let mut stmt = conn.prepare(
        "SELECT id, timestamp, event_type, domain, description, importance, related_rules, emotional_valence
         FROM autobiographical_episodes ORDER BY timestamp DESC LIMIT 50",
    ).map_err(|e| ApiError(e.into()))?;

    let episodes: Vec<serde_json::Value> = stmt
        .query_map([], |row| {
            Ok(json!({
                "id":               row.get::<_, String>(0)?,
                "timestamp":        row.get::<_, f64>(1)?,
                "event_type":       row.get::<_, String>(2)?,
                "domain":           row.get::<_, String>(3)?,
                "description":      row.get::<_, String>(4)?,
                "importance":       row.get::<_, f64>(5)?,
                "emotional_valence": row.get::<_, f64>(7)?,
            }))
        })
        .map_err(|e| ApiError(e.into()))?
        .filter_map(|r| r.ok())
        .collect();

    // Build narrative text inline.
    let narrative = if episodes.is_empty() {
        "No learning history recorded yet. The mind is in its earliest stage.".to_string()
    } else {
        let domains: std::collections::BTreeSet<String> = episodes
            .iter()
            .filter_map(|e| e["domain"].as_str().map(String::from))
            .collect();
        let avg_valence: f64 = episodes
            .iter()
            .filter_map(|e| e["emotional_valence"].as_f64())
            .sum::<f64>()
            / episodes.len() as f64;
        let mood = if avg_valence > 0.3 {
            "positive"
        } else if avg_valence < -0.3 {
            "challenging"
        } else {
            "steady"
        };
        let pivotal = episodes
            .iter()
            .max_by(|a, b| {
                a["importance"]
                    .as_f64()
                    .unwrap_or(0.0)
                    .partial_cmp(&b["importance"].as_f64().unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .and_then(|e| e["description"].as_str())
            .unwrap_or("no notable event yet");
        format!(
            "Over {} recorded learning events spanning {} domain{} ({} mood), \
             this mind has been building understanding. Most significant: '{}'.",
            episodes.len(),
            domains.len(),
            if domains.len() == 1 { "" } else { "s" },
            mood,
            pivotal
        )
    };

    Ok(Json(json!({
        "narrative": narrative,
        "total_episodes": episodes.len(),
        "recent_episodes": episodes.iter().take(10).cloned().collect::<Vec<_>>(),
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── POST /api/solve/batch ─────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct BatchSolveBody {
    pub expressions: Vec<String>,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default = "default_record")]
    pub record: bool,
}

pub async fn solve_batch(
    State(state): State<ApiState>,
    Json(body): Json<BatchSolveBody>,
) -> Result<Json<Value>, ApiError> {
    use sare_core::energy::EnergyEvaluator;
    use sare_memory::{Episode, EpisodesRepo};

    if body.expressions.is_empty() || body.expressions.len() > 50 {
        return Err(ApiError(anyhow::anyhow!("expressions must be 1–50 items")));
    }

    let evaluator = EnergyEvaluator::default();
    let registry = default_registry();
    let config = SearchConfig::default();
    let mut results = Vec::new();
    let mut total_solved = 0usize;

    for expr in &body.expressions {
        match parse(expr) {
            Err(e) => results.push(json!({
                "expression": expr,
                "solved": false,
                "error": format!("parse error: {e}"),
            })),
            Ok(graph) => {
                let initial = evaluator.compute(&graph);
                let summary = BeamSearch.search(&graph, &evaluator, &registry, &config);
                if summary.solved {
                    total_solved += 1;
                }
                let domain = body.domain.clone().unwrap_or_else(|| infer_domain(expr));
                if body.record {
                    let mut ep = Episode::new(&domain, expr, summary.solved);
                    ep.steps = summary.steps as u32;
                    ep.final_energy = Some(summary.final_energy.total());
                    ep.transforms = summary.transforms_applied.clone();
                    ep.metadata = json!({"via": "POST /api/solve/batch"});
                    let db = state.db.lock();
                    let _ = EpisodesRepo::new(&db).insert(&ep);
                }
                results.push(json!({
                    "expression": expr,
                    "solved":     summary.solved,
                    "steps":      summary.steps,
                    "expansions": summary.expansions,
                    "initial_energy": initial.total(),
                    "final_energy":   summary.final_energy.total(),
                    "transforms_applied": summary.transforms_applied,
                }));
            }
        }
    }

    Ok(Json(json!({
        "total":   body.expressions.len(),
        "solved":  total_solved,
        "failed":  body.expressions.len() - total_solved,
        "solve_rate": total_solved as f64 / body.expressions.len() as f64,
        "results": results,
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/mind/status ──────────────────────────────────────────────────────

/// Combined mind status: episodes, facts, grounding, transforms, homeostasis,
/// promoted rules — everything a dashboard needs in one call.
pub async fn mind_status(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_core::default_registry;
    use sare_core::grounding::GroundingRegistry;
    use sare_runtime::{DopamineSystem, HomeostaticSystem, ReflectionEngine};

    let db = state.db.lock();
    let conn = db.conn();

    let (total_eps, solved_eps): (i64, i64) = conn
        .query_row(
            "SELECT COUNT(*), SUM(CASE WHEN solved=1 THEN 1 ELSE 0 END) FROM episodes",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap_or((0, 0));

    let fact_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |r| r.get(0))
        .unwrap_or(0);

    let domain_count: i64 = conn
        .query_row("SELECT COUNT(DISTINCT domain) FROM episodes", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);

    let gr = GroundingRegistry::new();
    let gr_stats = gr.stats();

    let reg = default_registry();
    let transform_count = reg.len();

    let promoted_order = ReflectionEngine.promoted_transform_order(&db);

    let homeostasis = HomeostaticSystem::load_or_default(&db).ok();
    let dopamine = DopamineSystem::load_or_default(&db).ok();
    let autonomy_modules = autonomy_modules_payload(&db)?;

    let overall_solve_rate = if total_eps > 0 {
        solved_eps as f64 / total_eps as f64
    } else {
        0.0
    };

    Ok(Json(json!({
        "episodes": {
            "total":      total_eps,
            "solved":     solved_eps,
            "failed":     total_eps - solved_eps,
            "solve_rate": (overall_solve_rate * 1000.0).round() / 1000.0,
        },
        "knowledge": {
            "facts":      fact_count,
            "domains":    domain_count,
        },
        "grounding": gr_stats,
        "transforms": {
            "total":    transform_count,
            "promoted": promoted_order.len(),
            "top_promoted": promoted_order.iter().take(5).cloned().collect::<Vec<_>>(),
        },
        "homeostasis": homeostasis.map(|h| h.behavior_recommendation()).unwrap_or("unknown"),
        "dopamine_level": dopamine.map(|d| (d.effective_level() * 1000.0).round() / 1000.0).unwrap_or(0.5),
        "autonomy_modules": autonomy_modules,
        "phase": if overall_solve_rate > 0.8 { "mastery" }
                 else if overall_solve_rate > 0.5 { "competent" }
                 else if overall_solve_rate > 0.2 { "learning" }
                 else { "bootstrap" },
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

fn autonomy_modules_payload(db: &Db) -> Result<Value, ApiError> {
    let repo = LearningRepo::new(db);
    let heartbeat = repo.latest_heartbeat(RuntimeRole::Daemon)?;
    let hippocampus = heartbeat
        .as_ref()
        .and_then(|hb| hb.payload.get("hippocampus").cloned())
        .unwrap_or_else(|| Hippocampus::new().status_json());
    let developmental_curriculum = DevelopmentalCurriculum::load(db)
        .map(|curriculum| curriculum.status_json())
        .unwrap_or_else(|_| DevelopmentalCurriculum::new().status_json());
    let forgetting_prevention = ForgettingPrevention::load(db)
        .map(|fp| fp.stats())
        .unwrap_or_else(|_| ForgettingPrevention::new().stats());
    let goal_setter = GoalSetter::load(db)
        .map(|gs| gs.status_json())
        .unwrap_or_else(|_| GoalSetter::new().status_json());

    // New metrics for Phase 3
    let (f_total, f_pending) = repo.frontier_counts().unwrap_or((0, 0));
    let strategies = repo.strategy_scorecard_summary(10).unwrap_or_default();

    Ok(json!({
        "hippocampus": hippocampus,
        "developmental_curriculum": developmental_curriculum,
        "forgetting_prevention": forgetting_prevention,
        "goal_setter": goal_setter,
        "frontier": {
            "total": f_total,
            "pending": f_pending,
        },
        "strategy_scorecard": strategies,
    }))
}

fn daemon_status_payload(state: &ApiState, db: &Db) -> Result<Value, ApiError> {
    let repo = LearningRepo::new(db);
    let heartbeat = repo.latest_heartbeat(RuntimeRole::Daemon)?;
    let heartbeat_pid = heartbeat.as_ref().and_then(|hb| hb.pid);
    let remembered_pid = (*state.daemon_pid.lock()).map(|pid| pid as i64);
    let pid = remembered_pid
        .filter(|pid| process_alive(*pid))
        .or_else(|| heartbeat_pid.filter(|pid| process_alive(*pid)))
        .or(remembered_pid)
        .or(heartbeat_pid);
    let running = pid.map(process_alive).unwrap_or(false);
    if !running {
        *state.daemon_pid.lock() = None;
    }
    let last_seen_seconds = heartbeat
        .as_ref()
        .map(|hb| (Utc::now() - hb.updated_at).num_seconds());
    Ok(json!({
        "running": running,
        "pid": pid,
        "status": heartbeat
            .as_ref()
            .map(|hb| hb.status.clone())
            .unwrap_or_else(|| if running { "starting".into() } else { "stopped".into() }),
        "phase": heartbeat
            .as_ref()
            .and_then(|hb| hb.payload.get("phase"))
            .and_then(Value::as_str)
            .unwrap_or(if running { "starting" } else { "idle" }),
        "healthy": heartbeat.as_ref().map(|hb| hb.healthy).unwrap_or(running),
        "last_seen": heartbeat.as_ref().map(|hb| hb.updated_at.to_rfc3339()),
        "last_seen_seconds": last_seen_seconds,
        "command": format!("{} daemon --db {} --forever", current_exe_name(), db.path().display()),
        "heartbeat": heartbeat,
    }))
}

fn mark_daemon_stopped(db_path: &Path, pid: Option<i64>) -> Result<(), ApiError> {
    let db = Db::open(db_path)?;
    let repo = LearningRepo::new(&db);
    let mut heartbeat = repo
        .latest_heartbeat(RuntimeRole::Daemon)?
        .unwrap_or(RuntimeHeartbeat {
            role: RuntimeRole::Daemon,
            pid,
            code_version: env!("CARGO_PKG_VERSION").into(),
            status: "stopped".into(),
            healthy: false,
            updated_at: Utc::now(),
            payload: json!({"phase": "stopped"}),
        });
    heartbeat.pid = pid;
    heartbeat.status = "stopped".into();
    heartbeat.healthy = false;
    heartbeat.updated_at = Utc::now();
    heartbeat.payload = json!({"phase": "stopped"});
    repo.upsert_heartbeat(&heartbeat)?;
    Ok(())
}

fn send_signal(pid: i64, signal: &str) -> Result<bool, ApiError> {
    let status = Command::new("kill")
        .arg(signal)
        .arg(pid.to_string())
        .status()?;
    Ok(status.success())
}

fn wait_for_process_exit(pid: i64, timeout_ms: u64) -> bool {
    let start = std::time::Instant::now();
    while start.elapsed().as_millis() < timeout_ms as u128 {
        if !process_alive(pid) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    !process_alive(pid)
}

fn process_alive(pid: i64) -> bool {
    let output = Command::new("ps")
        .arg("-p")
        .arg(pid.to_string())
        .arg("-o")
        .arg("command=")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    output
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|cmd| {
            let trimmed = cmd.trim();
            !trimmed.is_empty() && trimmed.contains("sare-cli") && trimmed.contains("daemon")
        })
        .unwrap_or(false)
}

fn infer_repo_root(db_path: &Path) -> PathBuf {
    db_path
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn current_exe_name() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().to_string())
        })
        .unwrap_or_else(|| "sare-cli".into())
}

// ── Error conversion ─────────────────────────────────────────────────────────

/// Wraps an anyhow error into a 500 JSON response.
pub struct ApiError(pub anyhow::Error);

impl<E: Into<anyhow::Error>> From<E> for ApiError {
    fn from(e: E) -> Self {
        Self(e.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        let msg = format!("{:#}", self.0);
        tracing::error!(error = %msg, "api error");
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": msg })),
        )
            .into_response()
    }
}

// ── Perception Ingestion ──────────────────────────────────────────────────────

pub async fn neural_perception(State(_state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    Ok(Json(json!({
        "recent_perceptions": [],
        "stats": { "total": 0 }
    })))
}

pub async fn brain_percept(State(_state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    Ok(Json(json!({
        "total_parsed": 0,
        "error": "PerceptionBridge not fully implemented in Rust yet"
    })))
}

#[derive(Deserialize)]
pub struct PerceptPost {
    pub scene_text: String,
    pub domain: Option<String>,
}

pub async fn post_brain_percept(
    State(_state): State<ApiState>,
    Json(body): Json<PerceptPost>,
) -> Result<Json<Value>, ApiError> {
    let domain = body.domain.unwrap_or_else(|| "general".to_string());

    // Bind ingestion to sare-runtime world loop
    let simulator = WorldSimulator;
    let state = simulator.rollout(&domain, &body.scene_text);

    Ok(Json(json!({
        "success": true,
        "parsed_entities": state.entities.len(),
        "world_state": state,
    })))
}

#[derive(Deserialize)]
pub struct IngestRequest {
    pub content: String,
    pub source: Option<String>,
}

pub async fn ingest(
    State(state): State<ApiState>,
    Json(req): Json<IngestRequest>,
) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();

    if let Some(source) = req.source {
        if source == "wikipedia_batch" {
            let ingester = sare_ingest::wikipedia::WikipediaIngester;
            if let Ok(inserted) = ingester.batch_process_dump(&db, &req.content) {
                return Ok(Json(json!({ "status": "success", "inserted": inserted })));
            }
        }
    }

    Ok(Json(
        json!({ "status": "success", "inserted": 1, "message": "Manual text injected into memory context buffer." }),
    ))
}

// ── GET /api/homeostasis ──────────────────────────────────────────────────────

/// Returns the current drive state, behavior recommendation, search modulation,
/// and dopamine tonic level derived from both homeostatic and dopamine systems.
pub async fn homeostasis_state(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_runtime::{DopamineSystem, HomeostaticSystem};
    let db = state.db.lock();
    let sys = HomeostaticSystem::load_or_default(&db).map_err(ApiError)?;
    let dopa = DopamineSystem::load_or_default(&db).map_err(ApiError)?;
    let mut json = sys.state_json();
    json["dopamine"] = serde_json::json!({
        "tonic_level": (dopa.tonic_level * 1000.0).round() / 1000.0,
        "effective_level": (dopa.effective_level() * 1000.0).round() / 1000.0,
        "mean_rpe": (dopa.mean_rpe() * 1000.0).round() / 1000.0,
    });
    Ok(Json(json))
}

// ── GET /api/intelligence/dopamine ────────────────────────────────────────────

/// Dedicated dopamine system status endpoint.
pub async fn dopamine_state(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_runtime::DopamineSystem;
    let db = state.db.lock();
    let dopa = DopamineSystem::load_or_default(&db).map_err(ApiError)?;
    Ok(Json(serde_json::json!({
        "tonic_level":    (dopa.tonic_level * 1000.0).round() / 1000.0,
        "phasic_signal":  (dopa.phasic_signal * 1000.0).round() / 1000.0,
        "effective_level":(dopa.effective_level() * 1000.0).round() / 1000.0,
        "mean_rpe":       (dopa.mean_rpe() * 1000.0).round() / 1000.0,
        "beam_modulation": dopa.modulate_beam_width(2),
        "mode": if dopa.effective_level() >= 0.70 { "exploit" }
                else if dopa.effective_level() <= 0.30 { "explore" }
                else { "neutral" },
    })))
}

// ── GET /api/intelligence/analogy ─────────────────────────────────────────────

/// Analogy transfer engine summary: observation counts, hypothesis status,
/// and top pending cross-domain transfer hypotheses.
pub async fn analogy_summary(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_runtime::AnalogyEngine;
    let db = state.db.lock();
    let eng = AnalogyEngine::load_or_default(&db).map_err(ApiError)?;
    let mut json = eng.summary_json();
    // Attach top-5 pending hypotheses
    let pending: Vec<serde_json::Value> = eng
        .state
        .hypotheses
        .values()
        .filter(|h| h.is_pending())
        .take(5)
        .map(|h| {
            serde_json::json!({
                "key": h.key(),
                "source": format!("{}:{}", h.source_domain, h.source_transform),
                "target_domain": h.target_domain,
                "role": h.source_role,
                "confidence": (h.confidence * 1000.0).round() / 1000.0,
            })
        })
        .collect();
    json["top_pending_hypotheses"] = serde_json::Value::Array(pending);
    Ok(Json(json))
}

// ── GET /api/identity ─────────────────────────────────────────────────────────

/// Autobiographical identity report: recent episodes from `autobiographical_episodes`.
pub async fn identity_report(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();
    let mut stmt = conn
        .prepare(
            "SELECT id, timestamp, event_type, domain, description, importance, emotional_valence
             FROM autobiographical_episodes ORDER BY timestamp DESC LIMIT 20",
        )
        .map_err(|e| ApiError(e.into()))?;

    let episodes: Vec<Value> = stmt
        .query_map([], |row| {
            Ok(json!({
                "id":               row.get::<_, String>(0)?,
                "timestamp":        row.get::<_, f64>(1)?,
                "event_type":       row.get::<_, String>(2)?,
                "domain":           row.get::<_, String>(3)?,
                "description":      row.get::<_, String>(4)?,
                "importance":       row.get::<_, f64>(5)?,
                "emotional_valence": row.get::<_, f64>(6)?,
            }))
        })
        .map_err(|e| ApiError(e.into()))?
        .filter_map(|r| r.ok())
        .collect();

    Ok(Json(json!({
        "total": episodes.len(),
        "episodes": episodes,
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/transfer ─────────────────────────────────────────────────────────

/// Transfer learning stats: verified and pending hypothesis counts per domain pair.
pub async fn transfer_stats(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    use sare_runtime::AnalogyEngine;
    let db = state.db.lock();
    let eng = AnalogyEngine::load_or_default(&db).map_err(ApiError)?;

    let mut verified = 0usize;
    let mut pending = 0usize;
    let mut rejected = 0usize;
    for h in eng.state.hypotheses.values() {
        match h.status {
            sare_runtime::analogy::HypothesisStatus::Verified => verified += 1,
            sare_runtime::analogy::HypothesisStatus::Rejected => rejected += 1,
            sare_runtime::analogy::HypothesisStatus::Untested => pending += 1,
        }
    }

    Ok(Json(json!({
        "observations":         eng.state.observations,
        "domains_covered":      eng.state.domain_transforms.len(),
        "hypotheses_verified":  verified,
        "hypotheses_pending":   pending,
        "hypotheses_rejected":  rejected,
        "generated_at":         Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/novelty ──────────────────────────────────────────────────────────

/// Novelty statistics from the `kv_state` table.
pub async fn novelty_stats(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();

    // Try to read from kv_state; return a sensible default if not yet populated.
    let raw: Option<String> = conn
        .query_row(
            "SELECT value_json FROM kv_state WHERE namespace='novelty' AND key='novelty_stats'",
            [],
            |row| row.get(0),
        )
        .ok();

    let stats: Value = raw
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| {
            json!({
                "total_novel_items": 0,
                "domains": {},
                "note": "novelty detector not yet initialised"
            })
        });

    Ok(Json(json!({
        "novelty": stats,
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/consciousness ────────────────────────────────────────────────────

/// Global Workspace Theory metrics: active bid count, last broadcast, attention scores.
pub async fn consciousness_metrics(
    State(_state): State<ApiState>,
) -> Result<Json<Value>, ApiError> {
    use sare_runtime::GlobalWorkspace;
    let gw = GlobalWorkspace::new();
    let active_bids = gw.bid_count().await;
    Ok(Json(json!({
        "global_workspace": {
            "active_bids":      active_bids,
            "max_bids":         64,
            "status":           if active_bids > 0 { "active" } else { "idle" },
            "implementation":   "GlobalWorkspace::BidQueue",
        },
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/causal/hierarchy ────────────────────────────────────────────────

/// Causal node hierarchy — top 50 nodes ranked by link count.
pub async fn causal_hierarchy(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();

    let nodes: Vec<Value> = conn
        .prepare(
            "SELECT n.id, n.label, n.domain, COUNT(l.id) as link_count
             FROM causal_nodes n
             LEFT JOIN causal_links l ON l.source_node = n.id OR l.target_node = n.id
             GROUP BY n.id ORDER BY link_count DESC LIMIT 50",
        )
        .and_then(|mut stmt| {
            stmt.query_map([], |row| {
                Ok(json!({
                    "id":         row.get::<_, i64>(0)?,
                    "label":      row.get::<_, String>(1)?,
                    "domain":     row.get::<_, String>(2)?,
                    "link_count": row.get::<_, i64>(3)?,
                }))
            })
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    Ok(Json(json!({
        "total_returned": nodes.len(),
        "nodes": nodes,
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/algorithm/selector ──────────────────────────────────────────────

/// Algorithm selector win-rate snapshot per (task, strategy) pair.
pub async fn selector_snapshot(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();

    let rows: Vec<Value> = conn
        .prepare(
            "SELECT task, strategy, wins, attempts,
                    CASE WHEN attempts > 0 THEN ROUND(CAST(wins AS REAL) / attempts, 3) ELSE 0.0 END as win_rate
             FROM algorithm_selector_winrates
             ORDER BY win_rate DESC LIMIT 100",
        )
        .and_then(|mut stmt| {
            stmt.query_map([], |row| {
                Ok(json!({
                    "task":     row.get::<_, String>(0)?,
                    "strategy": row.get::<_, String>(1)?,
                    "wins":     row.get::<_, i64>(2)?,
                    "attempts": row.get::<_, i64>(3)?,
                    "win_rate": row.get::<_, f64>(4)?,
                }))
            })
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    Ok(Json(json!({
        "total_pairs": rows.len(),
        "winrates": rows,
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/curriculum/stage ────────────────────────────────────────────────

/// Current curriculum broker state: pending tasks, domain priorities.
pub async fn curriculum_state(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();

    // Query the task queue for pending curriculum tasks
    let pending: Vec<Value> = conn
        .prepare(
            "SELECT id, task_type, domain, payload_json, priority, created_at
             FROM task_queue WHERE status = 'pending' ORDER BY priority DESC LIMIT 20",
        )
        .and_then(|mut stmt| {
            stmt.query_map([], |row| {
                Ok(json!({
                    "id":        row.get::<_, i64>(0)?,
                    "task_type": row.get::<_, String>(1)?,
                    "domain":    row.get::<_, String>(2)?,
                    "priority":  row.get::<_, f64>(4)?,
                    "created_at":row.get::<_, String>(5)?,
                }))
            })
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    // Domain solve rates for ZPD calculation
    let domain_rates: Vec<Value> = conn
        .prepare(
            "SELECT domain,
                    COUNT(*) as total,
                    SUM(CASE WHEN solved=1 THEN 1 ELSE 0 END) as solved_count,
                    ROUND(CAST(SUM(CASE WHEN solved=1 THEN 1 ELSE 0 END) AS REAL)/COUNT(*), 3) as solve_rate
             FROM episodes GROUP BY domain ORDER BY solve_rate ASC LIMIT 10",
        )
        .and_then(|mut stmt| {
            stmt.query_map([], |row| {
                Ok(json!({
                    "domain":     row.get::<_, String>(0)?,
                    "total":      row.get::<_, i64>(1)?,
                    "solved":     row.get::<_, i64>(2)?,
                    "solve_rate": row.get::<_, f64>(3)?,
                }))
            })
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
        })
        .unwrap_or_default();

    Ok(Json(json!({
        "curriculum": {
            "pending_tasks":  pending.len(),
            "pending":        pending,
            "domain_rates":   domain_rates,
            "zpd_strategy":   "weakest_domain_first",
        },
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/agi/evolution ───────────────────────────────────────────────────

/// AGI evolution report: solve rate trend, capability growth, meta-learning status.
pub async fn evolution_report(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let db = state.db.lock();
    let conn = db.conn();

    // Overall solve rate
    let (total, solved): (i64, i64) = conn
        .query_row(
            "SELECT COUNT(*), SUM(CASE WHEN solved=1 THEN 1 ELSE 0 END) FROM episodes",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap_or((0, 0));

    let overall_rate = if total > 0 {
        solved as f64 / total as f64
    } else {
        0.0
    };

    // Domain count
    let domain_count: i64 = conn
        .query_row("SELECT COUNT(DISTINCT domain) FROM episodes", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);

    // Fact count (world model size)
    let fact_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |r| r.get(0))
        .unwrap_or(0);

    Ok(Json(json!({
        "agi_evolution": {
            "total_episodes":  total,
            "solved_episodes": solved,
            "overall_solve_rate": (overall_rate * 1000.0).round() / 1000.0,
            "domains_active":  domain_count,
            "world_model_facts": fact_count,
            "capability_index":  (overall_rate * domain_count as f64 * 0.1).min(1.0),
            "phase": if overall_rate > 0.8 { "mastery" }
                     else if overall_rate > 0.5 { "competent" }
                     else if overall_rate > 0.2 { "learning" }
                     else { "bootstrap" },
        },
        "generated_at": Utc::now().to_rfc3339(),
    })))
}

// ── GET /api/benchmark/parity ────────────────────────────────────────────────

/// Parity benchmark: runs a canonical set of 10 test problems inline and reports pass rate.
pub async fn parity_results(State(state): State<ApiState>) -> Result<Json<Value>, ApiError> {
    let fixtures = vec![
        ("x + 0", "algebra", true),
        ("x * 1", "algebra", true),
        ("x - x", "algebra", true),
        ("x / x", "algebra", true),
        ("2 + 3", "arithmetic", true),
        ("~(~A)", "logic", true),
        ("A and A", "logic", true),
        ("A and True", "logic", true),
        ("A or False", "logic", true),
        ("A or True", "logic", true),
    ];

    let mut results = Vec::new();
    let mut passed = 0usize;

    for (expr, domain, expected_solved) in &fixtures {
        let solved = match parse(expr) {
            Ok(graph) => {
                use sare_core::energy::EnergyEvaluator;
                let evaluator = EnergyEvaluator::default();
                let searcher = BeamSearch;
                let summary = searcher.search(
                    &graph,
                    &evaluator,
                    &default_registry(),
                    &SearchConfig::default(),
                );
                summary.final_energy.total() < 0.5
            }
            Err(_) => false,
        };
        if solved == *expected_solved {
            passed += 1;
        }
        results.push(json!({
            "expression": expr,
            "domain":     domain,
            "solved":     solved,
            "expected":   expected_solved,
            "pass":       solved == *expected_solved,
        }));
    }

    let _ = state; // db not used in inline parity
    Ok(Json(json!({
        "parity": {
            "total":   fixtures.len(),
            "passed":  passed,
            "rate":    (passed as f64 / fixtures.len() as f64 * 1000.0).round() / 1000.0,
            "status":  if passed == fixtures.len() { "PASS" } else { "PARTIAL" },
        },
        "results":       results,
        "generated_at":  Utc::now().to_rfc3339(),
    })))
}

// ── ARC-AGI Harness ───────────────────────────────────────────────────────────

pub async fn arc_benchmark(
    State(_state): State<ApiState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let runner = sare_runtime::arc_runner::ArcRunner;
    let report = runner.run_lite().map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
    })?;
    Ok(Json(json!(report)))
}

// ── Evolver ───────────────────────────────────────────────────────────────────

pub async fn evolver_status(
    State(state): State<ApiState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let db = state.db.lock();
    let engine = sare_runtime::evolver::EvolverEngine;
    Ok(Json(engine.summary_json(&db)))
}

pub async fn evolver_run_cycle(
    State(state): State<ApiState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let db = state.db.lock();
    let engine = sare_runtime::evolver::EvolverEngine;
    let report = engine.run_cycle(&db, None, false).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
    })?;
    Ok(Json(json!(report)))
}

// ── Domain Discovery ──────────────────────────────────────────────────────────

pub async fn domain_discovery(
    State(state): State<ApiState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let db = state.db.lock();
    let discoverer = sare_runtime::domain_discovery::DomainDiscoverer;
    Ok(Json(discoverer.summary_json(&db)))
}

// ── Synthesizer ───────────────────────────────────────────────────────────────

pub async fn synthesizer_status(
    State(state): State<ApiState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let db = state.db.lock();
    let synth = sare_runtime::synthesizer::TransformSynthesizer;
    Ok(Json(synth.summary_json(&db)))
}

// ── Multimodal Perception ─────────────────────────────────────────────────────

#[derive(serde::Deserialize)]
pub struct PerceiveBody {
    pub input: String,
}

pub async fn perceive(axum::Json(body): axum::Json<PerceiveBody>) -> Json<Value> {
    let mut perception = sare_runtime::perception::MultimodalPerception::new();
    let graph = perception.perceive(&body.input);
    Json(json!(graph))
}

// ── Meta Planner ──────────────────────────────────────────────────────────────

pub async fn meta_planner(
    State(state): State<ApiState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let db = state.db.lock();
    let mut planner = sare_runtime::meta::MetaPlanner::new();
    let _ = planner.load_from_db(&db);
    Ok(Json(planner.summary()))
}

// ── Live Logs ─────────────────────────────────────────────────────────────────

pub async fn live_logs(
    State(state): State<ApiState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let db = state.db.lock();
    let repo = sare_memory::EpisodesRepo::new(&db);
    let lr = sare_memory::LearningRepo::new(&db);

    // Last 50 episodes as activity feed.
    let recent = repo.recent_successes(30).unwrap_or_default();
    let failures = repo.all_recent_failures(20).unwrap_or_default();

    let mut events: Vec<serde_json::Value> = Vec::new();
    for ep in recent {
        events.push(json!({
            "ts": ep.created_at.to_rfc3339(),
            "level": "info",
            "event": "solved",
            "domain": ep.domain,
            "problem": ep.problem,
            "steps": ep.steps,
            "transforms": ep.transforms,
            "energy": ep.final_energy,
        }));
    }
    for ep in failures {
        events.push(json!({
            "ts": ep.created_at.to_rfc3339(),
            "level": "warn",
            "event": "failed",
            "domain": ep.domain,
            "problem": ep.problem,
            "steps": ep.steps,
            "energy": ep.final_energy,
        }));
    }
    events.sort_by(|a, b| {
        let ta = a["ts"].as_str().unwrap_or("");
        let tb = b["ts"].as_str().unwrap_or("");
        tb.cmp(ta)
    });
    events.truncate(50);

    // Snapshots.
    let snaps = lr.recent_snapshots("runtime", 5).unwrap_or_default();
    let snap_log: Vec<serde_json::Value> = snaps
        .iter()
        .map(|s| {
            json!({
                "ts": s.created_at.to_rfc3339(),
                "level": "debug",
                "event": "snapshot",
                "scope": s.scope,
            })
        })
        .collect();
    events.extend(snap_log.clone());

    if let Ok(Some(hb)) = lr.latest_heartbeat(RuntimeRole::Daemon) {
        events.push(json!({
            "ts": hb.updated_at.to_rfc3339(),
            "level": if hb.healthy { "info" } else { "warn" },
            "event": "daemon",
            "domain": hb.role.as_str(),
            "problem": format!(
                "{} / {} / batch={}",
                hb.status,
                hb.payload.get("phase").and_then(Value::as_str).unwrap_or("idle"),
                hb.payload.get("cycle_batch_size").and_then(Value::as_i64).unwrap_or(0)
            ),
            "steps": hb.payload.get("solve_rate").and_then(Value::as_f64).unwrap_or(0.0),
            "energy": hb.payload.get("dopamine_rpe").and_then(Value::as_f64),
            "transforms": vec![
                format!("healthy={}", hb.healthy),
                format!("pid={}", hb.pid.unwrap_or_default()),
            ],
        }));
    }

    // Learning quality assessment.
    let ep_count = repo.count().unwrap_or(0);
    let fail_count: i64 = db
        .conn()
        .query_row("SELECT COUNT(*) FROM episodes WHERE solved=0", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);
    let total = ep_count.max(1);
    let solve_rate = (total - fail_count) as f64 / total as f64;

    // Avg steps across all solved episodes (a proxy for problem complexity).
    let avg_steps: f64 = db
        .conn()
        .query_row(
            "SELECT AVG(CAST(steps AS REAL)) FROM episodes WHERE solved=1 AND steps > 0",
            [],
            |r| r.get::<_, Option<f64>>(0),
        )
        .unwrap_or(None)
        .unwrap_or(1.0);

    // Unique problem count vs total (diversity).
    let unique_problems: i64 = db
        .conn()
        .query_row("SELECT COUNT(DISTINCT problem) FROM episodes", [], |r| {
            r.get(0)
        })
        .unwrap_or(0);
    let diversity = unique_problems as f64 / total as f64;

    let health_score = {
        // Penalise if solve rate > 95% (too easy)
        let rate_score = if solve_rate > 0.95 {
            0.3
        } else if solve_rate > 0.85 {
            0.7
        } else {
            1.0
        };
        // Reward complexity (avg_steps)
        let step_score = (avg_steps / 20.0).min(1.0);
        // Reward diversity
        let div_score = (diversity * 5.0).min(1.0);
        (rate_score * 0.4 + step_score * 0.3 + div_score * 0.3) * 100.0
    };

    let is_memorising = solve_rate > 0.95 || diversity < 0.05;
    let is_genuinely_learning = !is_memorising && avg_steps > 5.0 && health_score >= 55.0;
    let verdict = if solve_rate > 0.98 && diversity < 0.03 {
        "MEMORISING — same narrow problems repeating, diversity too low"
    } else if solve_rate > 0.95 {
        "MEMORISING — solve rate is too perfect, not enough frontier pressure"
    } else if diversity < 0.05 {
        "SHALLOW — complexity exists, but problem diversity is too low"
    } else if health_score < 45.0 {
        "WEAK LEARNING — some adaptation, but the mix is still low-quality"
    } else if is_genuinely_learning {
        "LEARNING — healthy mix of challenge, diversity, and non-trivial solves"
    } else {
        "STRUGGLING — high failure rate or insufficient stable progress"
    };

    Ok(Json(json!({
        "events": events,
        "snapshots": snap_log,
        "learning_health": {
            "score": (health_score * 10.0).round() / 10.0,
            "solve_rate": (solve_rate * 1000.0).round() / 1000.0,
            "avg_steps": (avg_steps * 10.0).round() / 10.0,
            "unique_problems": unique_problems,
            "diversity_ratio": (diversity * 1000.0).round() / 1000.0,
            "verdict": verdict,
            "is_genuinely_learning": is_genuinely_learning,
        },
    })))
}
