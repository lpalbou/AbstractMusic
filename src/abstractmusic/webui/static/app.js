// The page: list the models, render the selected model's form from its capability record,
// run a job (download/load or generate) and poll it. Plain fetch, no framework.
"use strict";

const $ = (sel) => document.querySelector(sel);
const api = async (path, body) => {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
};
const gb = (v) => (v == null ? "" : `${Number(v).toFixed(v < 10 ? 1 : 0)} GB`);
const shortId = (id) => id.split("/").pop();

let models = [];
let selected = null;
let fields = [];
let snapshot = { loaded: null, running: null, clips: [] };

// ------------------------------------------------------------------ models

function badge(text, cls = "") { return `<span class="badge ${cls}">${text}</span>`; }

function stateLine(m) {
  const s = m.state;
  if (s.remote) {
    if (s.api_key_set === false) return { text: `API key missing (${s.api_key_env.join(", ")})`, cls: "warn", action: null };
    return { text: "remote API, key set", cls: "ok", action: null };
  }
  if (s.installed === false) return { text: `install abstractmusic[${s.extra}]`, cls: "warn", action: null };
  if (s.weights_present === false) return { text: `weights not downloaded (${gb(m.download_gb)})`, cls: "warn", action: "download" };
  if (snapshot.loaded && snapshot.loaded.model_id === m.id) return { text: "loaded", cls: "ok", action: "unload" };
  return { text: "weights on disk", cls: "ok", action: "load" };
}

function renderModels() {
  const list = $("#model-list");
  list.innerHTML = "";
  for (const m of models) {
    const node = $("#model-card").content.firstElementChild.cloneNode(true);
    node.dataset.id = m.id;
    node.classList.toggle("selected", selected && selected.id === m.id);
    node.querySelector(".name").textContent = shortId(m.id);
    node.querySelector(".provider").textContent = m.provider;
    const commercial = m.licence.commercial_use;
    node.querySelector(".badges").innerHTML = [
      badge(m.backend, "info"),
      badge(m.state.remote ? "remote" : "local"),
      badge(m.sings ? "sings lyrics" : "instrumental only"),
      m.max_duration_s ? badge(`up to ${m.max_duration_s} s`) : "",
      badge(`${m.licence.name}${commercial === "allowed" ? ", commercial OK" : commercial === "conditional" ? ", conditions" : commercial === "not_allowed" ? ", non-commercial" : ""}`,
        commercial === "allowed" ? "ok" : commercial ? "warn" : ""),
      m.memory_gb ? badge(`~${Math.max(...Object.values(m.memory_gb)).toFixed(0)} GB memory`) : "",
    ].join("");
    const st = stateLine(m);
    const el = node.querySelector(".state");
    el.innerHTML = `<span class="${st.cls}">${st.text}</span>` + (st.action ? `<button data-action="${st.action}">${st.action}</button>` : "");
    node.addEventListener("click", (ev) => {
      if (ev.target.dataset.action) { ev.stopPropagation(); return runAction(m, ev.target.dataset.action); }
      select(m);
    });
    list.appendChild(node);
  }
}

async function loadModels() {
  models = (await api("/api/models")).models;
  snapshot = await api("/api/state");
  renderModels();
  renderResident();
  renderClips();
  const wanted = decodeURIComponent((location.hash.match(/^#model=(.+)$/) || [])[1] || "");
  const linked = !selected && models.find((m) => m.id === wanted);
  if (linked) await select(linked);
}

// ------------------------------------------------------------------ form

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");

function fieldHtml(f) {
  const range = f.kind === "number" && (f.min != null || f.max != null) ? ` <span class="range">${f.min ?? ""}–${f.max ?? ""}</span>` : "";
  const note = f.note ? ` <span class="note" title="${esc(f.note)}">ⓘ</span>` : "";
  const support = f.support ? `<span class="support">${f.support}</span>` : "";
  const help = f.help ? `<div class="help">${esc(f.help)}</div>` : "";
  const attrs = ["min", "max", "step"].filter((k) => f[k] != null).map((k) => `${k}="${f[k]}"`).join(" ");
  const value = f.default != null ? f.default : "";
  let input;
  if (f.kind === "textarea") input = `<textarea id="f-${f.name}" ${f.required ? "required" : ""}>${esc(value)}</textarea>`;
  else if (f.kind === "select") input = `<select id="f-${f.name}">${(f.default == null ? '<option value=""></option>' : "") + f.options.map((o) => `<option ${String(o) === String(value) ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>`;
  else if (f.kind === "checkbox") return `<div class="field check"><label><input type="checkbox" id="f-${f.name}"><span>${f.label}${note}</span>${support}</label>${help}</div>`;
  else input = `<input type="${f.kind === "number" ? "number" : "text"}" id="f-${f.name}" value="${esc(value)}" ${attrs}>`;
  const wide = f.kind === "textarea" ? "wide" : "";
  return `<div class="field ${wide}"><label for="f-${f.name}"><span>${f.label}${range}${note}</span>${support}</label>${input}${help}</div>`;
}

function connectionHtml(m) {
  if (!m.state.remote) return "";
  const key = m.state.api_key_set ? "" : `<div class="field"><label>API key</label><input type="password" id="c-api_key" placeholder="${m.state.api_key_env.join(" or ")}"></div>`;
  const url = m.backend === "acemusic" ? `<div class="field"><label>Server URL</label><input type="text" id="c-base_url" placeholder="http://localhost:8001"></div>` : "";
  return key || url ? `<div class="fields" style="margin-bottom:14px">${key}${url}</div>` : "";
}

async function select(m) {
  selected = m;
  history.replaceState(null, "", `#model=${encodeURIComponent(m.id)}`);  // a link to this model
  renderModels();
  const form = await api(`/api/models/${encodeURIComponent(m.id)}/form`);
  fields = form.fields;
  const main = fields.filter((f) => !f.advanced);
  const advanced = fields.filter((f) => f.advanced);
  $("#form-card").innerHTML = `
    <div class="card-head">
      <div><div class="id">${m.id}</div>
        <div class="sub">${m.provider} · ${m.backend} · ${m.licence.name}${m.source_url ? ` · <a href="${m.source_url}" target="_blank" rel="noopener">source</a>` : ""}</div></div>
      <div class="badges">${m.tasks.map((t) => badge(t.replace(/_/g, " "))).join("")}</div>
    </div>
    ${connectionHtml(m)}
    <div class="fields">${main.map(fieldHtml).join("")}</div>
    ${advanced.length ? `<details class="advanced"><summary>Advanced</summary><div class="fields">${advanced.map(fieldHtml).join("")}</div></details>` : ""}
    <div class="actions">
      <button class="primary" id="generate">Generate</button>
      <span class="status" id="status"></span>
    </div>
    <div class="progress hidden" id="progress"><div></div></div>`;
  $("#generate").addEventListener("click", generate);
}

function values() {
  const out = {};
  for (const f of fields) {
    const el = document.getElementById(`f-${f.name}`);
    if (!el) continue;
    out[f.name] = f.kind === "checkbox" ? el.checked : el.value;
  }
  return out;
}

function connection() {
  const key = document.getElementById("c-api_key");
  const url = document.getElementById("c-base_url");
  return { api_key: key ? key.value : undefined, base_url: url ? url.value : undefined };
}

// ------------------------------------------------------------------ jobs

function setStatus(text, cls = "") {
  const el = $("#status");
  if (el) { el.textContent = text; el.className = `status ${cls}`; }
}

function showProgress(job) {
  const bar = $("#progress");
  if (!bar) return;
  if (!job || job.state !== "running") { bar.classList.add("hidden"); return; }
  bar.classList.remove("hidden");
  const p = job.progress || {};
  const fraction = p.total ? p.done / p.total : 0;
  bar.classList.toggle("indeterminate", !p.total);
  bar.firstElementChild.style.width = p.total ? `${Math.round(fraction * 100)}%` : "";
  setStatus(`${job.kind === "load" ? "loading" : "generating"}… ${p.stage || ""}${p.total ? ` ${p.done}/${p.total}` : ""} (${job.elapsed_s}s)`);
}

async function waitFor(job) {
  while (job.state === "running") {
    showProgress(job);
    await new Promise((r) => setTimeout(r, 800));
    job = await api(`/api/jobs/${job.id}`);
  }
  showProgress(null);
  return job;
}

async function runAction(m, action) {
  try {
    if (action === "unload") { await api("/api/unload", {}); return loadModels(); }
    if (selected?.id !== m.id) await select(m);
    const busy = $("#generate"); if (busy) busy.disabled = true;
    setStatus(action === "download" ? `downloading ${gb(m.download_gb)} and loading…` : "loading…");
    let job = await api("/api/load", { model_id: m.id, download: action === "download", ...connection() });
    job = await waitFor(job);
    setStatus(job.error ? job.error : `loaded in ${job.elapsed_s}s`, job.error ? "error" : "ok");
  } catch (e) { setStatus(e.message, "error"); }
  finally { const b = $("#generate"); if (b) b.disabled = false; await loadModels(); }
}

async function generate() {
  if (!selected) return;
  const button = $("#generate");
  button.disabled = true;
  setStatus("starting…");
  try {
    let job = await api("/api/generate", { model_id: selected.id, values: values(), ...connection() });
    job = await waitFor(job);
    if (job.error) {
      setStatus(job.error, "error");
      if (job.needs_download) setStatus(`${job.error} Use the model's download button.`, "error");
    } else {
      setStatus(`done in ${job.elapsed_s}s`, "ok");
      showResult(job);
    }
  } catch (e) { setStatus(e.message, "error"); }
  finally { button.disabled = false; await loadModels(); }
}

// ------------------------------------------------------------------ results

const FACTS = [["seed", "seed"], ["duration_s", "length (s)"], ["device", "device"], ["dtype", "precision"], ["format", "format"],
  ["sampling_rate", "rate (Hz)"], ["sample_rate", "rate (Hz)"], ["compute_s", "compute (s)"], ["duration_source", "length from"], ["capability_check", "checked against"]];

function showResult(job) {
  const meta = job.metadata || {};
  const facts = FACTS.filter(([k]) => meta[k] != null).map(([k, label]) => `<div class="fact"><div class="k">${label}</div><div class="v">${meta[k]}</div></div>`).join("");
  const notes = [...(meta.notes || []), ...(meta.warnings || [])].map((n) => `<li>${typeof n === "string" ? n : JSON.stringify(n)}</li>`).join("");
  $("#result").classList.remove("hidden");
  $("#result").innerHTML = `
    <div class="card-head"><div><div class="id">${shortId(job.model_id)}</div><div class="sub">${job.metadata.caption || job.metadata.prompt || ""}</div></div>
      <a href="/api/clips/${job.clip_id}" download="abstractmusic-${job.clip_id}.${(meta.format || "wav")}">download</a></div>
    <audio controls autoplay src="/api/clips/${job.clip_id}"></audio>
    <div class="facts">${facts}</div>
    ${notes ? `<p class="muted" style="margin-top:12px">Notes</p><ul class="muted" style="margin:4px 0 0 18px;font-size:13px">${notes}</ul>` : ""}
    <details style="margin-top:14px"><summary class="muted">Everything the backend reported</summary><pre class="json">${JSON.stringify(meta, null, 2)}</pre></details>`;
}

function renderClips() {
  const card = $("#clips");
  card.classList.toggle("hidden", snapshot.clips.length === 0);
  $("#clip-list").innerHTML = snapshot.clips.map((c) => `
    <li><div><div class="prompt">${c.prompt}</div><div class="meta">${shortId(c.model_id)} · seed ${c.metadata.seed ?? "?"} · ${c.metadata.duration_s ?? ""} s</div></div>
      <audio controls preload="none" src="/api/clips/${c.id}" style="width:260px;margin:0"></audio></li>`).join("");
}

function renderResident() {
  const el = $("#resident");
  if (snapshot.loaded) { el.textContent = `loaded: ${shortId(snapshot.loaded.model_id)}`; el.className = "pill live"; }
  else { el.textContent = "no model loaded"; el.className = "pill muted"; }
}

$("#refresh").addEventListener("click", loadModels);
loadModels().catch((e) => { $("#model-list").innerHTML = `<p class="status error">${e.message}</p>`; });
