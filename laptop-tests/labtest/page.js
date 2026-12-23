"use strict";
const $ = id => document.getElementById(id);
const token = location.hash.slice(1);
const HEADSET = /head(phone|set)|airpod|buds|ear(phone|bud)|hands-?free|bluetooth/i;
const MAX_S = 28;
let state = null, step = 1;

async function api(path, body, raw) {
  const r = await fetch(path, {
    method: body === undefined ? "GET" : "POST", headers: { "X-Token": token },
    body: body === undefined ? undefined : raw ? body : JSON.stringify(body)
  }).catch(() => { throw new Error("The test program has stopped. Start it again and use the new page."); });
  const d = await r.json();
  if (!r.ok) throw new Error(r.status === 403 ? "This page is out of date. Use the page the program opened last." : d.error);
  return d;
}
function problem(e) { $("problem").hidden = !e; $("problem").textContent = e ? (e.message || e) : ""; }
const guard = f => async (...a) => { problem(); try { await f(...a); } catch (e) { problem(e); } };
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function follow(job, box) {
  box.hidden = false;
  const note = document.createElement("div"), bar = document.createElement("progress");
  box.replaceChildren(note, bar);
  while (job.state === "running") {
    note.textContent = job.note || "Working";
    if (job.fraction == null) bar.removeAttribute("value"); else bar.value = job.fraction;
    await sleep(400);
    job = await api("/api/job?id=" + job.id);
  }
  box.hidden = true;
  if (job.state === "failed") throw new Error(job.error);
  return job.result;
}

async function load() { state = await api("/api/state"); draw(); }

function show(n) {
  step = n;
  for (let i = 1; i <= 5; i++) $("s" + i).hidden = i !== n;
  for (const b of $("nav").children) b.toggleAttribute("aria-current", +b.dataset.step === n);
  if (n === 5) guard(async () => { $("report").textContent = (await api("/api/report")).text; })();
  if (n === 4) guard(drawOutputs)();
  if (n > 1) problem(state && !state.ready ? "Run step 1 first. It downloads what the other steps need." : null);
}

// ------------------------------------------------------------ step 1
const BT = {
  yes: "Good. It can receive from the sensor board.",
  no: "This Bluetooth does not suit the sensor board. A small USB Bluetooth adapter would fix it.",
  blocked: "Could not be checked. Turn Bluetooth on, or allow it for this program, and run the check again.",
  unclear: "Works, but no other Bluetooth device was nearby to prove it. Switch on your earbuds or phone and run the check again."
};
function drawChecks() {
  const c = state.results.checks, rows = [];
  if (c.computer) rows.push(["Processor", c.computer.processor]);
  if (c.bluetooth) rows.push(["Bluetooth", BT[c.bluetooth.verdict]]);
  if (c.speed) for (const [m, label] of [["base.en", "Small reader"], ["small.en", "Better reader"]]) {
    const best = clip => Math.min(...c.speed.filter(r => r.what === m && r.clip === clip).map(r => r.seconds));
    rows.push([label, `${best("short").toFixed(1)} s for a short question, ${best("long").toFixed(1)} s for a long one`]);
  }
  $("checks").replaceChildren(...rows.flatMap(([a, b]) => {
    const t = document.createElement("dt"), d = document.createElement("dd");
    t.textContent = a; d.textContent = b; return [t, d];
  }));
}
$("prepare").onclick = guard(async () => {
  $("prepare").disabled = true;
  try { await follow(await api("/api/prepare", {}), $("prepare-job")); await load(); }
  finally { $("prepare").disabled = false; }
});

// --------------------------------------------------------- recording
let stream = null, ctx = null, tap = null, chunks = null, started = 0, settings = {};
async function openMic(id) {
  if (stream) stream.getTracks().forEach(t => t.stop());
  // Browsers clean up calls by default, and that removes whispers. All of it is off here.
  stream = await navigator.mediaDevices.getUserMedia({ audio: {
    deviceId: id ? { exact: id } : undefined, channelCount: 1,
    echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  settings = stream.getAudioTracks()[0].getSettings();
  if (!ctx) { ctx = new AudioContext(); await ctx.audioWorklet.addModule("/worklet.js"); }
  await ctx.resume();
  if (tap) tap.disconnect();
  tap = new AudioWorkletNode(ctx, "tap", { numberOfOutputs: 0 });
  ctx.createMediaStreamSource(stream).connect(tap);
  tap.port.onmessage = ({ data }) => {
    let e = 0; for (const v of data) e += v * v;
    $("meter").value = Math.max(-80, 10 * Math.log10(e / data.length + 1e-12));
    if (chunks) { chunks.push(data); if ((performance.now() - started) / 1000 > MAX_S && onLimit) onLimit(); }
  };
}
let onLimit = null;
async function pickMic(id) {
  try { await openMic(id); }
  catch (e) { throw new Error(e.name === "NotAllowedError" ? "The browser has no permission to use the microphone. Allow it in the address bar, and in your computer's privacy settings." : "No microphone could be opened: " + e.message); }
  const mics = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
  const now = settings.deviceId;
  $("mic").replaceChildren(...mics.map(m => new Option(m.label || "Microphone", m.deviceId, false, m.deviceId === now)));
  const label = $("mic").selectedOptions[0]?.text || "";
  if (!id && HEADSET.test(label)) {
    const own = mics.find(m => !HEADSET.test(m.label) && !["default", "communications"].includes(m.deviceId));
    if (own) return pickMic(own.deviceId);
  }
  $("mic-hint").textContent = HEADSET.test(label)
    ? "This looks like your earbuds' microphone. It lowers the sound quality. Choose the computer's own microphone if you can."
    : "Good. This is not an earbud microphone.";
  $("allow-mic").hidden = true; $("reader").hidden = false;
}
$("allow-mic").onclick = guard(async () => { await pickMic(); drawReader(); });
$("mic").onchange = guard(async () => { await pickMic($("mic").value); });

function begin() { chunks = []; started = performance.now(); }
function finish() {
  const parts = chunks || []; chunks = null;
  const pcm = new Int16Array(parts.reduce((n, c) => n + c.length, 0));
  let i = 0;
  for (const c of parts) for (const v of c) pcm[i++] = Math.max(-32768, Math.min(32767, Math.round(v * 32768)));
  return pcm;
}

// ------------------------------------------------------------ step 2
const HOW = {
  voiced: "Say this in your normal voice",
  whisper: "Whisper this, with no voice at all",
  silent: "Only move your mouth. Make no sound"
};
let retry = null, busy = false;
const plan = () => ["voiced", "whisper", "silent"].flatMap(s => state.prompts[s].map(p => [s, p]));
const done = ([s, p]) => state.results.takes.some(t => t.style === s && t.prompt === p && !t.problem);
const current = () => retry || plan().find(x => !done(x));
function drawReader() {
  const c = current(), all = plan();
  $("reader").hidden = !stream || !c;
  $("reader-done").hidden = !!c;
  if (c) {
    $("how").textContent = HOW[c[0]];
    $("sentence").textContent = state.prompts.prompts[c[1]].text;
    $("count").textContent = `${all.filter(done).length} of ${all.length} done.`;
  }
  $("again").hidden = !state.results.takes.length;
  drawReads();
}
function drawReads() {
  const last = new Map();
  for (const t of state.results.takes) if (!t.problem) last.set(t.style + t.prompt, t);
  if (!last.size) return $("reads").replaceChildren();
  const table = document.createElement("table");
  table.innerHTML = "<thead><tr><th>How</th><th>What it read</th><th>Words right</th></tr></thead><tbody></tbody>";
  for (const t of [...last.values()].reverse()) {
    const row = table.tBodies[0].insertRow(), r = t.reads && t.reads["small.en/mic"];
    const right = !r ? "" : t.style === "silent" ? (r.ignored ? "nothing, as it should" : "invented words")
      : `${Math.max(0, t.words - r.errors)} of ${t.words}`;
    for (const x of [{ voiced: "Normal", whisper: "Whisper", silent: "Silent" }[t.style], r ? r.text || "(nothing)" : "Reading", right]) row.insertCell().textContent = x;
  }
  $("reads").replaceChildren(table);
}
async function watchReads() {
  while (state.results.takes.some(t => !t.problem && !t.reads)) {
    await sleep(1000);
    state.results = (await api("/api/state")).results;
    drawReads();
  }
}
let watching = false;
const toggleRec = guard(async () => {
  const b = $("rec");
  if (busy) return;
  if (!chunks) {
    onLimit = toggleRec; begin(); b.textContent = "Stop"; b.classList.add("on"); $("take-note").textContent = "Recording";
    return;
  }
  busy = true; b.textContent = "Record"; b.classList.remove("on");
  try {
    const pcm = finish(), [style, prompt] = current();
    const q = new URLSearchParams({ prompt, style, rate: ctx.sampleRate, name: $("mic").selectedOptions[0]?.text || "",
      noise: settings.noiseSuppression, gain: settings.autoGainControl, echo: settings.echoCancellation });
    const take = await api("/api/take?" + q, pcm.buffer, true);
    $("take-note").textContent = take.problem || "Saved.";
    if (!take.problem) retry = null;
    state.results.takes.push(take);
    drawReader();
  } finally { busy = false; }
  if (!watching) { watching = true; watchReads().catch(problem).finally(() => { watching = false; }); }
});
$("rec").onclick = toggleRec;
$("again").onclick = () => {
  const t = state.results.takes.at(-1); retry = [t.style, t.prompt]; $("take-note").textContent = ""; drawReader();
};
document.addEventListener("keydown", e => {
  if (e.code !== "Space" || e.repeat || /INPUT|SELECT|BUTTON/.test(e.target.tagName)) return;
  if (step === 2 && !$("reader").hidden) { e.preventDefault(); toggleRec(); }
});

// ------------------------------------------------------------ hear answers
async function drawOutputs() {
  const keep = $("out").value, { outputs } = await api("/api/outputs");
  $("out").replaceChildren(new Option("The computer's current output", "default"),
    ...outputs.map(o => new Option(o.name + (o.loudspeaker ? " (loudspeaker)" : ""), o.index)));
  if ([...$("out").options].some(o => o.value === keep)) $("out").value = keep;
}
const sound = () => ({ device: $("out").value || "default", volume: $("vol").value, speakers: $("speakers").checked });
$("rescan").onclick = guard(drawOutputs);
$("vol").oninput = () => { $("vol-out").textContent = $("vol").value; };
function pick(box, b) { for (const x of box.querySelectorAll("button")) x.classList.toggle("picked", x === b); }
function drawLines() {
  $("lines").replaceChildren(...state.earbud_lines.map((text, line) => {
    const row = document.createElement("div"), t = document.createElement("span"), play = document.createElement("button"), rate = document.createElement("div");
    row.className = "line"; t.textContent = text; play.textContent = "Play"; rate.className = "rate"; rate.hidden = true;
    play.onclick = guard(async () => {
      play.disabled = true;
      try { await follow(await api("/api/say", { line, ...sound() }), $("ask-job")); rate.hidden = false; }
      finally { play.disabled = false; }
    });
    for (const [r, label] of [["clear", "Clear"], ["hard to follow", "Hard to follow"], ["start cut off", "Start was cut off"]]) {
      const b = document.createElement("button"); b.textContent = label;
      b.onclick = guard(async () => { await api("/api/rate", { what: "line", line, volume: $("vol").value, rating: r }); pick(rate, b); });
      rate.append(b);
    }
    row.append(t, play, rate); return row;
  }));
}
let askIndex = null;
const toggleAsk = guard(async () => {
  const b = $("ask");
  if (busy) return;
  if (!chunks) {
    if (!stream) await pickMic();
    onLimit = toggleAsk; begin(); b.textContent = "Stop and answer"; b.classList.add("on"); $("answer").hidden = true;
    return;
  }
  busy = true; b.disabled = true; b.textContent = "Ask"; b.classList.remove("on");
  try {
    const pcm = finish();
    const job = await api("/api/ask?" + new URLSearchParams({ rate: ctx.sampleRate, ...sound() }), pcm.buffer, true);
    const r = await follow(job, $("ask-job"));
    askIndex = r.index; $("heard").textContent = r.heard || "(nothing)";
    $("said").textContent = (r.error || r.reply || "(nothing)") + (r.wait_s ? ` The wait was ${r.wait_s} s.` : "");
    pick($("ask-rate"), null); $("answer").hidden = false;
  } finally { busy = false; b.disabled = false; }
});
$("ask").onclick = toggleAsk;
for (const b of $("ask-rate").children) b.onclick = guard(async () => { await api("/api/rate", { what: "ask", index: askIndex, rating: b.dataset.r }); pick($("ask-rate"), b); });

// ------------------------------------------------------------ AI score
function drawScores() {
  $("key-state").textContent = state.key && state.cloud_ok ? "Ready." : state.key ? "Key is set. Tick the box to allow sending." : "";
  const names = { "gpt-6.2-sol": "Score gpt-6.2-sol (about 10 cents)", "gpt-6-luna": "Score gpt-6-luna (cheapest)", "gpt-6.3-astra": "Score gpt-6.3-astra (strongest)" };
  $("gpt").replaceChildren(...state.gpt_models.map(m => scoreButton(names[m] || m, m, !(state.key && state.cloud_ok))));
  const have = state.ollama && state.ollama.some(m => m.split(":")[0] === state.local_model.split(":")[0]);
  $("local-state").textContent = !state.ollama ? "Ollama is not running. Install it from ollama.com, open it, then press Look again." : have ? "The local model is ready." : "Ollama is running. The model still has to be downloaded.";
  $("pull").hidden = !state.ollama || have; $("local").hidden = !have;
  const rows = Object.entries(state.results.scores), cell = v => v ? `${v.correct} of ${v.n}` : "-";
  $("scores").hidden = !rows.length;
  $("scores").tBodies[0].replaceChildren(...rows.map(([m, { summary: s }]) => {
    const tr = document.createElement("tr");
    for (const x of [m, cell(s.all_math), cell(s.all_english), cell(s.all), s.all.median_time_s.toFixed(1) + " s"]) tr.insertCell().textContent = x;
    return tr;
  }));
}
function scoreButton(label, model, off) {
  const b = document.createElement("button"); b.textContent = label; b.disabled = off; b.onclick = () => score(model); return b;
}
const score = guard(async model => {
  for (const b of $("s3").querySelectorAll("button")) b.disabled = true;
  try { await follow(await api("/api/score", { model }), $("score-job")); }
  finally { for (const b of $("s3").querySelectorAll("button")) b.disabled = false; await load(); }
});
$("local").onclick = () => score("local");
$("local-look").onclick = guard(load);
$("pull").onclick = guard(async () => { await follow(await api("/api/pull", {}), $("score-job")); await load(); });
const saveKey = guard(async () => { await api("/api/key", { key: $("key").value, allow: $("cloud").checked }); $("key").value = ""; await load(); });
$("save-key").onclick = saveKey;
$("cloud").onchange = saveKey;

// ------------------------------------------------------------ step 5
$("copy").onclick = guard(async () => { await navigator.clipboard.writeText($("report").textContent); $("copied").textContent = "Copied. Paste it into the thread."; });
$("wipe").onclick = guard(async () => { const r = await api("/api/delete-recordings", {}); $("wiped").textContent = `${r.deleted} recordings deleted.`; });

function draw() { drawChecks(); drawReader(); drawScores(); $("folder").textContent = state.folder; $("cloud").checked = state.cloud_ok; if (!$("lines").children.length) drawLines(); }
for (const b of $("nav").children) b.onclick = () => show(+b.dataset.step);
show(1);
guard(async () => {
  await load();
  const running = state.jobs.find(j => j.kind === "prepare");
  if (running) { await follow(running, $("prepare-job")); await load(); }
})();
