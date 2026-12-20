import { CFG } from "./math.js";

import {
  loadCalibration,
  runCalibration,
  scoreAgainstCalibration
} from "./calibration.js";
const TASKS = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.20";
const MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const HZ = 10, DT = 1 / HZ, LAPSE_EVERY = 3, LAPSE_FPS = 12, MIN_RUN = 5, MAX_CLIP = 30, MAX_CLIPS = 8;
// Focused by default. Beyond ANGLE_LIMIT radians (about 29 degrees) off vertical, the head counts as turned away.
const ANGLE_LIMIT = 0.5, STEEP = 8;
const el = Object.fromEntries([
  "start", "stop", "status", "stage", "live",
  "clock", "badge", "livechart", "report",
  "pct", "stats", "chart", "clips", "lapse",
  "lapselabel", "replay", "again",
  "blocklist", "exstatus", "recalibrate"
].map((i) => [i, document.getElementById(i)]));const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
let landmarker, sess = null, urls = [], lapseRun = 0;

// ---- Block list + extension link -------------------------------------------------------
try { el.blocklist.value = localStorage.getItem("latent-blocklist") || ""; } catch {}
const parseList = () => el.blocklist.value.split("\n").map((l) => l.trim().toLowerCase()).filter(Boolean);
let blocked = parseList(), ext = { connected: false, blocked: false, rule: null };
const post = (type, extra = {}) => window.postMessage({ target: "latent-ext", type, ...extra }, location.origin);
function showEx() {
  el.exstatus.textContent = ext.connected
    ? "Site tracking: connected. The extension checks pages against your list on your device and only tells this page whether you're on a blocked one."
    : blocked.length ? "Site tracking: extension not detected, so the block list is ignored. See extension/README.md to install it." : "";
}
el.blocklist.addEventListener("input", () => {
  blocked = parseList(); try { localStorage.setItem("latent-blocklist", el.blocklist.value); } catch {} showEx();
  if (sess) post("rules", { rules: blocked });
});
window.addEventListener("message", (e) => {
  const m = e.data; if (e.source !== window || !m || m.source !== "latent-ext") return;
  if (m.type === "ready") ext.connected = true;
  else if (m.type === "site") { ext.connected = true; ext.blocked = m.blocked; ext.rule = m.rule; }
  showEx();
});
post("ping"); setTimeout(() => post("ping"), 700);

// ---- Smoothing: the per-second HMM matrix rescaled to any step length dt ------------------
const A = CFG.T[0][1], B = CFG.T[1][0], LAM = 1 - A - B, PI = [B / (A + B), A / (A + B)];
function step(b, raw, dt) {
  const l = Math.pow(LAM, dt);
  const p0 = b[0] * (PI[0] + l * PI[1]) + b[1] * (PI[0] - l * PI[0]);
  const p1 = b[0] * (PI[1] - l * PI[1]) + b[1] * (PI[1] + l * PI[0]);
  const q0 = p0 * Math.pow(raw, dt), q1 = p1 * Math.pow(1 - raw, dt), s = q0 + q1;
  return [q0 / s, q1 / s];
}

async function getLandmarker() {
  if (landmarker) return landmarker;
  const { PoseLandmarker, FilesetResolver } = await import(`${TASKS}/+esm`);
  const fileset = await FilesetResolver.forVisionTasks(`${TASKS}/wasm`);
  const make = (delegate) => PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: "VIDEO", numPoses: 1 });
  try { landmarker = await make("GPU"); } catch { landmarker = await make("CPU"); }
  return landmarker;
}

function drawChart(c, recs, t0, t1) {
  const x = c.getContext("2d"), w = c.width, h = c.height, L = 40, P = 12, bh = h - 2 * P - 16, span = Math.max(1, t1 - t0);
  const css = getComputedStyle(document.documentElement), muted = css.getPropertyValue("--muted").trim(), line = css.getPropertyValue("--line").trim();
  const X = (t) => L + ((t - t0) / span) * (w - L - P), Y = (p) => P + (1 - p) * bh;
  const vis = recs.filter((r) => r.t >= t0), k = Math.max(1, Math.floor(vis.length / w));
  x.clearRect(0, 0, w, h); x.setLineDash([]);
  x.fillStyle = "rgba(192,57,43,.16)";
  let s = null;
  vis.forEach((r, i) => {
    const bad = r.smooth < CFG.THRESH;
    if (bad && s === null) s = r.t;
    if ((!bad || i === vis.length - 1) && s !== null) { x.fillRect(X(s), P, Math.max(1, X(r.t) - X(s)), bh); s = null; }
  });
  x.strokeStyle = line; x.lineWidth = 1; x.strokeRect(L, P, w - L - P, bh);
  x.beginPath(); x.moveTo(L, Y(.5)); x.lineTo(w - P, Y(.5)); x.stroke();
  const poly = (key, color, dash, lw) => {
    x.beginPath(); x.setLineDash(dash); x.strokeStyle = color; x.lineWidth = lw;
    vis.forEach((r, i) => { if (i % k === 0) (i ? x.lineTo : x.moveTo).call(x, X(r.t), Y(r[key])); }); x.stroke();
  };
  poly("raw", "#8a96a2", [6, 4], 1.5); poly("smooth", "#2e9e4f", [], 3);
  x.setLineDash([]); x.fillStyle = muted; x.font = "14px system-ui";
  x.fillText("100%", 2, P + 10); x.fillText("0%", 12, P + bh); x.fillText(fmt(t0), L, h - 2); x.fillText(fmt(t1), w - 48, h - 2);
}

function clearReport() {
  lapseRun++; urls.forEach(URL.revokeObjectURL); urls = [];
  el.report.hidden = true; el.clips.replaceChildren(); el.status.textContent = "";
}

async function start() {
  if (sess) return;
  el.start.disabled = true; clearReport(); blocked = parseList(); showEx();
  let stream;
  try {
    if (typeof MediaRecorder === "undefined") throw Object.assign(new Error("This browser can't record video."), { name: "Unsupported" });
    el.status.textContent = "Loading pose model (first run downloads about 6 MB)...";
    const lm = await getLandmarker();
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, frameRate: { ideal: 30 } }, audio: false });
    el.live.srcObject = stream;
await el.live.play();

// Display camera during calibration
el.stage.hidden = false;

el.status.textContent = "Loading your calibration profile...";

let calibration = loadCalibration();

if (!calibration) {
  calibration = await runCalibration(
    el.live,
    lm,
    el.status
  );
}

el.status.textContent = "Calibration complete. Starting session...";

const vw = el.live.videoWidth;
const vh = el.live.videoHeight;
    const sc = Object.assign(document.createElement("canvas"), { width: 640, height: Math.round(640 * vh / vw) }).getContext("2d");
    const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"].find((m) => MediaRecorder.isTypeSupported(m));
    const chunks = [], rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 1_200_000 });
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    // A worker timer keeps ticking when this tab is in the background (page timers get throttled).
    const worker = new Worker(URL.createObjectURL(new Blob([`setInterval(() => postMessage(0), ${1000 / HZ})`], { type: "text/javascript" })));
    ext.blocked = false; ext.rule = null;
    sess = {
  lm,
  calibration,
  stream,
  rec,
  chunks,
  mime,
  sc,
  worker,
  recs: [],
  stills: [],
  by: {},
  belief: [.5, .5],
  busy: false,
  n: 0,
  lastT: 0,
  nextLapse: 0,
  t0: performance.now(),
  ic: "ImageCapture" in window
    ? new ImageCapture(stream.getVideoTracks()[0])
    : null
};
    worker.onmessage = async () => {
      const S = sess; if (!S || S.busy) return;
      S.busy = true;
      try { await sample(S, (performance.now() - S.t0) / 1000); } finally { S.busy = false; }
    };
    rec.start(2000); post("subscribe", { rules: blocked });
    el.stage.hidden = false; el.livechart.hidden = false; el.stop.hidden = false; el.status.textContent = "Session running. Nothing is uploaded.";
  } catch (e) {
    stream?.getTracks().forEach((t) => t.stop());
    el.status.textContent = e.name === "NotAllowedError" ? "Camera access was blocked. Allow it in your browser's address bar and try again."
      : e.name === "NotFoundError" ? "No camera found." : `Something went wrong: ${e.message}`;
    el.start.disabled = false;
  }
}

async function sample(S, t) {
  const onBlocked = ext.blocked;
  let src = el.live, bmp = null;
  if (S.ic) { try { bmp = await S.ic.grabFrame(); src = bmp; } catch {} }   // works even if the tab is in the background
  let raw = CFG.ABSENT;

if (!onBlocked) {
  // Use a monotonic timestamp shared with calibration.
  const result = S.lm.detectForVideo(
    src,
    Math.round(performance.now())
  );

  const lms = result.landmarks?.[0] || null;

  if (lms) {
    const score = scoreAgainstCalibration(
      lms,
      S.calibration
    );

    if (score !== null) {
      // Neutral-to-positive behavioral evidence.
      raw = 0.08 + 0.84 * score;
    }
  }
}
  const dt = Math.max(0.001, t - S.lastT); S.lastT = t;
  S.belief = step(S.belief, raw, dt);
  const r = { t, dt, raw, smooth: S.belief[0], blocked: onBlocked }; S.recs.push(r);
  if (onBlocked) { const key = ext.rule || "blocked page"; S.by[key] = (S.by[key] || 0) + dt; }   // only blocked rules are ever kept
  const ok = r.smooth >= CFG.THRESH;
  el.badge.textContent = ok ? "FOCUS" : onBlocked ? "BLOCKED SITE" : "IDLE"; el.badge.classList.toggle("on", ok); el.clock.textContent = fmt(t);
  if (++S.n % 5 === 0) drawChart(el.livechart, S.recs, Math.max(0, t - 60), Math.max(60, t));
  if (t >= S.nextLapse) {
    S.nextLapse += LAPSE_EVERY; S.sc.drawImage(src, 0, 0, S.sc.canvas.width, S.sc.canvas.height);
    S.sc.canvas.toBlob((b) => b && S.stills.push({ t, b }), "image/jpeg", 0.8);
  }
  bmp?.close();
}

async function stop() {
  const S = sess; if (!S) return;
  sess = null; S.worker.terminate(); post("unsubscribe");
  el.stop.hidden = true; el.status.textContent = "Wrapping up...";
  while (S.busy) await new Promise((r) => setTimeout(r, 20));
  const stopped = new Promise((res) => (S.rec.onstop = res)); S.rec.stop(); await stopped;
  S.stream.getTracks().forEach((t) => t.stop()); el.live.srcObject = null;
  el.stage.hidden = true; el.livechart.hidden = true; el.start.disabled = false;
  if (S.recs.length < 30) { el.status.textContent = "That session was too short to analyze. Try at least ten seconds."; return; }
  const url = URL.createObjectURL(new Blob(S.chunks, { type: S.mime.split(";")[0] })); urls.push(url);
  el.status.textContent = ""; report(S, url);
}

function episodes(recs, total) {
  const runs = []; let s = null;
  for (const r of recs) {
    const bad = r.smooth < CFG.THRESH;
    if (bad && s === null) s = r.t - r.dt;
    if (!bad && s !== null) { runs.push([s, r.t - r.dt]); s = null; }
  }
  if (s !== null) runs.push([s, total]);
  const merged = [];
  for (const r of runs) { const l = merged[merged.length - 1]; if (l && r[0] - l[1] < 3) l[1] = r[1]; else merged.push([...r]); }
  return merged.filter((r) => r[1] - r[0] >= MIN_RUN);
}

function addClip(url, a, b) {
  const fig = document.createElement("figure"), v = document.createElement("video");
  v.controls = true; v.playsInline = true; v.preload = "metadata"; v.src = url;
  v.addEventListener("loadedmetadata", () => {     // MediaRecorder files often report an infinite duration until forced to seek
    if (v.duration === Infinity) { v.currentTime = 1e101; v.addEventListener("timeupdate", () => (v.currentTime = a), { once: true }); }
    else v.currentTime = a;
  }, { once: true });
  v.addEventListener("timeupdate", () => { if (v.currentTime >= b) { v.pause(); v.currentTime = a; } });
  const cap = document.createElement("figcaption"); cap.textContent = `${fmt(a)} to ${fmt(b)} (${Math.round(b - a)} s)`;
  fig.append(v, cap); el.clips.append(fig);
}

function report(S, url) {
  const recs = S.recs, sum = (f) => recs.reduce((a, r) => a + (f(r) ? r.dt : 0), 0);
  const total = sum(() => true), focused = sum((r) => r.smooth >= CFG.THRESH), onBlocked = sum((r) => r.blocked);
  el.pct.textContent = `${Math.round(100 * focused / total)}%`;
  const sites = Object.entries(S.by).sort((p, q) => q[1] - p[1]).map(([h, s]) => `${h} ${fmt(s)}`).join(", ");
  el.stats.innerHTML = `<div><strong>${fmt(total)}</strong><br><span class="muted">session length</span></div>` +
    `<div><strong>${fmt(focused)}</strong><br><span class="muted">focused</span></div>` +
    (onBlocked ? `<div><strong>${fmt(onBlocked)}</strong><br><span class="muted">on blocked sites (${sites})</span></div>` : "");
  el.report.hidden = false; drawChart(el.chart, recs, 0, total);

  const all = episodes(recs, total).map(([s, e]) => [Math.max(0, s - 2), Math.min(total, e + 2, s + MAX_CLIP)]);
  const top = all.map((c) => c).sort((p, q) => (q[1] - q[0]) - (p[1] - p[0])).slice(0, MAX_CLIPS).sort((p, q) => p[0] - q[0]);
  if (!top.length) el.clips.textContent = "No stretch of 5 seconds or more was classified as unfocused.";
  else {
    if (all.length > top.length) el.clips.insertAdjacentHTML("beforebegin", `<p class="muted">Showing the ${top.length} longest of ${all.length} moments.</p>`);
    top.forEach(([a, b]) => addClip(url, a, b));
  }
  const stills = S.stills.sort((p, q) => p.t - q.t);
  if (stills.length) playLapse(stills, recs, total); else el.lapselabel.textContent = "Session too short for a time lapse.";
  el.replay.onclick = () => playLapse(stills, recs, total);
  el.report.scrollIntoView({ behavior: "smooth" });
}

async function playLapse(stills, recs, total) {
  const run = ++lapseRun, c = el.lapse.getContext("2d"); let k = 0;
  for (const { t, b } of stills) {
    if (run !== lapseRun) return;
    const bmp = await createImageBitmap(b);
    if (el.lapse.width !== bmp.width) { el.lapse.width = bmp.width; el.lapse.height = bmp.height; }
    c.drawImage(bmp, 0, 0); bmp.close();
    while (k < recs.length - 1 && recs[k].t < t) k++;
    c.fillStyle = recs[k].smooth >= CFG.THRESH ? "#2e9e4f" : "#c0392b"; c.fillRect(0, 0, el.lapse.width, 8);
    el.lapselabel.textContent = `${fmt(t)} of ${fmt(total)}`;
    await new Promise((r) => setTimeout(r, 1000 / LAPSE_FPS));
  }
}

el.start.addEventListener("click", start);
el.stop.addEventListener("click", stop);
el.again.addEventListener("click", () => { clearReport(); window.scrollTo({ top: 0, behavior: "smooth" }); });
document.querySelectorAll("[data-add]").forEach((b) => b.addEventListener("click", () => {
  const have = new Set(parseList());
  b.dataset.add.split("|").forEach((l) => { if (!have.has(l)) el.blocklist.value = (el.blocklist.value.trim() + "\n" + l).trim(); });
  el.blocklist.dispatchEvent(new Event("input"));
}));
showEx();
// Recalibrate personal study behavior
el.recalibrate.addEventListener("click", async () => {
  if (sess) {
    el.status.textContent =
      "End your current session before recalibrating.";
    return;
  }

  let stream;

  try {
    el.recalibrate.disabled = true;
    el.start.disabled = true;

    el.status.textContent =
      "Preparing camera for calibration...";

    const lm = await getLandmarker();

    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 960 },
        frameRate: { ideal: 30 }
      },
      audio: false
    });

    el.live.srcObject = stream;
    el.stage.hidden = false;

    await el.live.play();

    await runCalibration(
      el.live,
      lm,
      el.status
    );

    el.status.textContent =
      "Your new calibration profile has been saved.";

  } catch (error) {
    el.status.textContent =
      "Calibration failed: " + error.message;

  } finally {
    stream?.getTracks().forEach(track => track.stop());

    el.live.srcObject = null;
    el.stage.hidden = true;

    el.recalibrate.disabled = false;
    el.start.disabled = false;
  }
});
