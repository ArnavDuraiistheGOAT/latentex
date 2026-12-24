
import { CFG } from "./math.js";

import {
  loadCalibration,
  runCalibration,
  scoreAgainstCalibration
} from "./calibration.js";

// --------------------------------------------------
// CONFIGURATION
// --------------------------------------------------

const TASKS =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.20";

const MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const FACE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const GAZE_KEY = "latent-gaze-calibration-v3";

const HZ = 5; // Lighter main loop; eye direction is refreshed more often than posture.
const LAPSE_EVERY = 3;
const LAPSE_FPS = 12;

const MIN_RUN = 5;
const MAX_CLIP = 30;
const MAX_CLIPS = 8;

const fmt = (t) =>
  `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

// --------------------------------------------------
// DOM ELEMENTS
// --------------------------------------------------

const el = Object.fromEntries(
  [
    "start",
    "stop",
    "status",
    "stage",
    "live",
    "clock",
    "badge",
    "livechart",
    "report",
    "pct",
    "stats",
    "chart",
    "clips",
    "lapse",
    "lapselabel",
    "replay",
    "again",
    "blocklist",
    "exstatus",
    "recalibrate",
    "calibration-help",
    "gaze-calibrate",
    "gaze-calibration-status",
    "tracking-quality"
  ].map((id) => [id, document.getElementById(id)])
);

let landmarker = null;
let faceLandmarker = null;
let sess = null;
let urls = [];
let lapseRun = 0;

// --------------------------------------------------
// BLOCKED WEBSITES
// --------------------------------------------------

try {
  el.blocklist.value =
    localStorage.getItem("latent-blocklist") || "";
} catch {}

const parseList = () =>
  el.blocklist.value
    .split("\n")
    .map((line) => line.trim().toLowerCase())
    .filter(Boolean);

let blocked = parseList();

let ext = {
  connected: false,
  blocked: false,
  rule: null
};

const post = (type, extra = {}) => {
  window.postMessage(
    {
      target: "latent-ext",
      type,
      ...extra
    },
    location.origin
  );
};

function showEx() {
  if (!el.exstatus) return;

  el.exstatus.textContent = ext.connected
    ? "Site tracking connected. Your extension checks blocked pages locally."
    : blocked.length
      ? "Site tracking extension not detected. The block list is currently inactive."
      : "";
}

el.blocklist.addEventListener("input", () => {
  blocked = parseList();

  try {
    localStorage.setItem(
      "latent-blocklist",
      el.blocklist.value
    );
  } catch {}

  showEx();

  if (sess) {
    post("rules", { rules: blocked });
  }
});

window.addEventListener("message", (e) => {
  const m = e.data;

  if (
    e.source !== window ||
    !m ||
    m.source !== "latent-ext"
  ) {
    return;
  }

  if (m.type === "ready") {
    ext.connected = true;
  } else if (m.type === "site") {
    ext.connected = true;
    ext.blocked = Boolean(m.blocked);
    ext.rule = m.rule;
  }

  showEx();
});

post("ping");
setTimeout(() => post("ping"), 700);

// --------------------------------------------------
// HIDDEN MARKOV MODEL
// --------------------------------------------------

// The HMM uses the existing transition probabilities
// from math.js.

const A = CFG.T[0][1];
const B = CFG.T[1][0];

const LAM = 1 - A - B;

const PI = [
  B / (A + B),
  A / (A + B)
];

// raw = probability-like evidence for focused behavior.
//
// 0.5 = neutral evidence.
// CFG.ABSENT = existing negative evidence for a blocked site.

function step(b, raw, dt) {
  // Increase transition responsiveness so sustained direction changes register sooner.
  const l = Math.pow(LAM, dt * 3.0);

  const p0 =
    b[0] * (PI[0] + l * PI[1]) +
    b[1] * (PI[0] - l * PI[0]);

  const p1 =
    b[0] * (PI[1] - l * PI[1]) +
    b[1] * (PI[1] + l * PI[0]);

  const q0 = p0 * Math.pow(raw, dt);
  const q1 = p1 * Math.pow(1 - raw, dt);

  const total = q0 + q1;

  if (!Number.isFinite(total) || total <= 0) {
    return b;
  }

  return [
    q0 / total,
    q1 / total
  ];
}

// --------------------------------------------------
// MEDIAPIPE
// --------------------------------------------------

async function getLandmarker() {
  if (landmarker) return landmarker;

  const {
    PoseLandmarker,
    FilesetResolver
  } = await import(`${TASKS}/+esm`);

  const fileset =
    await FilesetResolver.forVisionTasks(
      `${TASKS}/wasm`
    );

  const make = (delegate) =>
    PoseLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: MODEL,
        delegate
      },
      runningMode: "VIDEO",
      numPoses: 1
    });

  try {
    landmarker = await make("GPU");
  } catch {
    landmarker = await make("CPU");
  }

  return landmarker;
}

async function getFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;
  const { FaceLandmarker, FilesetResolver } = await import(`${TASKS}/+esm`);
  const fileset = await FilesetResolver.forVisionTasks(`${TASKS}/wasm`);
  const make = (delegate) => FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: FACE_MODEL, delegate },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: false
  });
  try { faceLandmarker = await make("GPU"); }
  catch { faceLandmarker = await make("CPU"); }
  return faceLandmarker;
}

function loadGazeCalibration() {
  try {
    const p = JSON.parse(localStorage.getItem(GAZE_KEY) || "null");
    // Old single-screen profiles must be recalibrated for multi-zone study.
    return p?.version === 4 && Array.isArray(p.targets) && p.targets.length >= 2 ? p : null;
  } catch { return null; }
}

function faceFeatures(landmarks) {
  if (!landmarks || landmarks.length < 478) return null;
  const p = (i) => landmarks[i];
  const validPoint = (v) => v && Number.isFinite(v.x) && Number.isFinite(v.y);

  const faceLeft = p(33);
  const faceRight = p(263);
  const nose = p(1);
  if (![faceLeft, faceRight, nose].every(validPoint)) return null;

  // Build a face-relative coordinate frame. This makes eye and head direction
  // less sensitive to camera roll and a tilted head than screen-axis ratios.
  let fx = faceRight.x - faceLeft.x;
  let fy = faceRight.y - faceLeft.y;
  const faceWidth = Math.hypot(fx, fy);
  if (faceWidth < 0.04) return null;
  fx /= faceWidth;
  fy /= faceWidth;
  if (fx < 0) { fx = -fx; fy = -fy; }
  const faceDown = { x: -fy, y: fx };
  const eyeMid = {
    x: (faceLeft.x + faceRight.x) / 2,
    y: (faceLeft.y + faceRight.y) / 2
  };

  const eyes = [
    { iris: p(468), a: p(33), b: p(133), top: p(159), bottom: p(145) },
    { iris: p(473), a: p(362), b: p(263), top: p(386), bottom: p(374) }
  ];
  const ratios = [];

  for (const eye of eyes) {
    if (![eye.iris, eye.a, eye.b, eye.top, eye.bottom].every(validPoint)) return null;

    let ex = eye.b.x - eye.a.x;
    let ey = eye.b.y - eye.a.y;
    let width = Math.hypot(ex, ey);
    if (width < 0.012) return null;
    ex /= width;
    ey /= width;
    if (ex < 0) { ex = -ex; ey = -ey; }
    const down = { x: -ey, y: ex };
    const center = { x: (eye.a.x + eye.b.x) / 2, y: (eye.a.y + eye.b.y) / 2 };
    const irisDelta = { x: eye.iris.x - center.x, y: eye.iris.y - center.y };
    const vertical = {
      x: eye.bottom.x - eye.top.x,
      y: eye.bottom.y - eye.top.y
    };
    const height = Math.abs(vertical.x * down.x + vertical.y * down.y);
    if (height < 0.006 || height / width < 0.055) return null;

    const x = 0.5 + (irisDelta.x * ex + irisDelta.y * ey) / width;
    const y = 0.5 + (irisDelta.x * down.x + irisDelta.y * down.y) / height;

    // Reject likely blink, occlusion, or landmark glitches instead of treating
    // an implausible iris position as a valid gaze observation.
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < -0.15 || x > 1.15 || y < -0.25 || y > 1.25) return null;
    ratios.push({ x, y });
  }

  const headDelta = { x: nose.x - eyeMid.x, y: nose.y - eyeMid.y };
  return {
    eyeX: (ratios[0].x + ratios[1].x) / 2,
    eyeY: (ratios[0].y + ratios[1].y) / 2,
    headX: (headDelta.x * fx + headDelta.y * fy) / faceWidth,
    headY: (headDelta.x * faceDown.x + headDelta.y * faceDown.y) / faceWidth,
    roll: Math.atan2(fy, fx)
  };
}
const angleDelta = (a,b) => Math.atan2(Math.sin(a-b),Math.cos(a-b));
const clamp01 = v => Math.max(0,Math.min(1,v));
function scoreGaze(features, profile) {
  if (!features || !profile?.targets?.length) return null;
  const softMatch = (distance) => 1 / (1 + Math.pow(distance / 1.8, 2));
  let best = null;

  // Compare the live eyes and head against every calibrated study zone.
  for (const target of profile.targets) {
    const headX = Math.abs(features.headX - target.headX) / Math.max(target.headTolX, 0.035);
    const headY = Math.abs(features.headY - target.headY) / Math.max(target.headTolY, 0.04);
    const eyeX = Math.abs(features.eyeX - target.eyeX) / Math.max(target.eyeTolX, 0.055);
    const eyeY = Math.abs(features.eyeY - target.eyeY) / Math.max(target.eyeTolY, 0.065);
    // Roll is deliberately excluded: the face-relative frame already compensates
    // for head tilt, and roll alone does not mean someone looked away.
    const headDistance = Math.sqrt((headX * headX + headY * headY) / 2);
    const eyeDistance = Math.sqrt((eyeX * eyeX + eyeY * eyeY) / 2);
    const headScore = softMatch(headDistance);
    const eyeScore = softMatch(eyeDistance);
    const combined = 0.58 * headScore + 0.42 * eyeScore;
    if (!best || combined > best.combined) {
      best = { target: target.name, headScore, eyeScore, headDistance, eyeDistance, combined };
    }
  }
  return best;
}

// --------------------------------------------------
// IN-APP HEAD AND EYE CALIBRATION
// --------------------------------------------------

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
};

function updateGazeCalibrationStatus(message) {
  if (el["gaze-calibration-status"]) {
    el["gaze-calibration-status"].textContent = message;
  }
}

function refreshGazeCalibrationStatus() {
  const saved = loadGazeCalibration();
  updateGazeCalibrationStatus(
    saved
      ? `3 study zones saved · ${saved.sampleCount || " "} eye samples · ${new Date(saved.createdAt).toLocaleString()}`
      : "No head and eye calibration saved yet. Calibrate here before starting a session."
  );
}

async function calibrateHeadAndEyes() {
  if (sess) {
    updateGazeCalibrationStatus("End the current session before recalibrating.");
    return;
  }

  let stream = null;
  el["gaze-calibrate"].disabled = true;
  el.start.disabled = true;
  el.recalibrate.disabled = true;

  try {
    updateGazeCalibrationStatus("Starting camera and eye tracking…");
    stream = await prepareCamera();
    const faceLm = await getFaceLandmarker();
    const zones = [
      { name: "Laptop / monitor", prompt: "Look naturally at the screen you study on." },
      { name: "Notebook / writing area", prompt: "Look at the notebook or paper where you usually write, using your normal writing position." },
      { name: "Book / reading area", prompt: "Look at a book, worksheet, or other reading material. If it is in the same place as your notebook, keep looking there." }
    ];
    const targets = [];
    const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

    for (let zoneIndex = 0; zoneIndex < zones.length; zoneIndex++) {
      const zone = zones[zoneIndex];
      const samples = [];
      const started = performance.now();
      let lastVideoTime = -1;
      updateGazeCalibrationStatus(`Zone ${zoneIndex + 1}/3 · ${zone.name}: ${zone.prompt} Hold your natural study position.`);

      while (samples.length < 35 && performance.now() - started < 9000) {
        if (el.live.readyState >= 2 && el.live.currentTime !== lastVideoTime) {
          lastVideoTime = el.live.currentTime;
          const result = faceLm.detectForVideo(el.live, Math.round(performance.now()));
          const features = faceFeatures(result.faceLandmarks?.[0]);
          if (features) {
            samples.push(features);
            updateGazeCalibrationStatus(`Calibrating ${zone.name}… ${samples.length}/35 samples. Keep your eyes visible.`);
          }
        }
        await new Promise((resolve) => setTimeout(resolve, 70));
      }

      if (samples.length < 18) {
        throw new Error(`Not enough clear eye samples for ${zone.name}. Improve lighting and make sure your eyes are visible, then try again.`);
      }

      const keys = ["eyeX", "eyeY", "headX", "headY", "roll"];
      const center = {};
      for (const key of keys) {
        center[key] = key === "roll"
          ? Math.atan2(samples.reduce((sum, sample) => sum + Math.sin(sample[key]), 0), samples.reduce((sum, sample) => sum + Math.cos(sample[key]), 0))
          : median(samples.map((sample) => sample[key]));
      }
      const mad = (key) => median(samples.map((sample) =>
        Math.abs(key === "roll" ? angleDelta(sample[key], center[key]) : sample[key] - center[key])
      ));

      targets.push({
        name: zone.name,
        eyeX: center.eyeX, eyeY: center.eyeY,
        headX: center.headX, headY: center.headY, roll: center.roll,
        eyeTolX: clamp(2.5 * mad("eyeX") + 0.035, 0.055, 0.15),
        eyeTolY: clamp(2.5 * mad("eyeY") + 0.045, 0.065, 0.17),
        headTolX: clamp(2.5 * mad("headX") + 0.025, 0.035, 0.12),
        headTolY: clamp(2.5 * mad("headY") + 0.03, 0.04, 0.13),
        sampleCount: samples.length
      });
    }

    const profile = {
      version: 4,
      createdAt: new Date().toISOString(),
      targets,
      sampleCount: targets.reduce((sum, target) => sum + target.sampleCount, 0)
    };
    try { localStorage.setItem(GAZE_KEY, JSON.stringify(profile)); }
    catch { throw new Error("Your browser could not save the calibration. Check that site storage is enabled, then try again."); }

    refreshGazeCalibrationStatus();
    updateGazeCalibrationStatus("All three study zones saved. Latent can recognize your calibrated screen, notebook, and reading directions.");
  } catch (error) {
    console.error("Multi-zone eye calibration failed:", error);
    updateGazeCalibrationStatus(`Calibration failed: ${error.message}`);
  } finally {
    stream?.getTracks().forEach((track) => track.stop());
    if (faceLandmarker) { try { faceLandmarker.close(); } catch {} faceLandmarker = null; }
    el.live.srcObject = null;
    el.stage.hidden = true;
    el["gaze-calibrate"].disabled = false;
    el.start.disabled = false;
    el.recalibrate.disabled = false;
  }
}
// --------------------------------------------------
// CAMERA CALIBRATION
// --------------------------------------------------

async function prepareCamera() {
  const stream =
    await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 960 },
        frameRate: { ideal: 30 }
      },
      audio: false
    });

  el.live.srcObject = stream;
  el.stage.hidden = false;

  await el.live.play();

  return stream;
}

async function calibrate(stream, lm) {
  let profile = await runCalibration(
    el.live,
    lm,
    el.status
  );

  if (!profile) {
    throw new Error(
      "Calibration did not return a valid profile."
    );
  }

  return profile;
}

// --------------------------------------------------
// CHART DRAWING
// --------------------------------------------------

function drawChart(canvas, recs, t0, t1) {
  const ctx = canvas.getContext("2d");

  const w = canvas.width;
  const h = canvas.height;

  const L = 40;
  const P = 12;

  const bh = h - 2 * P - 16;
  const span = Math.max(1, t1 - t0);

  const css =
    getComputedStyle(document.documentElement);

  const muted =
    css.getPropertyValue("--muted").trim();

  const line =
    css.getPropertyValue("--line").trim();

  const X = (t) =>
    L + ((t - t0) / span) * (w - L - P);

  const Y = (p) =>
    P + (1 - p) * bh;

  ctx.clearRect(0, 0, w, h);
  ctx.setLineDash([]);

  ctx.fillStyle = "rgba(192,57,43,.16)";

  // Mark changed-behavior periods only when
  // an actual observation was available.

  let runStart = null;

  for (const r of recs) {
    if (r.t < t0) continue;

    const changed =
      r.known &&
      !r.blocked &&
      (!r.studyZone || r.smooth < CFG.THRESH);

    if (changed && runStart === null) {
      runStart = r.t - r.dt;
    }

    if (!changed && runStart !== null) {
      ctx.fillRect(
        X(runStart),
        P,
        Math.max(1, X(r.t) - X(runStart)),
        bh
      );

      runStart = null;
    }
  }

  if (runStart !== null) {
    ctx.fillRect(
      X(runStart),
      P,
      Math.max(1, X(t1) - X(runStart)),
      bh
    );
  }

  ctx.strokeStyle = line;
  ctx.lineWidth = 1;

  ctx.strokeRect(
    L,
    P,
    w - L - P,
    bh
  );

  ctx.beginPath();
  ctx.moveTo(L, Y(0.5));
  ctx.lineTo(w - P, Y(0.5));
  ctx.stroke();

  // Draw lines with gaps for unknown observations.

  function drawSeries(key, color, dash, width) {
    ctx.beginPath();
    ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;

    let drawing = false;

    for (const r of recs) {
      if (r.t < t0 || !r.known) {
        drawing = false;
        continue;
      }

      const x = X(r.t);
      const y = Y(r[key]);

      if (!drawing) {
        ctx.moveTo(x, y);
        drawing = true;
      } else {
        ctx.lineTo(x, y);
      }
    }

    ctx.stroke();
  }

  drawSeries(
    "raw",
    "#8a96a2",
    [6, 4],
    1.5
  );

  drawSeries(
    "smooth",
    "#2e9e4f",
    [],
    3
  );

  ctx.setLineDash([]);
  ctx.fillStyle = muted;
  ctx.font = "14px system-ui";

  ctx.fillText("100%", 2, P + 10);
  ctx.fillText("0%", 12, P + bh);

  ctx.fillText(fmt(t0), L, h - 2);
  ctx.fillText(fmt(t1), w - 48, h - 2);
}

// --------------------------------------------------
// REPORT CLEANUP
// --------------------------------------------------

function clearReport() {
  lapseRun++;

  urls.forEach(URL.revokeObjectURL);
  urls = [];

  el.report.hidden = true;
  el.clips.replaceChildren();
  el.stats.replaceChildren();

  el.status.textContent = "";
}

// --------------------------------------------------
// START SESSION
// --------------------------------------------------

async function start() {
  if (sess) return;

  el.start.disabled = true;
  el.recalibrate.disabled = true;

  clearReport();

  blocked = parseList();
  showEx();

  let stream = null;

  try {
    if (typeof MediaRecorder === "undefined") {
      throw new Error(
        "This browser does not support MediaRecorder."
      );
    }

    if (!loadGazeCalibration()) {
      el.status.textContent = "Calibrate your head and eyes using the button above before starting your session.";
      el["gaze-calibrate"].scrollIntoView({ behavior: "smooth", block: "center" });
      el.start.disabled = false;
      el.recalibrate.disabled = false;
      return;
    }

    el.status.textContent =
      "Loading computer vision model...";

    const lm = await getLandmarker();

    stream = await prepareCamera();

    // Load the existing personalized profile.

    el.status.textContent =
      "Loading your calibration profile...";

    let calibration = loadCalibration();
    const gazeCalibration = loadGazeCalibration();
    if (!gazeCalibration) {
      throw new Error("Head and eye calibration is missing. Use the in-app calibration button and try again.");
    }
    const faceLm = await getFaceLandmarker();

    // First-time users must calibrate.

    if (!calibration) {
      if (el["calibration-help"]) {
        el["calibration-help"].hidden = false;
      }

      calibration = await calibrate(stream, lm);
    }

    if (!calibration) {
      throw new Error(
        "A valid calibration profile could not be created."
      );
    }

    if (el["calibration-help"]) {
      el["calibration-help"].hidden = true;
    }

    el.status.textContent =
      "Preparing your study session...";

    const vw = el.live.videoWidth;
    const vh = el.live.videoHeight;

    if (!vw || !vh) {
      throw new Error(
        "The camera video is not ready."
      );
    }

    const sc = Object.assign(
      document.createElement("canvas"),
      {
        width: 640,
        height: Math.round(640 * vh / vw)
      }
    ).getContext("2d");

    const mime = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4"
    ].find((m) => MediaRecorder.isTypeSupported(m));

    if (!mime) {
      throw new Error(
        "No supported video recording format was found."
      );
    }

    const chunks = [];

    const rec = new MediaRecorder(stream, {
      mimeType: mime,
      videoBitsPerSecond: 1200000
    });

    rec.ondataavailable = (e) => {
      if (e.data.size) {
        chunks.push(e.data);
      }
    };

    // Worker timer helps sampling continue when
    // ordinary page timers are throttled.

    const workerCode =
      `setInterval(() => postMessage(0), ${1000 / HZ})`;

    const workerUrl = URL.createObjectURL(
      new Blob([workerCode], {
        type: "text/javascript"
      })
    );

    const worker = new Worker(workerUrl);
    URL.revokeObjectURL(workerUrl);

    ext.blocked = false;
    ext.rule = null;

    sess = {
      lm,
      faceLm,
      calibration,
      gazeCalibration,
      stream,
      rec,
      chunks,
      mime,
      sc,
      worker,

      recs: [],
      stills: [],
      by: {},

      belief: [0.5, 0.5],

      busy: false,
      n: 0,
      lastT: 0,
      nextLapse: 0,
      lastFaceAt: 0,
      lastPoseAt: 0,
      cachedGazeScore: null,
      cachedPostureScore: null,

      t0: performance.now(),
      startedAt: Date.now(),

      ic: "ImageCapture" in window
        ? new ImageCapture(
            stream.getVideoTracks()[0]
          )
        : null
    };

    worker.onmessage = async () => {
      const S = sess;

      if (!S || S.busy) return;

      S.busy = true;

      try {
        await sample(
          S,
          (performance.now() - S.t0) / 1000
        );
      } catch (error) {
        console.error("Sampling error:", error);
        el.status.textContent =
          "A camera sampling error occurred.";
      } finally {
        S.busy = false;
      }
    };

    rec.start(2000);

    post("subscribe", {
      rules: blocked
    });

    el.stage.hidden = false;
    el.livechart.hidden = false;
    el.stop.hidden = false;

    el.status.textContent =
      "Session running. Video is processed and recorded locally.";

  } catch (error) {
    console.error(error);

    stream?.getTracks().forEach(
      (track) => track.stop()
    );
    if (faceLandmarker) { try { faceLandmarker.close(); } catch {} faceLandmarker = null; }

    el.live.srcObject = null;
    el.stage.hidden = true;

    if (el["calibration-help"]) {
      el["calibration-help"].hidden = true;
    }

    el.status.textContent =
      error.name === "NotAllowedError"
        ? "Camera access was blocked. Allow camera access and try again."
        : error.name === "NotFoundError"
          ? "No camera was found."
          : `Something went wrong: ${error.message}`;

    el.start.disabled = false;
    el.recalibrate.disabled = false;
  }
}

// --------------------------------------------------
// SAMPLE CAMERA AND CLASSIFY BEHAVIOR
// --------------------------------------------------

async function sample(S, t) {
  const onBlocked = ext.blocked;

  let src = el.live;
  let bmp = null;

  if (S.ic) {
    try {
      bmp = await S.ic.grabFrame();
      src = bmp;
    } catch {
      // Fall back to the live video element.
    }
  }

  // Unknown observations are neutral.
  // They do not automatically mean distraction.

  let raw = 0.5;
  let observationKnown = false;
  let gazeDeviation = null;
  let inStudyZone = false;
  let zoneMatch = 0;
  let matchedZone = "";

  if (onBlocked) {
    raw = CFG.ABSENT;
    observationKnown = true;
  } else {
    const timestamp = Math.round(
      performance.now()
    );

    const now = performance.now();

    // Refresh eye direction more often than posture, while avoiding two
    // expensive model passes on every sample tick.
    if (!S.lastFaceAt || now - S.lastFaceAt >= 180) {
      try {
        const faceResult = S.faceLm.detectForVideo(src, timestamp);
        S.cachedGazeScore = scoreGaze(faceFeatures(faceResult.faceLandmarks?.[0]), S.gazeCalibration);
      } catch (error) {
        console.warn("Face tracking frame unavailable:", error);
        S.cachedGazeScore = null;
      }
      S.lastFaceAt = now;
    }
    if (!S.lastPoseAt || now - S.lastPoseAt >= 360) {
      try {
        const result = S.lm.detectForVideo(src, timestamp);
        const landmarks = result.landmarks?.[0] || null;
        S.cachedPostureScore = scoreAgainstCalibration(landmarks, S.calibration);
      } catch (error) {
        console.warn("Posture tracking frame unavailable:", error);
        S.cachedPostureScore = null;
      }
      S.lastPoseAt = now;
    }
    const postureScore = S.cachedPostureScore;
    const gazeScore = S.cachedGazeScore;

    if (gazeScore !== null && (postureScore === null || Number.isFinite(postureScore))) {
      // A nearest-zone match is not enough: distant directions used to receive
      // a middling score and the HMM could preserve an old "focused" belief.
      // Require both eye and head signals to remain reasonably close to a
      // calibrated zone. Pose is supporting evidence only.
      gazeDeviation = Math.max(gazeScore.headDistance, gazeScore.eyeDistance);
      zoneMatch = gazeScore.combined;
      matchedZone = gazeScore.target || "";
      inStudyZone =
        zoneMatch >= 0.70 &&
        gazeScore.eyeScore >= 0.55 &&
        gazeScore.headScore >= 0.50;

      const combined = postureScore === null
        ? 0.58 * gazeScore.headScore + 0.42 * gazeScore.eyeScore
        : 0.10 * postureScore + 0.52 * gazeScore.headScore + 0.38 * gazeScore.eyeScore;

      raw = inStudyZone
        ? Math.max(0.001, Math.min(0.999, 0.03 + 0.94 * combined))
        : 0.02;
      observationKnown = true;

      // Explicitly leave the focused state when the live direction is outside
      // every calibrated zone. Do not let historical focus smooth over it.
      if (!inStudyZone) {
        S.belief = [0.20, 0.80];
      }
    }
  }

  const dt = Math.max(
    0.001,
    t - S.lastT
  );

  S.lastT = t;

  // Unknown = neutral evidence.
  // The HMM retains its previous belief.

  S.belief = step(
    S.belief,
    raw,
    dt
  );

  // A hidden tab is not automatically unknown: keep classifying every
  // fresh frame the browser provides. If a hidden tab is throttled/suspended,
  // do not apply one fresh frame to the entire unobserved gap.
  const background = document.visibilityState === "hidden" &&
    !onBlocked && (!observationKnown || dt > 0.35);
  if (background) observationKnown = false;

  const r = {
    t,
    dt,
    raw,
    smooth: S.belief[0],
    studyZone: inStudyZone,
    zoneMatch,
    blocked: onBlocked,
    known: observationKnown,
    background
  };

  S.recs.push(r);

  // Only blocked-page rules are stored.

  if (onBlocked) {
    const key = ext.rule || "blocked page";

    S.by[key] =
      (S.by[key] || 0) + dt;
  }

  const ok =
    observationKnown &&
    !onBlocked &&
    inStudyZone &&
    r.smooth >= CFG.THRESH;

  // LIVE STATUS

  if (!observationKnown) {
    el.badge.textContent = "UNKNOWN";
    el.badge.classList.remove("on");
  } else if (onBlocked) {
    el.badge.textContent = "BLOCKED SITE";
    el.badge.classList.remove("on");
  } else if (ok) {
    el.badge.textContent = "BASELINE MATCH";
    el.badge.classList.add("on");
  } else {
    el.badge.textContent = "CHANGED BEHAVIOR";
    el.badge.classList.remove("on");
  }

  if (el["tracking-quality"]) {
    el["tracking-quality"].textContent = !observationKnown
      ? "Tracking unavailable · keep your face and shoulders visible, improve lighting, and check camera placement."
      : onBlocked
        ? "A blocked site is active · this time is counted separately from camera observations."
        : !inStudyZone
          ? `Outside calibrated study zones · best direction match ${(zoneMatch * 100).toFixed(0)}% (heuristic).`
          : `Matching study zone: ${matchedZone || "study area"} · calibrated-direction match ${(zoneMatch * 100).toFixed(0)}% (heuristic).`;
  }

  el.clock.textContent = fmt(t);

  if (++S.n % 5 === 0) {
    drawChart(
      el.livechart,
      S.recs,
      Math.max(0, t - 60),
      Math.max(60, t)
    );
  }

  // TIME LAPSE

  if (t >= S.nextLapse) {
    S.nextLapse += LAPSE_EVERY;

    S.sc.drawImage(
      src,
      0,
      0,
      S.sc.canvas.width,
      S.sc.canvas.height
    );

    S.sc.canvas.toBlob(
      (blob) => {
        if (blob && sess === S) {
          S.stills.push({
            t,
            b: blob
          });
        }
      },
      "image/jpeg",
      0.8
    );
  }

  bmp?.close();
}

// --------------------------------------------------
// END SESSION
// --------------------------------------------------

async function stop() {
  const S = sess;

  if (!S) return;

  sess = null;

  S.worker.terminate();

  post("unsubscribe");

  el.stop.hidden = true;
  el.status.textContent = "Wrapping up...";

  while (S.busy) {
    await new Promise(
      (resolve) => setTimeout(resolve, 20)
    );
  }

  const stopped = new Promise(
    (resolve) => {
      S.rec.onstop = resolve;
    }
  );

  S.rec.stop();

  await stopped;

  S.stream.getTracks().forEach(
    (track) => track.stop()
  );
  try { S.faceLm.close(); } catch {}
  faceLandmarker = null;

  el.live.srcObject = null;

  el.stage.hidden = true;
  el.livechart.hidden = true;

  el.start.disabled = false;
  el.recalibrate.disabled = false;

  if (S.recs.length < 30) {
    el.status.textContent =
      "That session was too short to analyze. Try at least ten seconds.";

    return;
  }

  const url = URL.createObjectURL(
    new Blob(S.chunks, {
      type: S.mime.split(";")[0]
    })
  );

  urls.push(url);

  el.status.textContent = "";

  report(S, url);
}

// --------------------------------------------------
// FIND CHANGED-BEHAVIOR EPISODES
// --------------------------------------------------

function episodes(recs, total) {
  const runs = [];

  let start = null;

  for (const r of recs) {
    const changed =
      r.known &&
      !r.blocked &&
      (!r.studyZone || r.smooth < CFG.THRESH);

    if (changed && start === null) {
      start = r.t - r.dt;
    }

    if (!changed && start !== null) {
      runs.push([
        start,
        r.t - r.dt
      ]);

      start = null;
    }
  }

  if (start !== null) {
    runs.push([
      start,
      total
    ]);
  }

  // Merge short gaps between observed episodes.

  const merged = [];

  for (const run of runs) {
    const previous =
      merged[merged.length - 1];

    if (
      previous &&
      run[0] - previous[1] < 3
    ) {
      previous[1] = run[1];
    } else {
      merged.push([...run]);
    }
  }

  return merged.filter(
    ([a, b]) => b - a >= MIN_RUN
  );
}

// --------------------------------------------------
// VIDEO CLIPS
// --------------------------------------------------

function addClip(url, a, b) {
  const fig = document.createElement("figure");
  const video = document.createElement("video");

  // Present each drift-off moment like the looping homepage timelapse:
  // autoplay, muted, inline, and without a visible player or progress bar.
  video.autoplay = true;
  video.muted = true;
  video.controls = false;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;

  video.addEventListener(
    "loadedmetadata",
    () => {
      video.currentTime = a;
      video.play().catch(() => {});
    },
    { once: true }
  );

  // Loop only the detected moment, not the entire session recording.
  video.addEventListener("timeupdate", () => {
    if (video.currentTime >= b) {
      video.currentTime = a;
      video.play().catch(() => {});
    }
  });

  const caption = document.createElement("figcaption");
  caption.textContent =
    `${fmt(a)} to ${fmt(b)} (${Math.round(b - a)} s)`;

  fig.append(video, caption);
  el.clips.append(fig);
}

// --------------------------------------------------
// SESSION REPORT
// --------------------------------------------------

function report(S, url) {
  const recs = S.recs;

  const sum = (predicate) =>
    recs.reduce(
      (total, r) =>
        total + (predicate(r) ? r.dt : 0),
      0
    );

  const total =
    sum(() => true);

  const knownTime =
    sum((r) => r.known && !r.blocked);

  const blockedTime =
    sum((r) => r.blocked);

  const backgroundTime =
    sum((r) => r.background);

  const unknownTime =
    Math.max(0, total - knownTime - blockedTime - backgroundTime);

  const focused =
    sum(
      (r) =>
        r.known &&
        !r.blocked &&
        r.studyZone &&
        r.smooth >= CFG.THRESH
    );

  const changedTime =
    sum(
      (r) =>
        r.known &&
        !r.blocked &&
        (!r.studyZone || r.smooth < CFG.THRESH)
    );

  // Focus percentage uses classifiable time only.

  const percentage =
    knownTime > 0
      ? Math.round(100 * focused / knownTime)
      : 0;

  // Store short, aggregate timeline buckets only. Background-tab intervals
  // are separate from unknown tracking time; no camera frames are persisted.
  const timeline = [];
  for (let start = 0; start < total; start += 30) {
    const end = Math.min(total, start + 30);
    const bucket = { start, end, focused: 0, changed: 0, blocked: 0, background: 0, unknown: 0 };
    for (const r of recs) {
      const overlap = Math.max(0, Math.min(end, r.t) - Math.max(start, r.t - r.dt));
      if (!overlap) continue;
      if (r.blocked) bucket.blocked += overlap;
      else if (r.background) bucket.background += overlap;
      else if (!r.known) bucket.unknown += overlap;
      else if (r.studyZone && r.smooth >= CFG.THRESH) bucket.focused += overlap;
      else bucket.changed += overlap;
    }
    timeline.push(Object.fromEntries(Object.entries(bucket).map(([key, value]) =>
      [key, typeof value === "number" ? Math.round(value * 10) / 10 : value]
    )));
  }

  // Save aggregate metrics only; never persist webcam frames, recordings, or time-lapse images.
  try {
    const key = "latent-session-history-v1";
    const history = JSON.parse(localStorage.getItem(key) || "[]");
    history.push({
      id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()),
      metricVersion: 2,
      name: "Study session",
      date: new Date(S.startedAt || Date.now()).toISOString(),
      durationSeconds: Math.round(total),
      knownSeconds: Math.round(knownTime),
      unknownSeconds: Math.round(unknownTime),
      backgroundSeconds: Math.round(backgroundTime),
      estimatedBehaviorSeconds: Math.round(focused),
      changedBehaviorSeconds: Math.round(changedTime),
      blockedSeconds: Math.round(blockedTime),
      estimatePercent: knownTime > 0 ? Math.round(100 * focused / knownTime) : null,
      trackingCoveragePercent: total > blockedTime ? Math.round(100 * knownTime / (total - blockedTime)) : 0,
      blockedSites: Object.entries(S.by || {}).map(([site, seconds]) => ({ site, seconds: Math.round(seconds) })),
      timeline
    });
    localStorage.setItem(key, JSON.stringify(history.slice(-120)));
  } catch (error) { console.warn("Could not save Latent analytics:", error); }

  el.pct.textContent =
    knownTime > 0
      ? `${percentage}%`
      : "N/A";

  // Safely construct report statistics.

  el.stats.replaceChildren();

  function addStat(value, label) {
    const div = document.createElement("div");

    const strong = document.createElement("strong");
    strong.textContent = value;

    const br = document.createElement("br");

    const span = document.createElement("span");
    span.className = "muted";
    span.textContent = label;

    div.append(strong, br, span);

    el.stats.append(div);
  }

  addStat(fmt(total), "total session");

  addStat(fmt(focused), "baseline-matching behavior estimate");

  addStat(fmt(changedTime), "changed visible behavior");

  addStat(fmt(unknownTime), "tracking unavailable");
  if (backgroundTime > 0) {
    addStat(fmt(backgroundTime), "background tab · vision unavailable");
  }

  if (blockedTime > 0) {
    addStat(fmt(blockedTime), "blocked websites");
  }

  // Blocked site breakdown.

  const sites = Object.entries(S.by)
    .sort((a, b) => b[1] - a[1]);

  if (sites.length) {
    const siteContainer =
      document.createElement("div");

    const heading =
      document.createElement("strong");

    heading.textContent =
      "Blocked-site breakdown";

    siteContainer.append(heading);

    const list =
      document.createElement("ul");

    for (const [name, seconds] of sites) {
      const item =
        document.createElement("li");

      item.textContent =
        `${name}: ${fmt(seconds)}`;

      list.append(item);
    }

    siteContainer.append(list);
    el.stats.append(siteContainer);
  }

  el.report.hidden = false;

  drawChart(
    el.chart,
    recs,
    0,
    total
  );

  // Find longer changed-behavior episodes.

  const all = episodes(
    recs,
    total
  ).map(([start, end]) => [
    Math.max(0, start - 2),
    Math.min(
      total,
      end + 2,
      start + MAX_CLIP
    )
  ]);

  const top = all
    .sort(
      (a, b) =>
        (b[1] - b[0]) -
        (a[1] - a[0])
    )
    .slice(0, MAX_CLIPS)
    .sort((a, b) => a[0] - b[0]);

  if (!top.length) {
    el.clips.textContent =
      "No continuous period of changed behavior lasting at least five seconds was detected.";
  } else {
    if (all.length > top.length) {
      const note =
        document.createElement("p");

      note.className = "muted";

      note.textContent =
        `Showing the ${top.length} longest of ${all.length} moments.`;

      el.clips.append(note);
    }

    top.forEach(
      ([a, b]) => addClip(url, a, b)
    );
  }

  // TIME LAPSE

  const stills =
    S.stills.sort(
      (a, b) => a.t - b.t
    );

  if (stills.length) {
    playLapse(stills, recs, total);
  } else {
    el.lapselabel.textContent =
      "Session too short for a time lapse.";
  }

  el.replay.onclick = () =>
    playLapse(stills, recs, total);

  el.report.scrollIntoView({
    behavior: "smooth"
  });
}

// --------------------------------------------------
// TIME LAPSE PLAYER
// --------------------------------------------------

async function playLapse(stills, recs, total) {
  const run = ++lapseRun;

  const ctx =
    el.lapse.getContext("2d");

  let k = 0;

  for (const { t, b } of stills) {
    if (run !== lapseRun) return;

    const bmp = await createImageBitmap(b);

    if (run !== lapseRun) {
      bmp.close();
      return;
    }

    if (el.lapse.width !== bmp.width) {
      el.lapse.width = bmp.width;
      el.lapse.height = bmp.height;
    }

    ctx.drawImage(bmp, 0, 0);

    bmp.close();

    while (
      k < recs.length - 1 &&
      recs[k].t < t
    ) {
      k++;
    }

    const record = recs[k];

    ctx.fillStyle =
      !record?.known
        ? "#8a96a2"
        : record.blocked
          ? "#c0392b"
          : record.studyZone && record.smooth >= CFG.THRESH
            ? "#2e9e4f"
            : "#d97706";

    ctx.fillRect(
      0,
      0,
      el.lapse.width,
      8
    );

    el.lapselabel.textContent =
      `${fmt(t)} of ${fmt(total)}`;

    await new Promise(
      (resolve) =>
        setTimeout(
          resolve,
          1000 / LAPSE_FPS
        )
    );
  }
}

// --------------------------------------------------
// RECALIBRATION
// --------------------------------------------------

el.recalibrate.addEventListener(
  "click",
  async () => {
    if (sess) {
      el.status.textContent =
        "End your current session before recalibrating.";

      return;
    }

    let stream = null;

    el.start.disabled = true;
    el.recalibrate.disabled = true;

    try {
      el.status.textContent =
        "Preparing camera for calibration...";

      const lm = await getLandmarker();

      stream = await prepareCamera();

      if (el["calibration-help"]) {
        el["calibration-help"].hidden = false;
      }

      await calibrate(stream, lm);

      el.status.textContent =
        "Your new calibration profile has been saved.";

    } catch (error) {
      console.error(error);

      el.status.textContent =
        `Calibration failed: ${error.message}`;

    } finally {
      stream?.getTracks().forEach(
        (track) => track.stop()
      );
      if (faceLandmarker) { try { faceLandmarker.close(); } catch {} faceLandmarker = null; }

      el.live.srcObject = null;
      el.stage.hidden = true;

      if (el["calibration-help"]) {
        el["calibration-help"].hidden = true;
      }

      el.start.disabled = false;
      el.recalibrate.disabled = false;
    }
  }
);

// --------------------------------------------------
// EVENT LISTENERS
// --------------------------------------------------

el["gaze-calibrate"].addEventListener("click", calibrateHeadAndEyes);

el.start.addEventListener(
  "click",
  start
);

el.stop.addEventListener(
  "click",
  stop
);

el.again.addEventListener(
  "click",
  () => {
    clearReport();

    window.scrollTo({
      top: 0,
      behavior: "smooth"
    });
  }
);

// Quick-add blocked websites.

document
  .querySelectorAll("[data-add]")
  .forEach((button) => {
    button.addEventListener("click", () => {
      const have = new Set(parseList());

      button.dataset.add
        .split("|")
        .forEach((site) => {
          if (!have.has(site)) {
            el.blocklist.value = (
              el.blocklist.value.trim() +
              "\n" +
              site
            ).trim();
          }
        });

      el.blocklist.dispatchEvent(
        new Event("input")
      );
    });
  });

// --------------------------------------------------
// INITIALIZATION
// --------------------------------------------------

refreshGazeCalibrationStatus();
showEx();

el.stop.hidden = true;
el.stage.hidden = true;
el.livechart.hidden = true;
el.report.hidden = true;
