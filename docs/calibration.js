// Latent personalized calibration add-on.
// Uses the existing MediaPipe PoseLandmarker instance; no extra model download.
// This estimates visible behavior only. It cannot determine whether someone is thinking or learning.

const STORAGE_KEY = "latent-calibration-v1";
const SAMPLE_MS = 200;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const median = (values) => {
  if (!values.length) return 0;
  const a = [...values].sort((x, y) => x - y);
  const m = Math.floor(a.length / 2);
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
};
const angleDiff = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const circularMedian = (values) => {
  if (!values.length) return 0;
  // Camera head angles normally occupy a small range; unwrap around the first sample.
  const anchor = values[0];
  return median(values.map((v) => anchor + angleDiff(v, anchor)));
};
const mad = (values, center) => median(values.map((v) => Math.abs(v - center)));

function features(lm) {
  if (!lm || lm.length < 13) return null;
  // A desk webcam usually shows only head and shoulders, so the nose and both shoulders are required
  // and the hips are optional. Without the hips, torso lean is simply left out of the score.
  const seen = (i) => lm[i] && (lm[i].visibility ?? 1) >= 0.45;
  if (![0, 11, 12].every(seen)) return null;

  const nose = lm[0], leftShoulder = lm[11], rightShoulder = lm[12];
  const hipsVisible = seen(23) && seen(24);
  const leftHip = hipsVisible ? lm[23] : null, rightHip = hipsVisible ? lm[24] : null;
  const shoulderMid = { x: (leftShoulder.x + rightShoulder.x) / 2, y: (leftShoulder.y + rightShoulder.y) / 2 };
  const hipMid = hipsVisible ? { x: (leftHip.x + rightHip.x) / 2, y: (leftHip.y + rightHip.y) / 2 } : null;

  // Same head-angle convention as Latent's existing math.js helper.
  const head = Math.atan2(nose.x - shoulderMid.x, shoulderMid.y - nose.y);
  const shoulder = Math.atan2(rightShoulder.y - leftShoulder.y, rightShoulder.x - leftShoulder.x);
  const torso = hipMid ? Math.atan2(shoulderMid.x - hipMid.x, hipMid.y - shoulderMid.y) : null;
  return { head, shoulder, torso };
}


// Draw the pose skeleton over the live camera feed during calibration.
function makeOverlay(video) {
  const stage = video.closest(".stage");
  if (!stage) return null;
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  Object.assign(canvas.style, {
    position: "absolute", inset: "0", width: "100%", height: "100%",
    pointerEvents: "none", zIndex: "2", borderRadius: "10px"
  });
  stage.append(canvas);
  const ctx = canvas.getContext("2d");
  return { canvas, ctx, stage };
}

function drawPoseOverlay(video, overlay, landmarks) {
  if (!overlay) return;
  const { canvas, ctx } = overlay;
  const width = video.videoWidth || 640;
  const height = video.videoHeight || 480;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.clearRect(0, 0, width, height);
  if (!landmarks?.length) return;
  const points = landmarks;
  const visible = (i) => points[i] && (points[i].visibility ?? 1) >= 0.35;
  const links = [[0,11],[0,12],[11,12],[11,23],[12,24],[23,24]];
  ctx.lineWidth = Math.max(2, width / 320);
  ctx.strokeStyle = "#36e58c";
  ctx.fillStyle = "#ffffff";
  for (const [a,b] of links) {
    if (!visible(a) || !visible(b)) continue;
    ctx.beginPath();
    ctx.moveTo(points[a].x * width, points[a].y * height);
    ctx.lineTo(points[b].x * width, points[b].y * height);
    ctx.stroke();
  }
  for (const i of [0,11,12,23,24]) {
    if (!visible(i)) continue;
    ctx.beginPath();
    ctx.arc(points[i].x * width, points[i].y * height, Math.max(4,width/100), 0, Math.PI*2);
    ctx.fill();
    ctx.strokeStyle = "#16a765";
    ctx.stroke();
  }
}

function showCalibrationSummary(profile, phaseResults, parent) {
  if (!parent) return;
  parent.querySelector("#calibration-summary")?.remove();
  const panel = document.createElement("section");
  panel.id = "calibration-summary";
  panel.setAttribute("aria-live", "polite");
  Object.assign(panel.style, {
    margin: "1rem 0", padding: "1rem 1.25rem",
    border: "1px solid var(--line, #cdd7df)",
    borderRadius: "10px", background: "var(--surface, #fff)",
    color: "var(--ink, #16202a)"
  });
  const title = document.createElement("h3");
  title.textContent = "Calibration results";
  title.style.margin = "0 0 .5rem";
  const note = document.createElement("p");
  note.textContent = "Your personalized visible-posture baseline is ready. These are measured camera angles, not a focus or attention score.";
  note.style.margin = "0 0 .75rem";
  note.style.color = "var(--muted, #4d6073)";
  const grid = document.createElement("div");
  Object.assign(grid.style, { display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(145px,1fr))", gap: ".75rem" });
  const add = (label, value, detail) => {
    const card = document.createElement("div");
    const strong = document.createElement("strong");
    strong.textContent = value;
    strong.style.display = "block";
    strong.style.fontSize = "1.35rem";
    const small = document.createElement("span");
    small.textContent = label;
    small.style.display = "block";
    const hint = document.createElement("small");
    hint.textContent = detail;
    hint.style.color = "var(--muted, #4d6073)";
    card.append(strong, small, hint);
    grid.append(card);
  };
  const deg = (r) => r == null ? "Not available" : `${(r * 180 / Math.PI).toFixed(1)}°`;
  add("Head baseline", deg(profile.headCenter), `Tolerance ±${(profile.headTolerance * 180 / Math.PI).toFixed(1)}°`);
  add("Shoulder baseline", deg(profile.shoulderCenter), `Tolerance ±${(profile.shoulderTolerance * 180 / Math.PI).toFixed(1)}°`);
  add("Torso baseline", deg(profile.torsoCenter), profile.torsoCenter == null ? "Hips not visible enough" : `Tolerance ±${(profile.torsoTolerance * 180 / Math.PI).toFixed(1)}°`);
  add("Valid pose samples", String(profile.sampleCount), "Across all three phases");
  const phase = document.createElement("p");
  phase.textContent = phaseResults.map((p) => `${p.name}: ${p.sampleCount} samples`).join(" · ");
  phase.style.margin = ".75rem 0 0";
  phase.style.color = "var(--muted, #4d6073)";
  panel.append(title, note, grid, phase);
  parent.insertAdjacentElement("afterend", panel);
}

function collect(video, landmarker, seconds, onTick, overlay) {
  return new Promise((resolve) => {
    const samples = [];
    const started = performance.now();
    let stopped = false;
    const tick = () => {
      if (stopped) return;
      const elapsed = (performance.now() - started) / 1000;
      try {
        const result = landmarker.detectForVideo(video, Math.round(performance.now()));
        const pose = result.landmarks?.[0];
        drawPoseOverlay(video, overlay, pose);
        const f = features(pose);
        if (f) samples.push(f);
      } catch { /* A dropped frame should not end calibration. */ }
      onTick?.(clamp(elapsed / seconds, 0, 1), Math.max(0, seconds - elapsed));
      if (elapsed >= seconds) {
        stopped = true;
        resolve(samples);
      } else {
        setTimeout(tick, SAMPLE_MS);
      }
    };
    tick();
  });
}

function summarize(samples) {
  if (samples.length < 8) return null;
  const heads = samples.map((s) => s.head);
  const shoulders = samples.map((s) => s.shoulder);
  const torsos = samples.map((s) => s.torso).filter((v) => v !== null && Number.isFinite(v));
  const hasTorso = torsos.length >= 8;
  const headCenter = circularMedian(heads);
  const shoulderCenter = circularMedian(shoulders);
  const torsoCenter = hasTorso ? median(torsos) : null;
  return {
    headCenter,
    headTolerance: clamp(3 * mad(heads.map((a) => headCenter + angleDiff(a, headCenter)), headCenter) + 0.12, 0.18, 0.65),
    shoulderCenter,
    shoulderTolerance: clamp(3 * mad(shoulders.map((a) => shoulderCenter + angleDiff(a, shoulderCenter)), shoulderCenter) + 0.10, 0.14, 0.55),
    torsoCenter,
    torsoTolerance: hasTorso ? clamp(3 * mad(torsos, torsoCenter) + 0.12, 0.18, 0.65) : null,
    sampleCount: samples.length
  };
}

export function loadCalibration() {
  try {
    const value = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    return value?.version === 1 ? value : null;
  } catch {
    return null;
  }
}

export function clearCalibration() {
  try { localStorage.removeItem(STORAGE_KEY); } catch { /* Storage may be disabled. */ }
}

// Call after the webcam video is playing and the existing PoseLandmarker is ready.
// The video preview should be visible while this runs.
export async function runCalibration(video, landmarker, statusElement) {
  const say = (message) => { if (statusElement) statusElement.textContent = message; };
  const phases = [
    { name: "Normal study position", seconds: 8, prompt: "Calibration 1/3: Sit naturally and look at your usual study area." },
    { name: "Other study directions", seconds: 8, prompt: "Calibration 2/3: Slowly look between your usual work surfaces, such as your screen and notebook." },
    { name: "Natural movement", seconds: 6, prompt: "Calibration 3/3: Make small, comfortable position adjustments, then return to normal." }
  ];
  const phaseResults = [];
  const overlay = makeOverlay(video);
  try {
  for (const phase of phases) {
    say(`${phase.prompt} ${phase.seconds} seconds.`);
    const samples = await collect(video, landmarker, phase.seconds, (progress, remaining) => {
      say(`${phase.prompt} ${Math.ceil(remaining)}s remaining.`);
    }, overlay);
    const result = summarize(samples);
    if (!result) {
      throw new Error("I couldn't see your face and shoulders clearly enough. Adjust the camera and lighting, then try calibration again.");
    }
    phaseResults.push({ ...phase, ...result });
  }

  const workDirections = phaseResults.slice(0, 2).flatMap((p) => [p.headCenter]);
  const torsoPhases = phaseResults.filter((p) => p.torsoCenter !== null);
  const profile = {
    version: 1,
    createdAt: new Date().toISOString(),
    workDirections,
    headTolerance: Math.max(...phaseResults.slice(0, 2).map((p) => p.headTolerance)),
    shoulderCenter: circularMedian(phaseResults.map((p) => p.shoulderCenter)),
    shoulderTolerance: clamp(median(phaseResults.map((p) => p.shoulderTolerance)) * 1.5, 0.18, 0.7),
    torsoCenter: torsoPhases.length ? median(torsoPhases.map((p) => p.torsoCenter)) : null,
    torsoTolerance: torsoPhases.length ? clamp(median(torsoPhases.map((p) => p.torsoTolerance)) * 1.5, 0.22, 0.8) : null,
    sampleCount: phaseResults.reduce((n, p) => n + p.sampleCount, 0),
    note: "Behavioral baseline only; not a measurement of attention or learning."
  };
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(profile)); }
  catch { say("Calibration completed, but this browser could not save the profile. It will need to be recalibrated next time."); }
  showCalibrationSummary(profile, phaseResults, overlay?.stage || video.closest(".stage"));
  say("Calibration complete. Your profile is saved on this device.");
  return profile;
  } finally {
    overlay?.canvas.remove();
  }
}

// Returns null when landmarks are missing, so callers can mark the sample unknown.
// The score is a heuristic compatibility with the user's calibrated visible behavior.
export function scoreAgainstCalibration(lm, profile) {
  const f = features(lm);
  if (!f || !profile) return null;
  const directions = profile.workDirections?.length ? profile.workDirections : [profile.headCenter];
  const headDelta = Math.min(...directions.map((a) => Math.abs(angleDiff(f.head, a))));
  const shoulderDelta = Math.abs(angleDiff(f.shoulder, profile.shoulderCenter));
  const useTorso = f.torso !== null && profile.torsoCenter !== null && profile.torsoCenter !== undefined;

  // Tolerances compare visible movement with the calibrated baseline; they do not infer attention.
  const headPart = clamp(1 - headDelta / Math.max(profile.headTolerance * 1.35, 0.18), 0, 1);
  const shoulderPart = clamp(1 - shoulderDelta / Math.max(profile.shoulderTolerance * 1.8, 0.20), 0, 1);
  if (!useTorso) return (0.55 * headPart + 0.20 * shoulderPart) / 0.75;   // same scale, no torso term
  const torsoDelta = Math.abs(f.torso - profile.torsoCenter);
  const torsoPart = clamp(1 - torsoDelta / Math.max(profile.torsoTolerance * 1.8, 0.22), 0, 1);
  return 0.55 * headPart + 0.20 * shoulderPart + 0.25 * torsoPart;
}
