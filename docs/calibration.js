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

function collect(video, landmarker, seconds, onTick) {
  return new Promise((resolve) => {
    const samples = [];
    const started = performance.now();
    let stopped = false;
    const tick = () => {
      if (stopped) return;
      const elapsed = (performance.now() - started) / 1000;
      try {
        const result = landmarker.detectForVideo(video, Math.round(performance.now()));
        const f = features(result.landmarks?.[0]);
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
  for (const phase of phases) {
    say(`${phase.prompt} ${phase.seconds} seconds.`);
    const samples = await collect(video, landmarker, phase.seconds, (progress, remaining) => {
      say(`${phase.prompt} ${Math.ceil(remaining)}s remaining.`);
    });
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
  say("Calibration complete. Your profile is saved on this device.");
  return profile;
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

  // A wider tolerance avoids treating ordinary movement as a definite attention failure.
  const headPart = clamp(1 - headDelta / Math.max(profile.headTolerance * 2.2, 0.25), 0, 1);
  const shoulderPart = clamp(1 - shoulderDelta / Math.max(profile.shoulderTolerance * 2.5, 0.25), 0, 1);
  if (!useTorso) return (0.55 * headPart + 0.20 * shoulderPart) / 0.75;   // same scale, no torso term
  const torsoDelta = Math.abs(f.torso - profile.torsoCenter);
  const torsoPart = clamp(1 - torsoDelta / Math.max(profile.torsoTolerance * 2.5, 0.3), 0, 1);
  return 0.55 * headPart + 0.20 * shoulderPart + 0.25 * torsoPart;
}
