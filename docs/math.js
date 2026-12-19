// Browser port of the pipeline math (mirrors math_core.py and config.py).
export const CFG = { T: [[0.95, 0.05], [0.10, 0.90]], W: [2.0, -4.0], B: -1.0, ABSENT: 0.05, THRESH: 0.5 };

// Block-matching motion in the lower half of the frame (the desk). gray = Uint8 arrays, w x h.
// Returns mean displacement magnitude in pixels at 640 px width.
export function motionEnergy(prev, cur, w, h, scale = 4, bs = 8, r = 4) {
  if (!prev) return 0;
  let sum = 0, n = 0;
  for (let by = Math.floor(h / 2 / bs) * bs; by + bs <= h; by += bs) {
    for (let bx = 0; bx + bs <= w; bx += bs) {
      let best = sad(prev, cur, w, bx, by, bx, by, bs), bdx = 0, bdy = 0;
      const zero = best;
      for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
        const x = bx + dx, y = by + dy;
        if (x < 0 || y < 0 || x + bs > w || y + bs > h) continue;
        const s = sad(prev, cur, w, bx, by, x, y, bs);
        if (s < best - 0.05 * zero) { best = s; bdx = dx; bdy = dy; }
      }
      sum += Math.hypot(bdx, bdy) * scale; n++;
    }
  }
  return n ? sum / n : 0;
}
function sad(a, b, w, bx, by, x, y, bs) {
  let s = 0;
  for (let j = 0; j < bs; j++) for (let i = 0; i < bs; i++)
    s += Math.abs(b[(by + j) * w + bx + i] - a[(y + j) * w + x + i]);
  return s;
}

export function headAngle(nose, ls, rs) {
  const mx = (ls.x + rs.x) / 2, my = (ls.y + rs.y) / 2;
  return Math.atan2(nose.x - mx, my - nose.y);
}

export function emission(f) {
  let z = CFG.W[0] * f[0] + CFG.W[1] * f[1] + CFG.B;
  z = Math.max(-50, Math.min(50, z));
  return Math.max(1e-6, Math.min(1 - 1e-6, 1 / (1 + Math.exp(-z))));
}

export function hmmStep(b, e) {
  const T = CFG.T;
  const p = [b[0] * T[0][0] + b[1] * T[1][0], b[0] * T[0][1] + b[1] * T[1][1]];
  const q = [p[0] * e[0], p[1] * e[1]], s = q[0] + q[1];
  return s > 0 && isFinite(s) ? [q[0] / s, q[1] / s] : [p[0] / (p[0] + p[1]), p[1] / (p[0] + p[1])];
}
