// Block-list rules: "reddit.com" blocks a whole site; "youtube.com/shorts" blocks only that part of a site.
function parseRule(line) {
  let s = String(line).trim().toLowerCase().replace(/^[a-z][a-z0-9+.-]*:\/\//, "").replace(/^www\./, "");
  s = s.split(/[?#]/)[0].replace(/\/+$/, "");
  const i = s.indexOf("/");
  const host = (i < 0 ? s : s.slice(0, i)).split(":")[0];
  return host ? { host, path: i < 0 ? "" : s.slice(i), text: s } : null;
}

function matchesRule(rule, url) {
  let u;
  try { u = new URL(url); } catch { return false; }
  if (u.protocol !== "http:" && u.protocol !== "https:") return false;
  const h = u.hostname.toLowerCase().replace(/^www\./, "");
  if (h !== rule.host && !h.endsWith("." + rule.host)) return false;
  if (!rule.path) return true;
  const p = u.pathname.toLowerCase();
  return p === rule.path || p.startsWith(rule.path + "/");   // "/shorts" matches /shorts/abc, not /shortsfoo
}

if (typeof module !== "undefined") module.exports = { parseRule, matchesRule };
