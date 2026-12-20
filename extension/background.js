importScripts("rules.js");

// While a Latent session page is connected, pages matching its block list are replaced by a lock-in screen.
// Matching happens here, on your device. The session page is only told "blocked or not" and which rule.
const ports = new Set();
const BLOCK = chrome.runtime.getURL("blocked.html");
let rules = [];

async function enforce(tab) {
  if (!rules.length || !tab || !tab.url || tab.url.startsWith(BLOCK)) return;
  const rule = rules.find((r) => matchesRule(r, tab.url));
  if (!rule) return;
  const dest = `${BLOCK}?rule=${encodeURIComponent(rule.text)}&u=${encodeURIComponent(tab.url.slice(0, 500))}`;
  try { await chrome.tabs.update(tab.id, { url: dest }); } catch { /* tab closed */ }
}

async function sweep() { for (const t of await chrome.tabs.query({})) await enforce(t); }

async function report() {
  let blocked = false, rule = null;
  try {
    const win = await chrome.windows.getLastFocused({ populate: true });
    const tab = win.focused && win.tabs.find((t) => t.active);
    if (tab && tab.url && tab.url.startsWith(BLOCK)) { blocked = true; rule = new URL(tab.url).searchParams.get("rule"); }
  } catch { /* no focused window */ }
  for (const p of ports) p.postMessage({ blocked, rule });
}

chrome.runtime.onConnect.addListener((p) => {
  if (p.name !== "latent") return;
  ports.add(p);
  p.onMessage.addListener((m) => {
    if (m && Array.isArray(m.rules)) { rules = m.rules.map(parseRule).filter(Boolean); sweep().then(report); }
  });
  p.onDisconnect.addListener(() => { ports.delete(p); if (!ports.size) rules = []; });  // session page closed: stop blocking
  report();
});

chrome.tabs.onUpdated.addListener((id, info, tab) => {
  if (info.url || info.status === "loading") enforce(tab).then(report); else report();
});
chrome.tabs.onActivated.addListener(async ({ tabId }) => { try { await enforce(await chrome.tabs.get(tabId)); } catch {} report(); });
chrome.windows.onFocusChanged.addListener(report);
