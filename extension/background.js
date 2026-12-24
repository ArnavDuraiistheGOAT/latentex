importScripts("rules.js");

// Block-list enforcement stays local. A blocked URL is replaced by the exercise
// challenge hosted beside the active Latent session page.
const ports = new Set();
const BLOCK = chrome.runtime.getURL("blocked.html");
let rules = [];
let exerciseBase = null;
let paused = false;
let blockedCount = 0;

function isExercisePage(url) {
  return !!exerciseBase && typeof url === "string" && url.startsWith(exerciseBase);
}

async function enforce(tab) {
  if (paused || !rules.length || !tab || !tab.url || tab.url.startsWith(BLOCK) || isExercisePage(tab.url)) return;
  const rule = rules.find((r) => matchesRule(r, tab.url));
  if (!rule) return;
  const target = exerciseBase || BLOCK;
  const dest = `${target}?rule=${encodeURIComponent(rule.text)}&u=${encodeURIComponent(tab.url.slice(0, 500))}`;
  try { blockedCount++; await chrome.tabs.update(tab.id, { url: dest }); } catch { /* tab closed */ }
}

async function sweep() { for (const t of await chrome.tabs.query({})) await enforce(t); }

async function report() {
  let blocked = false, rule = null;
  try {
    const win = await chrome.windows.getLastFocused({ populate: true });
    const tab = win.focused && win.tabs.find((t) => t.active);
    if (tab && (tab.url?.startsWith(BLOCK) || isExercisePage(tab.url))) {
      blocked = true;
      try { rule = new URL(tab.url).searchParams.get("rule"); } catch {}
    }
  } catch { /* no focused window */ }
  for (const p of ports) p.postMessage({ blocked, rule });
}

chrome.runtime.onConnect.addListener((p) => {
  if (p.name !== "latent") return;
  ports.add(p);
  // Derive the GitHub Pages project path from the actual session page URL.
  // This supports both root domains and /repository/ deployments.
  try {
    const sessionUrl = new URL(p.sender.url);
    exerciseBase = new URL("exercise.html", sessionUrl).href.split("?")[0];
  } catch { exerciseBase = null; }
  p.onMessage.addListener((m) => {
    if (m && Array.isArray(m.rules)) { rules = m.rules.map(parseRule).filter(Boolean); sweep().then(report); }
  });
  p.onDisconnect.addListener(() => {
    ports.delete(p);
    if (!ports.size) { rules = []; exerciseBase = null; paused = false; }
  });
  report();
});

chrome.tabs.onUpdated.addListener((id, info, tab) => {
  if (info.url || info.status === "loading") enforce(tab).then(report); else report();
});
chrome.tabs.onActivated.addListener(async ({ tabId }) => { try { await enforce(await chrome.tabs.get(tabId)); } catch {} report(); });
chrome.windows.onFocusChanged.addListener(report);

chrome.runtime.onMessage.addListener((m,s,reply)=>{
 if(m?.type==="latent:getStatus"){reply({connected:ports.size>0,active:ports.size>0&&rules.length>0,paused,ruleCount:rules.length,blockedCount});return true}
 if(m?.type==="latent:setPaused"){paused=!!m.paused;if(!paused)sweep().then(report);report();reply({ok:true,paused});return true}
});
