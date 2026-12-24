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
 if(m?.type==="latent:checkUpdate"){checkForUpdate(true).then(reply);return true}
 if(m?.type==="latent:getUpdate"){chrome.storage.local.get("latentUpdateInfo").then((v)=>reply(v.latentUpdateInfo||{installedVersion:chrome.runtime.getManifest().version,latestVersion:chrome.runtime.getManifest().version,available:false,checkedAt:null}));return true}
 if(m?.type==="latent:setPaused"){paused=!!m.paused;if(!paused)sweep().then(report);report();reply({ok:true,paused});return true}
});


// --------------------------------------------------
// GITHUB UPDATE CHECKER
// --------------------------------------------------
const UPDATE_MANIFEST = "https://raw.githubusercontent.com/ArnavDuraiistheGOAT/latentex/main/extension/manifest.json";
const UPDATE_PAGE = "https://github.com/ArnavDuraiistheGOAT/latentex/archive/refs/heads/main.zip";
const UPDATE_ALARM = "latent-update-check";
const installedVersion = chrome.runtime.getManifest().version;

function compareVersions(a, b) {
  const aa = String(a).split(".").map(Number);
  const bb = String(b).split(".").map(Number);
  for (let i = 0; i < Math.max(aa.length, bb.length); i++) {
    const x = aa[i] || 0, y = bb[i] || 0;
    if (x !== y) return x > y ? 1 : -1;
  }
  return 0;
}

async function checkForUpdate(notify = true) {
  try {
    const response = await fetch(UPDATE_MANIFEST, { cache: "no-store" });
    if (!response.ok) throw new Error("GitHub returned " + response.status);
    const latest = await response.json();
    const available = typeof latest.version === "string" &&
      compareVersions(latest.version, installedVersion) > 0;
    await chrome.storage.local.set({
      latentUpdateInfo: {
        installedVersion,
        latestVersion: latest.version || installedVersion,
        available,
        checkedAt: Date.now()
      }
    });

    if (available && notify) {
      const saved = await chrome.storage.local.get("latentLastNotifiedVersion");
      if (saved.latentLastNotifiedVersion !== latest.version) {
        chrome.notifications.create("latent-update", {
          type: "basic",
          iconUrl: "icon128.png",
          title: "Latent Focus update available",
          message: "Version " + latest.version + " is ready. Open the extension to update.",
          priority: 1
        });
        await chrome.storage.local.set({ latentLastNotifiedVersion: latest.version });
      }
    }
    return { ok: true, installedVersion, latestVersion: latest.version, available };
  } catch (error) {
    const saved = await chrome.storage.local.get("latentUpdateInfo");
    return { ok: false, installedVersion, latestVersion: saved.latentUpdateInfo?.latestVersion || installedVersion,
      available: !!saved.latentUpdateInfo?.available, error: error.message };
  }
}

chrome.alarms.create(UPDATE_ALARM, { periodInMinutes: 360 });
chrome.runtime.onInstalled.addListener(() => { checkForUpdate(true); });
chrome.runtime.onStartup.addListener(() => { checkForUpdate(true); });
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === UPDATE_ALARM) checkForUpdate(true);
});
chrome.notifications.onClicked.addListener((id) => {
  if (id === "latent-update") chrome.tabs.create({ url: UPDATE_PAGE });
});
