// Runs only on the Latent session site. Passes the block list to the extension and its answers back to the page.
let port = null, wanted = false, timer = null, rules = [];
const toPage = (msg) => window.postMessage({ source: "latent-ext", ...msg }, location.origin);
const send = (m) => { try { port && port.postMessage(m); } catch {} };
const clean = (r) => (Array.isArray(r) ? r.filter((x) => typeof x === "string").slice(0, 100).map((x) => x.slice(0, 200)) : []);

function connect() {
  if (port || !wanted) return;
  port = chrome.runtime.connect({ name: "latent" });
  port.onMessage.addListener((m) => toPage({ type: "site", blocked: !!m.blocked, rule: m.rule || null }));
  port.onDisconnect.addListener(() => { port = null; if (wanted) setTimeout(connect, 500); });  // service worker restarted
  send({ rules });
  clearInterval(timer);
  timer = setInterval(() => send({ ping: 1 }), 20000);
}

window.addEventListener("message", (e) => {
  const m = e.data;
  if (e.source !== window || !m || m.target !== "latent-ext") return;
  if (m.type === "ping") toPage({ type: "ready" });
  if (m.type === "subscribe") { wanted = true; rules = clean(m.rules); port ? send({ rules }) : connect(); }
  if (m.type === "rules") { rules = clean(m.rules); send({ rules }); }
  if (m.type === "unsubscribe") { wanted = false; clearInterval(timer); send({ rules: [] }); if (port) port.disconnect(); port = null; }
});
toPage({ type: "ready" });
