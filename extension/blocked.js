const q = new URLSearchParams(location.search), rule = q.get("rule");
document.getElementById("rule").textContent = rule ? `Blocked: ${rule}` : "Blocked by your block list";
try {
  const url = new URL(q.get("u"));
  if (url.protocol === "http:" || url.protocol === "https:") {
    document.getElementById("orig").href = url.href;
    document.getElementById("orig-wrap").hidden = false;
  }
} catch {}
document.getElementById("close").addEventListener("click", async () => {
  const tab = await chrome.tabs.getCurrent();
  if (tab) chrome.tabs.remove(tab.id); else window.close();
});
