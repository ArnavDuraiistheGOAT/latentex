const $=id=>document.getElementById(id);
const UPDATE_ZIP="https://github.com/ArnavDuraiistheGOAT/latentex/archive/refs/heads/main.zip";
async function refresh(){
 try{
  const s=await chrome.runtime.sendMessage({type:"latent:getStatus"});
  $("dot").classList.toggle("on",s.active&&!s.paused);
  $("status").textContent=!s.connected?"No active study session":s.paused?"Blocking paused":s.active?"Blocking is active":"Session connected · no rules";
  $("rules").textContent=s.ruleCount;$("count").textContent=s.blockedCount;
  $("toggle").disabled=!s.connected;
  $("toggle").textContent=s.paused?"Resume blocking":"Pause blocking";
  $("toggle").dataset.paused=String(s.paused);
 }catch{$("status").textContent="Could not connect to Latent"}
}
async function showUpdate(info){
 const card=$("update-card");card.style.display="block";
 $("version").textContent="FOCUS EXTENSION · "+info.installedVersion;
 $("update-dot").classList.toggle("on",info.available);
 $("update-title").textContent=info.available?"Update available":"You're up to date";
 $("update-copy").textContent=info.available
  ? "Version "+info.latestVersion+" is available. Download the latest repository ZIP, replace the extension folder, then click Reload on chrome://extensions."
  : (info.checkedAt?"Installed version "+info.installedVersion+" is current.":"Installed version "+info.installedVersion+". Check GitHub for the latest release.");
 $("update-button").style.display=info.available?"flex":"none";
}
$("toggle").addEventListener("click",async()=>{
 await chrome.runtime.sendMessage({type:"latent:setPaused",paused:$("toggle").dataset.paused!=="true"});
 refresh();
});
$("check-update").addEventListener("click",async()=>{
 $("check-update").textContent="Checking…";$("check-update").disabled=true;
 const info=await chrome.runtime.sendMessage({type:"latent:checkUpdate"});
 await showUpdate(info);
 $("check-update").textContent="Check again";$("check-update").disabled=false;
});
$("update-button").addEventListener("click",()=>chrome.tabs.create({url:UPDATE_ZIP}));
refresh();
chrome.runtime.sendMessage({type:"latent:getUpdate"}).then(showUpdate);
