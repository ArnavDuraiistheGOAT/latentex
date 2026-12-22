import { FilesetResolver, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const rule = params.get("rule");
if (rule) $("blockedReason").textContent = `You opened a blocked page (${rule}). Choose a short movement break or skip to return to studying.`;

const CONFIG = {
  squat: { title: "Squats", low: 105, high: 155, start: "top", chains: [[23,25,27],[24,26,28]], joints: [0,11,12,23,24,25,26,27,28], tips: ["Use a front or slight-front view, far enough away to show your whole body.", "Keep your head, hips, knees, and feet in frame.", "Lower only as far as is comfortable, then stand tall again."] },
  pushup: { title: "Push-ups", low: 95, high: 155, start: "top", chains: [[11,13,15],[12,14,16]], joints: [11,12,13,14,15,16,23,24,27,28], tips: ["Place the camera low and to your side for a clear side view.", "Keep shoulders, elbows, wrists, hips, and ankles visible.", "A wall or sturdy counter incline is a valid easier variation. Keep the movement comfortable."] },
  situp: { title: "Sit-ups", low: 100, high: 145, start: "bottom", chains: [[11,23,25],[12,24,26]], joints: [0,11,12,23,24,25,26], tips: ["Place the camera to your side so shoulders, hips, and knees are visible.", "Keep your upper body and knees in frame.", "Use a comfortable range; avoid pulling on your neck."] }
};
const state = { exercise:"squat", count:0, phase:null, candidate:null, candidateFrames:0, values:[], lastCountAt:0, busy:false, running:false, landmarker:null, stream:null, raf:0, lastVideoTime:-1, completed:false };
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function angle(a,b,c) {
  const u=[a.x-b.x,a.y-b.y],v=[c.x-b.x,c.y-b.y],m=Math.hypot(...u)*Math.hypot(...v);
  return m>1e-5?Math.acos(clamp((u[0]*v[0]+u[1]*v[1])/m,-1,1))*180/Math.PI:null;
}
function good(p){return !!p && (p.visibility ?? 1) >= .65;}
function setFeedback(s,kind=""){ $("feedback").textContent=s; $("feedback").className="status "+kind; }
function updateGuide(){
  const c=CONFIG[state.exercise];
  $("exerciseTitle").textContent=`${c.title} · ${state.count} / 10`;
  $("alignment").replaceChildren(...c.tips.map(t=>{const li=document.createElement("li");li.textContent=t;return li;}));
  document.querySelectorAll("[data-ex]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.ex===state.exercise)));
}
function choose(ex){if(state.running||state.busy)return;state.exercise=ex;resetCounter();updateGuide();}
function resetCounter(){
  state.count=0;state.phase=CONFIG[state.exercise].start;state.candidate=null;state.candidateFrames=0;state.values=[];state.lastCountAt=0;state.completed=false;
  $("count").innerHTML='0<span class="muted">/10</span>';$("progress").style.width="0%";
}
document.querySelectorAll("[data-ex]").forEach(b=>b.addEventListener("click",()=>choose(b.dataset.ex)));
function stopCamera(){
  state.running=false;cancelAnimationFrame(state.raf);
  if(state.stream)state.stream.getTracks().forEach(t=>t.stop());
  state.stream=null;$("video").srcObject=null;
}
function leave(){stopCamera();location.href=new URL("session.html",location.href).href;}
$("skipTop").onclick=leave;$("skip").onclick=leave;$("return").onclick=leave;
$("stopCamera").onclick=()=>{stopCamera();setFeedback("Camera paused. You can return to your session or reload this page to restart tracking.","warn");};
$("closeTab").onclick=()=>{window.close();setFeedback("If this tab stays open, use Return to study.","warn");};
$("begin").onclick=async()=>{
  if(state.busy)return;state.busy=true;$("begin").disabled=true;
  try{
    $("picker").classList.add("hidden");$("challenge").classList.remove("hidden");resetCounter();updateGuide();
    if(!navigator.mediaDevices?.getUserMedia)throw new Error("Camera access requires HTTPS or localhost.");
    setFeedback("Requesting camera permission…");
    state.stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:"user",width:{ideal:1280},height:{ideal:720}}});
    const video=$("video");video.srcObject=state.stream;await video.play();
    setFeedback("Loading pose model…");
    const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    state.landmarker=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",delegate:"GPU"},runningMode:"VIDEO",numPoses:1,minPoseDetectionConfidence:.65,minPosePresenceConfidence:.65,minTrackingConfidence:.65});
    state.running=true;setFeedback("Position the camera using the alignment tips. Counting starts after a clear starting position is detected.");loop();
  }catch(e){
    console.error(e);stopCamera();$("picker").classList.remove("hidden");$("challenge").classList.add("hidden");$("begin").disabled=false;
    setFeedback(e.name==="NotAllowedError"?"Camera permission was denied. Allow access or skip the break.":`Could not start tracking: ${e.message}. You can skip the break.`,"error");
  }finally{state.busy=false;}
};
function metricFor(lm){
  const cfg=CONFIG[state.exercise];
  const options=cfg.chains.map(chain=>chain.every(i=>good(lm[i]))?angle(lm[chain[0]],lm[chain[1]],lm[chain[2]]):null).filter(v=>v!==null);
  if(!options.length)return null;
  options.sort((a,b)=>a-b);return options[Math.floor(options.length/2)];
}
function enoughVisible(lm){
  const cfg=CONFIG[state.exercise];
  const core=cfg.joints.filter(i=>i!==27&&i!==28&&i!==15&&i!==16);
  const visible=core.filter(i=>good(lm[i])).length;
  const required=Math.ceil(core.length*.78);
  const chainVisible=cfg.chains.some(chain=>chain.every(i=>good(lm[i])));
  return visible>=required&&chainVisible;
}
function median(values){const a=[...values].sort((x,y)=>x-y);return a[Math.floor(a.length/2)];}
function stablePhase(next){
  if(state.candidate===next)state.candidateFrames++;else{state.candidate=next;state.candidateFrames=1;}
  if(state.candidateFrames>=3&&state.phase!==next){state.phase=next;state.candidateFrames=0;return true;}
  return false;
}
function updateRep(raw,now){
  state.values.push(raw);if(state.values.length>5)state.values.shift();
  const value=median(state.values),cfg=CONFIG[state.exercise];
  const low=value<=cfg.low,high=value>=cfg.high;
  $("phase").textContent=state.phase==="top"?"Starting position: lower with control.":state.phase==="bottom"?"Return smoothly to the starting position.":"Hold a clear position…";
  if(state.phase===null){
    if((cfg.start==="top"&&high)||(cfg.start==="bottom"&&low)){if(stablePhase(cfg.start))setFeedback("Starting position recognized. Complete a controlled full repetition.");}
    else{state.candidate=null;state.candidateFrames=0;setFeedback(cfg.start==="top"?"Stand with arms/legs extended to begin.":"Move into your comfortable lowered starting position.","warn");}
    return;
  }
  if(state.phase==="top"&&low){
    if(stablePhase("bottom"))setFeedback("Good range. Return to the starting position.");
  }else if(state.phase==="bottom"&&high){
    if(stablePhase("top")){
      // Squat/push-up: top -> bottom -> top. Sit-up: bottom -> top -> bottom.
      const completed=cfg.start==="top";
      if(completed&&now-state.lastCountAt>850)countRep(now);
      else if(!completed)setFeedback("Top position reached. Lower back with control to finish the rep.");
    }
  }else{state.candidate=null;state.candidateFrames=0;}
  if(cfg.start==="bottom"&&state.phase==="top"&&low){
    if(stablePhase("bottom")&&now-state.lastCountAt>850)countRep(now);
  }
}
function countRep(now){
  state.count++;state.lastCountAt=now;
  $("count").innerHTML=`${state.count}<span class="muted">/10</span>`;
  $("exerciseTitle").textContent=`${CONFIG[state.exercise].title} · ${state.count} / 10`;
  $("progress").style.width=`${state.count*10}%`;
  setFeedback(`Rep ${state.count} counted. Keep the movement smooth and comfortable.`);
  if(state.count>=10)finish();
}
function draw(lm){
  const c=$("overlay"),v=$("video"),ctx=c.getContext("2d"),w=v.videoWidth,h=v.videoHeight;if(!w||!h)return;
  c.width=w;c.height=h;ctx.clearRect(0,0,w,h);
  const pairs=[[11,13],[13,15],[12,14],[14,16],[11,12],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]];
  ctx.lineWidth=Math.max(3,w/240);ctx.strokeStyle="#a3e635";
  for(const [a,b] of pairs)if(good(lm[a])&&good(lm[b])){ctx.beginPath();ctx.moveTo(lm[a].x*w,lm[a].y*h);ctx.lineTo(lm[b].x*w,lm[b].y*h);ctx.stroke();}
  ctx.fillStyle="#67e8f9";for(const p of lm)if(good(p)){ctx.beginPath();ctx.arc(p.x*w,p.y*h,Math.max(3,w/150),0,Math.PI*2);ctx.fill();}
}
function loop(){
  if(!state.running)return;
  const video=$("video"),now=performance.now();
  if(video.currentTime!==state.lastVideoTime){
    state.lastVideoTime=video.currentTime;
    const result=state.landmarker.detectForVideo(video,now),lm=result.landmarks?.[0];
    if(!lm){state.values=[];setFeedback("No person detected. Move into the camera view.","warn");$("phase").textContent="Person not detected";}
    else{
      draw(lm);
      if(!enoughVisible(lm)){state.values=[];setFeedback("Tracking confidence is low. Adjust the camera until the required joints are visible.","warn");$("phase").textContent="Adjust camera position";}
      else{
        const metric=metricFor(lm);
        if(metric===null){state.values=[];setFeedback("Could not track the movement angle. Try a clearer side/front view.","warn");}
        else updateRep(metric,now);
      }
    }
  }
  state.raf=requestAnimationFrame(loop);
}
function finish(){
  if(state.completed)return;state.completed=true;stopCamera();
  $("challenge").classList.add("hidden");$("complete").classList.remove("hidden");
}
updateGuide();
