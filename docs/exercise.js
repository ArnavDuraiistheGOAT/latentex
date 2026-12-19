import { FilesetResolver, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const rule = params.get("rule");
if (rule) $("blockedReason").textContent = `You opened a blocked page (${rule}). Complete a short movement break or skip to leave this screen.`;

const state = { exercise: "squat", count: 0, phase: "up", busy: false, running: false, landmarker: null, lastVideoTime: -1, lastCountAt: 0, stream: null, raf: 0, completed: false };
const guides = {
  squat: ["Place the camera in front of you, far enough away to show your head, hips, knees, and feet.", "Face the camera; keep both legs visible and leave space above your head.", "Move at a comfortable pace. A rep counts after standing, lowering with control, then standing fully again."],
  pushup: ["Place the camera at floor height, to your side (side view works best).", "Keep your head, shoulders, hips, knees, and ankles in frame.", "Use a comfortable incline or knee-supported variation if needed. Lower under control and return to a straight-arm position."],
  situp: ["Place the camera to your side so your shoulders, hips, and knees are visible.", "Keep your whole upper body and knees in frame.", "Use a comfortable range of motion. Return to the lowered position before the next repetition."]
};
const titles = { squat: "Squats", pushup: "Push-ups", situp: "Sit-ups" };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function angle(a,b,c) { const ab=[a.x-b.x,a.y-b.y], cb=[c.x-b.x,c.y-b.y]; const d=ab[0]*cb[0]+ab[1]*cb[1]; const m=Math.hypot(...ab)*Math.hypot(...cb); return m ? Math.acos(clamp(d/m,-1,1))*180/Math.PI : 0; }
function visible(...pts) { return pts.every(p => p && (p.visibility ?? 1) > .55); }
function setGuide() { $("alignment").innerHTML = ""; guides[state.exercise].forEach(t => { const li=document.createElement("li"); li.textContent=t; $("alignment").append(li); }); $("exerciseTitle").textContent=`${titles[state.exercise]} · ${state.count} / 10`; }
function choose(ex) { if (state.running) return; state.exercise=ex; document.querySelectorAll("[data-ex]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.ex===ex))); setGuide(); }
document.querySelectorAll("[data-ex]").forEach(b=>b.addEventListener("click",()=>choose(b.dataset.ex)));
function setFeedback(text, cls="") { $("feedback").textContent=text; $("feedback").className=`status ${cls}`; }
function stopCamera() { state.running=false; cancelAnimationFrame(state.raf); if(state.stream) state.stream.getTracks().forEach(t=>t.stop()); state.stream=null; $("video").srcObject=null; }
function leave() { stopCamera(); history.back(); }
$("skipTop").onclick=leave; $("skip").onclick=leave; $("stopCamera").onclick=()=>{stopCamera();setFeedback("Camera paused. Press Set up camera again by reloading this challenge.","warn");};
$("closeTab").onclick=()=>window.close(); $("return").onclick=leave;
$("begin").onclick=async()=>{
  if(state.busy) return; state.busy=true; $("begin").disabled=true;
  try {
    $("picker").classList.add("hidden"); $("challenge").classList.remove("hidden"); setGuide();
    setFeedback("Requesting camera permission…");
    state.stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:960},height:{ideal:720}},audio:false});
    const video=$("video"); video.srcObject=state.stream; await video.play();
    setFeedback("Loading pose tracking model…");
    const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    state.landmarker=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",delegate:"GPU"},runningMode:"VIDEO",numPoses:1});
    state.running=true; setFeedback("Get into the camera frame. Follow the alignment tips."); loop();
  } catch(e) { console.error(e); setFeedback(e.name==="NotAllowedError"?"Camera permission was denied. Allow camera access or skip the challenge.":`Could not start pose tracking: ${e.message}. You can skip the challenge.`,"error"); stopCamera(); $("begin").disabled=false; $("picker").classList.remove("hidden"); $("challenge").classList.add("hidden"); }
  finally {state.busy=false;}
};
function getMetric(lm) {
  // MediaPipe Pose indices: shoulders 11/12, elbows 13/14, wrists 15/16,
  // hips 23/24, knees 25/26, ankles 27/28.
  const L=lm, side = (a,b,c)=>visible(L[a],L[b],L[c])?angle(L[a],L[b],L[c]):null;
  if(state.exercise==="squat") { const left=side(23,25,27), right=side(24,26,28); return left==null?right:right==null?left:(left+right)/2; }
  if(state.exercise==="pushup") { const left=side(11,13,15), right=side(12,14,16); return left==null?right:right==null?left:(left+right)/2; }
  const left=side(11,23,25), right=side(12,24,26); return left==null?right:right==null?left:(left+right)/2;
}
function fullBodyVisible(lm) {
  const ids = state.exercise==="squat"?[0,11,12,23,24,25,26,27,28]:state.exercise==="pushup"?[11,12,13,14,15,16,23,24,27,28]:[0,11,12,23,24,25,26];
  return ids.every(i=>lm[i] && (lm[i].visibility??1)>.5);
}
function updateCounter(metric, now) {
  if(metric==null) { $("phase").textContent="Move into view"; setFeedback("I can't see the required joints clearly. Adjust the camera so your body is fully visible.","warn"); return; }
  const thresholds = state.exercise==="squat"?{low:105,high:155}:state.exercise==="pushup"?{low:95,high:155}:{low:100,high:145};
  if(state.phase==="up") {
    $("phase").textContent=state.exercise==="squat"?"Stand tall, then lower with control.":state.exercise==="pushup"?"Start with arms extended, then lower.":"Start in the lowered position, then curl up.";
    if((state.exercise==="situp"?metric<thresholds.low:metric<thresholds.low)) state.phase="down";
  } else {
    $("phase").textContent="Good range. Return to the starting position.";
    if(metric>thresholds.high && now-state.lastCountAt>650) {
      state.count++; state.phase="up"; state.lastCountAt=now;
      $("count").innerHTML=`${state.count}<span class="muted">/10</span>`;
      $("exerciseTitle").textContent=`${titles[state.exercise]} · ${state.count} / 10`;
      $("progress").style.width=`${state.count*10}%`;
      setFeedback(`Rep ${state.count} counted. Keep a controlled, comfortable pace.`);
      if(state.count>=10) finish();
    }
  }
}
function draw(lm) { const c=$("overlay"),v=$("video"),ctx=c.getContext("2d"); const w=v.videoWidth,h=v.videoHeight;if(!w||!h)return;c.width=w;c.height=h;ctx.clearRect(0,0,w,h);const pairs=[[11,13],[13,15],[12,14],[14,16],[11,12],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]];ctx.lineWidth=Math.max(3,w/240);ctx.strokeStyle="#4fbf72";for(const [a,b] of pairs){if(lm[a]&&lm[b]){ctx.beginPath();ctx.moveTo(lm[a].x*w,lm[a].y*h);ctx.lineTo(lm[b].x*w,lm[b].y*h);ctx.stroke();}}ctx.fillStyle="#7fb9e6";for(const p of lm){if((p.visibility??1)>.45){ctx.beginPath();ctx.arc(p.x*w,p.y*h,Math.max(3,w/150),0,Math.PI*2);ctx.fill();}} }
function loop() { if(!state.running)return; const v=$("video"),now=performance.now(); if(v.currentTime!==state.lastVideoTime){state.lastVideoTime=v.currentTime;const result=state.landmarker.detectForVideo(v,now);const lm=result.landmarks?.[0];if(lm){draw(lm);if(fullBodyVisible(lm)){const metric=getMetric(lm);updateCounter(metric,now);}else{setFeedback("Your body is partly out of frame. Step back or adjust the camera.","warn");$("phase").textContent="Improve camera alignment";}}else{setFeedback("No person detected. Stand where the camera can see you.","warn");$("phase").textContent="Person not detected";}}state.raf=requestAnimationFrame(loop); }
function finish(){if(state.completed)return;state.completed=true;stopCamera();$("challenge").classList.add("hidden");$("complete").classList.remove("hidden");}
setGuide();
