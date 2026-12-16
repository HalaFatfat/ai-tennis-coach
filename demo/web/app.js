/* AI Tennis Coach · live demo front end (served by demo/coach_server.py).
 *
 * Flow: webcam (or hidden U key / drag-drop: a video file) -> JPEG frames
 *   -> POST /api/pose -> /api/classify -> /api/coach -> results.
 * /api/check (one small JPEG) drives the "full body visible" pill on the record screen.
 *
 * Keys: Space = record / play-pause, Enter or N = next player, Esc = start over,
 *       U = load a video file instead of the webcam (backup, not shown on screen).
 */
"use strict";

const CFG = {
  countdown: 3,          // seconds before recording
  recordMs: 3500,        // length of the recording
  captureWidth: 640,     // JPEG width sent to the server (THETIS is 640x480)
  minGapMs: 45,          // at most ~22 fps; the server resamples to 18 fps
  checkMs: 350,          // body-visibility check interval
  uploadMaxS: 10,        // uploaded clips: first N seconds
  uploadFps: 18,
};
const FAMILY_NAMES = {
  forehand: "Forehand", backhand: "Backhand", serve: "Serve",
  forehand_volley: "Forehand volley", backhand_volley: "Backhand volley", smash: "Smash",
};
const BODY_PART = [
  ["free_wrist", "Free hand"], ["knee", "Knees"], ["stance", "Feet"], ["elbow", "Elbow"],
  ["shoulder_turn", "Shoulders"], ["shoulder", "Shoulder"], ["hip", "Hips"], ["trunk", "Trunk"],
  ["contact_height", "Contact point"], ["speed", "Racket arm"], ["time", "Timing"],
];
const SHORT = {
  racket_elbow_at_contact: "Elbow at contact", racket_elbow_min: "Tightest elbow bend",
  racket_elbow_rom: "Elbow range of motion", racket_shoulder_at_contact: "Shoulder at contact",
  racket_shoulder_max: "Highest arm lift", contact_height: "Contact height",
  free_wrist_height_max: "Free hand height", knee_at_contact: "Knees at contact", knee_min: "Deepest knee bend",
  stance_width_at_contact: "Stance width", shoulder_turn: "Shoulder turn", hip_turn: "Hip turn",
  trunk_lean_at_contact: "Trunk lean", peak_swing_speed: "Swing speed", forward_swing_time: "Forward swing time",
};
const COLORS = { you: "#f08a5d", expert: "#f4efe4", bone: "rgba(244,239,228,.9)", ring: "#f2c14e", dim: "rgba(244,239,228,.35)" };

const $ = (s) => document.querySelector(s);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pct = (p) => `${Math.round(p * 100)}%`;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

const S = {
  screen: "record", camOk: false, recording: false, run: 0,
  clip: null, pose: null, cls: null, coach: null, family: null,
  checkSupported: true, checkBusy: false, lastCheck: null,
};

/* ---------------- screens ---------------- */
function show(name) {
  S.screen = name;
  document.querySelectorAll(".screen").forEach((el) => el.classList.toggle("active", el.id === `screen-${name}`));
  if (name !== "results") Replay.stop();
  if (name !== "process") Proc.stop();
  if (name === "results") requestAnimationFrame(() => Replay.resize());
}

function reset() {
  S.run++;
  S.clip = S.pose = S.cls = S.coach = S.family = null;
  S.recording = false;
  $("#stage").classList.remove("recording");
  $("#countdown").textContent = "";
  show("record");
}

/* ---------------- camera ---------------- */
const cam = $("#cam");
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
    });
    cam.srcObject = stream;
    await cam.play();
    S.camOk = true;
    setHint(false, "Checking you're in view…");
  } catch (e) {
    $("#cam-error").hidden = false;
    $("#cam-error").textContent = "The camera isn't available. Allow camera access for this page and reload.";
    $("#body-pill").hidden = true;
  }
}

function setHint(ready, text) {
  $("#stage").classList.toggle("ready", !!ready);
  $("#body-hint").textContent = text;
}

function toJpeg(source, sw, sh, width, quality) {
  const w = Math.min(width, sw);
  const h = Math.round((sh * w) / sw);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  c.getContext("2d").drawImage(source, 0, 0, w, h);
  return new Promise((res) => c.toBlob(res, "image/jpeg", quality));
}
const grabCam = (width, q) => toJpeg(cam, cam.videoWidth, cam.videoHeight, width, q);

/* live "whole body visible" check */
async function checkTick() {
  if (S.screen !== "record" || S.recording || !S.camOk || !S.checkSupported || S.checkBusy || document.hidden) return;
  if (!cam.videoWidth) return;
  S.checkBusy = true;
  try {
    const blob = await grabCam(320, 0.7);
    const r = await fetch("/api/check", { method: "POST", body: blob });
    if (r.status === 404) { S.checkSupported = false; $("#stage").classList.add("no-check"); return; }
    const d = await r.json();
    if (d.error) return;
    if (S.recording || S.screen !== "record") return;
    S.lastCheck = { ...d, at: performance.now() };
    setHint(d.ready, d.ready ? "Ready! Press Record or Space" : d.hint);
    drawCamOverlay();
  } catch (e) {
    /* server busy or offline: keep the last state */
  } finally {
    S.checkBusy = false;
  }
}
setInterval(checkTick, CFG.checkMs);

function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return { w, h, dpr };
}
function containRect(W, H, iw, ih) {
  const s = Math.min(W / iw, H / ih);
  return { x: (W - iw * s) / 2, y: (H - ih * s) / 2, w: iw * s, h: ih * s };
}

function drawSkeleton(ctx, pts, edges, color, lw, rings, ringColor) {
  // pts: [[px, py] | null]
  ctx.lineCap = "round";
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  for (const [a, b] of edges) {
    if (!pts[a] || !pts[b]) continue;
    ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke();
  }
  ctx.fillStyle = color;
  pts.forEach((p, i) => {
    if (!p) return;
    ctx.beginPath(); ctx.arc(p[0], p[1], i === 0 ? lw * 1.6 : lw * 0.9, 0, Math.PI * 2); ctx.fill();
  });
  if (rings && rings.size) {
    const pulse = 1 + 0.18 * Math.sin(performance.now() / 180);
    ctx.strokeStyle = ringColor || COLORS.ring;
    ctx.lineWidth = lw * 0.8;
    rings.forEach((i) => {
      if (!pts[i]) return;
      ctx.beginPath(); ctx.arc(pts[i][0], pts[i][1], lw * 3.4 * pulse, 0, Math.PI * 2); ctx.stroke();
    });
  }
}

function drawCamOverlay() {
  const cv = $("#cam-overlay");
  const { w, h, dpr } = fitCanvas(cv);
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const d = S.lastCheck;
  if (!d || !d.joints || !d.joints.length || S.recording) return;
  const r = containRect(w, h, cam.videoWidth || 16, cam.videoHeight || 9);
  const pts = d.joints.map(([x, y, v]) => (v >= 0.3 ? [r.x + x * r.w, r.y + y * r.h] : null));
  drawSkeleton(ctx, pts, d.edges, d.ready ? "rgba(120,230,160,.9)" : "rgba(242,193,78,.9)", 3 * dpr);
}
setInterval(() => {  // clear a stale overlay
  if (S.lastCheck && performance.now() - S.lastCheck.at > 1500) { S.lastCheck = null; drawCamOverlay(); }
}, 500);

/* ---------------- sound ---------------- */
let audio = null;
function beep(freq, dur) {
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = freq; o.type = "sine";
    g.gain.setValueAtTime(0.15, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + dur);
    o.connect(g).connect(audio.destination);
    o.start(); o.stop(audio.currentTime + dur);
  } catch (e) { /* no sound is fine */ }
}

/* ---------------- recording ---------------- */
function showCount(text, go) {
  const el = $("#countdown");
  el.classList.toggle("go", !!go);
  el.innerHTML = "";
  if (text === "") return;
  const span = document.createElement("span");
  span.className = "pop";
  span.textContent = text;
  el.appendChild(span);
}

async function record() {
  if (S.screen !== "record" || S.recording) return;
  if (!S.camOk) return;
  S.recording = true;
  const run = S.run;
  S.lastCheck = null; drawCamOverlay();
  for (let n = CFG.countdown; n >= 1; n--) {
    showCount(String(n)); beep(660, 0.12);
    await sleep(1000);
    if (run !== S.run) return;
  }
  showCount("Swing!", true); beep(990, 0.3);
  const stage = $("#stage"), bar = $("#rec-bar i");
  stage.classList.add("recording");

  const pending = [];
  const t0 = performance.now();
  let last = -1e9;
  await new Promise((done) => {
    const grab = () => {
      const now = performance.now(), el = now - t0;
      bar.style.width = `${Math.min(100, (el / CFG.recordMs) * 100)}%`;
      if (el >= CFG.recordMs) return done();
      if (now - last >= CFG.minGapMs) {
        last = now;
        pending.push(grabCam(CFG.captureWidth, 0.82).then((blob) => ({ blob, t: el })));
      }
      if (cam.requestVideoFrameCallback) cam.requestVideoFrameCallback(grab);
      else requestAnimationFrame(grab);
    };
    grab();
  });
  stage.classList.remove("recording");
  bar.style.width = "0";
  showCount("");
  S.recording = false;
  if (run !== S.run) return;
  const frames = (await Promise.all(pending)).filter((f) => f.blob);
  beep(520, 0.15);
  runPipeline(frames);
}

/* backup: a video file (U key or drag & drop) */
async function fromFile(file) {
  if (!file || S.recording) return;
  const run = ++S.run;
  show("process");
  resetSteps();
  setStatus("Reading your video…", "Taking 18 frames per second from the file.");
  setStep("video", "active");
  const url = URL.createObjectURL(file);
  const v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
  try {
    await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = () => rej(new Error("This video file can't be opened here. Try an .mp4 or .mov.")); });
    const dur = Math.min(v.duration || 0, CFG.uploadMaxS);
    const frames = [];
    for (let t = 0; t < dur; t += 1 / CFG.uploadFps) {
      v.currentTime = t;
      await new Promise((res) => { v.onseeked = res; });
      if (run !== S.run) return;
      frames.push({ blob: await toJpeg(v, v.videoWidth, v.videoHeight, CFG.captureWidth, 0.85), t: t * 1000 });
    }
    runPipeline(frames, run);
  } catch (e) {
    fail(e.message);
  } finally {
    URL.revokeObjectURL(url);
  }
}

/* ---------------- server ---------------- */
async function api(path, body) {
  let r;
  try {
    r = await fetch(path, {
      method: "POST",
      body: body instanceof Blob ? body : JSON.stringify(body),
      headers: body instanceof Blob ? {} : { "Content-Type": "application/json" },
    });
  } catch (e) {
    throw new Error("Can't reach the demo server. Is coach_server.py still running?");
  }
  let data = {};
  try { data = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok || data.error) throw new Error(data.error || `The server answered ${r.status}. Please try again.`);
  return data;
}

function packFrames(frames) {
  // [u32 header length][JSON header][u32 len][jpeg] ... (read by coach_server.decode_frames)
  const u32 = (n) => { const b = new ArrayBuffer(4); new DataView(b).setUint32(0, n, true); return b; };
  const header = new TextEncoder().encode(JSON.stringify({ timestamps: frames.map((f) => Math.round(f.t * 10) / 10) }));
  const parts = [u32(header.length), header];
  for (const f of frames) parts.push(u32(f.blob.size), f.blob);
  return new Blob(parts, { type: "application/octet-stream" });
}

/* ---------------- process screen ---------------- */
function resetSteps() {
  document.querySelectorAll(".step").forEach((el) => {
    el.classList.remove("active", "done", "failed");
    const sub = el.querySelector("[data-sub]");
    if (!sub.dataset.orig) sub.dataset.orig = sub.textContent;
    sub.textContent = sub.dataset.orig;
  });
  $("#ask-card").hidden = true;
  $("#err-card").hidden = true;
  $("#proc-status").hidden = false;
}
function setStep(name, status, sub) {
  const el = document.querySelector(`.step[data-step="${name}"]`);
  el.classList.remove("active", "done", "failed");
  if (status) el.classList.add(status);
  if (sub) el.querySelector("[data-sub]").textContent = sub;
}
function setStatus(title, text) {
  $("#proc-title").textContent = title;
  $("#proc-text").textContent = text;
}
function fail(message) {
  const active = document.querySelector(".step.active");
  if (active) { active.classList.remove("active"); active.classList.add("failed"); }
  $("#proc-status").hidden = true;
  $("#ask-card").hidden = true;
  $("#err-card").hidden = false;
  $("#err-text").textContent = message;
  if (S.screen !== "process") show("process");
}
const atLeast = (p, ms) => Promise.all([p, sleep(ms)]).then(([v]) => v);

async function decodeClip(frames) {
  const imgs = await Promise.all(frames.map((f) => createImageBitmap(f.blob).catch(() => null)));
  return frames.map((f, i) => ({ t: f.t, img: imgs[i] })).filter((f) => f.img);
}

async function runPipeline(frames, run) {
  run = run || ++S.run;
  show("process");
  resetSteps();
  if (frames.length < 10) return fail("We didn't get enough frames. Check the camera and try again.");
  S.pose = S.cls = S.coach = null;
  S.clip = await decodeClip(frames);
  if (run !== S.run) return;
  setStep("video", "done", `${frames.length} frames`);
  setStep("pose", "active");
  setStatus("Finding your joints…", "MediaPipe looks for 23 body joints in every frame.");
  Proc.start();
  try {
    const pose = await atLeast(api("/api/pose", packFrames(frames)), 700);
    if (run !== S.run) return;
    S.pose = pose;
    setStep("pose", "done", `${pose.used[1] - pose.used[0]} frames with your whole body`);
    setStep("norm", "active");
    setStatus("Normalising…", "Centring on your hips and scaling by your torso, so height and distance don't matter.");
    await sleep(650);
    setStep("norm", "done");
    setStep("ens", "active");
    setStatus("Recognising the stroke…", "1D CNN + ST-GCN look at joints, bones and motion (3 seeds each).");
    const cls = await atLeast(api("/api/classify", { session: pose.session }), 800);
    if (run !== S.run) return;
    S.cls = cls;
    setStep("ens", "done");
    setStep("stroke", "done", `${FAMILY_NAMES[cls.family]} · ${pct(cls.confidence)}`);
    let family = cls.family;
    if (!cls.confident) {
      family = await askFamily(cls);
      if (run !== S.run) return;
    }
    await coachFor(family, run);
  } catch (e) {
    if (run === S.run) fail(e.message);
  }
}

function familyButtons(container, families, onPick, current) {
  container.innerHTML = "";
  for (const { family, probability } of families) {
    const b = document.createElement("button");
    b.type = "button";
    if (family === current) b.classList.add("current");
    const name = document.createElement("span");
    name.textContent = FAMILY_NAMES[family];
    b.appendChild(name);
    if (probability !== undefined && !container.classList.contains("mini")) {
      const p = document.createElement("span");
      p.className = "p";
      p.textContent = pct(probability);
      b.appendChild(p);
    }
    b.addEventListener("click", (e) => { e.currentTarget.blur(); onPick(family); });
    container.appendChild(b);
  }
}

function askFamily(cls) {
  return new Promise((resolve) => {
    $("#proc-status").hidden = true;
    $("#ask-card").hidden = false;
    $("#ask-text").textContent =
      `Our best guess is ${FAMILY_NAMES[cls.family].toLowerCase()} at ${pct(cls.confidence)}, below our 50% bar. Which stroke was it?`;
    familyButtons($("#ask-buttons"), cls.families, (f) => {
      $("#ask-card").hidden = true;
      $("#proc-status").hidden = false;
      resolve(f);
    });
  });
}

async function coachFor(family, run) {
  setStep("tip", "active");
  setStatus("Comparing with the experts…", "Measuring your swing and lining it up with the expert average (DTW).");
  const coach = await atLeast(api("/api/coach", { session: S.pose.session, family }), 700);
  if (run !== S.run) return;
  S.coach = coach;
  S.family = family;
  setStep("tip", "done");
  await sleep(350);
  if (run !== S.run) return;
  renderResults();
  show("results");
  setTimeout(() => { if (S.screen === "results") Replay.play(); }, 600);
}

/* replay of the recorded clip (with the pose once it's back) on the process screen */
const Proc = {
  raf: 0, t0: 0,
  start() { this.stop(); this.t0 = performance.now(); const loop = () => { this.draw(); this.raf = requestAnimationFrame(loop); }; loop(); },
  stop() { cancelAnimationFrame(this.raf); this.raf = 0; },
  draw() {
    const clip = S.clip;
    if (!clip || !clip.length) return;
    const cv = $("#proc-canvas");
    const { w, h, dpr } = fitCanvas(cv);
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    const total = clip[clip.length - 1].t + 60;
    const t = (performance.now() - this.t0) % total;
    let i = 0;
    while (i < clip.length - 1 && clip[i + 1].t <= t) i++;
    const img = clip[i].img;
    const r = containRect(w, h, img.width, img.height);
    ctx.globalAlpha = S.pose ? 0.6 : 1;
    ctx.drawImage(img, r.x, r.y, r.w, r.h);
    ctx.globalAlpha = 1;
    if (S.pose) {
      const k = nearestKept(clip[i].t);
      const inUse = k >= S.pose.used[0] && k < S.pose.used[1];
      drawSkeleton(ctx, overlayPts(k, r), S.pose.edges, inUse ? COLORS.you : COLORS.dim, 3 * dpr);
    }
  },
};

function nearestKept(t) {
  const ts = S.pose.timestamps_ms;
  let best = 0;
  for (let k = 1; k < ts.length; k++) if (Math.abs(ts[k] - t) < Math.abs(ts[best] - t)) best = k;
  return best;
}
function overlayPts(k, r) {
  const row = S.pose.overlay[k] || [];
  return row.map(([x, y, v]) => (x >= 0 && v >= 0.2 ? [r.x + x * r.w, r.y + y * r.h] : null));
}
function clipFrameAt(t) {
  let best = 0;
  for (let i = 1; i < S.clip.length; i++) if (Math.abs(S.clip[i].t - t) < Math.abs(S.clip[best].t - t)) best = i;
  return S.clip[best].img;
}

/* ---------------- results ---------------- */
function bodyPart(feature) {
  for (const [key, name] of BODY_PART) if (feature.includes(key)) return name;
  return "Technique";
}
function fmt(v, unit) {
  if (unit === "deg") return `${Math.round(v)}°`;
  if (unit === "s") return `${v.toFixed(2)} s`;
  if (unit === "torso") return `${v.toFixed(2)}×torso`;
  if (unit === "torso/s") return `${v.toFixed(1)} torso/s`;
  return v.toFixed(2);
}

function renderResults() {
  const { cls, coach, family } = S;
  // stroke
  const picked = family !== cls.family;
  const prob = (cls.families.find((f) => f.family === family) || {}).probability || 0;
  $("#stroke-name").textContent = picked ? `${FAMILY_NAMES[family]}` : `${FAMILY_NAMES[family]} · ${pct(prob)}`;
  const bars = $("#fam-bars");
  bars.innerHTML = "";
  for (const f of cls.families) {
    const row = document.createElement("div");
    row.className = "fam" + (f.family === family ? " lead" : "");
    row.innerHTML = `<span></span><div class="track"><i></i></div><span class="v"></span>`;
    row.children[0].textContent = FAMILY_NAMES[f.family];
    row.children[2].textContent = pct(f.probability);
    bars.appendChild(row);
    requestAnimationFrame(() => requestAnimationFrame(() => { row.querySelector("i").style.width = `${Math.max(1, f.probability * 100)}%`; }));
  }
  const top = cls.classes && cls.classes[0];
  $("#class-line").textContent = picked
    ? `You picked ${FAMILY_NAMES[family].toLowerCase()}; tips use the ${coach.stroke.toLowerCase()} experts.`
    : top ? `Most likely of 12 classes: ${top.stroke.toLowerCase()} (${pct(top.probability)}).` : "";
  familyButtons($("#wrong-buttons"), Object.keys(FAMILY_NAMES).map((f) => ({ family: f })), rerunCoach, family);

  // tips
  const tips = $("#tips");
  tips.innerHTML = "";
  Replay.focusJoints = null;
  if (coach.status === "ok" && coach.items.length) {
    coach.items.slice(0, 3).forEach((it, n) => {
      const el = document.createElement("div");
      el.className = "tip-item";
      el.innerHTML = `<div class="n"></div><div><div class="tag"></div><p></p></div>`;
      el.querySelector(".n").textContent = n + 1;
      el.querySelector(".tag").textContent = `${bodyPart(it.feature)} · ${it.phase}`;
      el.querySelector("p").textContent = it.sentence;
      el.addEventListener("click", () => {
        const on = !el.classList.contains("on");
        tips.querySelectorAll(".tip-item").forEach((x) => x.classList.remove("on"));
        el.classList.toggle("on", on);
        Replay.focusJoints = on ? new Set(it.joints) : null;
        if (on && Number.isInteger(it.frame)) Replay.seek(it.frame);
      });
      tips.appendChild(el);
    });
  } else {
    const p = document.createElement("p");
    p.className = "tip-good";
    p.textContent = (coach.status === "no_major_difference" ? "Nice swing! " : "") + coach.sentence;
    tips.appendChild(p);
  }
  const notes = [];
  if (coach.exploratory && coach.items.length) notes.push("Exploratory: for this stroke the measures passed a weaker statistical test.");
  if (coach.percentile !== null && coach.percentile !== undefined)
    notes.push(`Overall swing shape: closer to the expert average than ${Math.round(100 - coach.percentile)}% of expert swings.`);
  for (const t of notes) { const d = document.createElement("div"); d.className = "note"; d.textContent = t; tips.appendChild(d); }

  // gauges
  const g = $("#gauges");
  g.innerHTML = "";
  const ms = [...coach.measures].sort((a, b) => (b.flagged - a.flagged) || (Math.abs(b.z) - Math.abs(a.z))).slice(0, 6);
  for (const m of ms) {
    const lo0 = Math.min(m.band[0], m.value, m.beginner, m.expert), hi0 = Math.max(m.band[1], m.value, m.beginner, m.expert);
    const pad = (hi0 - lo0) * 0.12 || 1, lo = lo0 - pad, hi = hi0 + pad;
    const pos = (v) => `${((v - lo) / (hi - lo)) * 100}%`;
    const el = document.createElement("div");
    el.className = "gauge" + (m.flagged ? " flag" : "") + (m.skipped ? " skip" : "");
    el.innerHTML = `<div class="lab"><span></span><b></b></div>
      <div class="g"><div class="band"></div><div class="beg"></div><div class="exp"></div><div class="you"></div></div>
      <div class="muted small sub"></div>`;
    el.querySelector(".lab span").textContent = SHORT[m.feature] || cap(m.label);
    el.title = cap(m.label);
    el.querySelector(".lab b").textContent = m.skipped ? "–" : fmt(m.value, m.unit);
    el.querySelector(".band").style.left = pos(m.band[0]);
    el.querySelector(".band").style.width = `calc(${pos(m.band[1])} - ${pos(m.band[0])})`;
    el.querySelector(".beg").style.left = pos(m.beginner);
    el.querySelector(".exp").style.left = pos(m.expert);
    const you = el.querySelector(".you");
    you.style.left = pos(lo0);
    if (m.skipped) you.style.display = "none";
    else requestAnimationFrame(() => requestAnimationFrame(() => { you.style.left = pos(m.value); }));
    el.querySelector(".sub").textContent = m.skipped
      ? "Not checked: swing not fully in the clip"
      : `Experts ${fmt(m.expert, m.unit)} · beginners ${fmt(m.beginner, m.unit)}`;
    if (!m.skipped) el.addEventListener("click", () => { Replay.focusJoints = new Set(m.joints); Replay.seek(coach.window[1]); });
    g.appendChild(el);
  }
  $("#gauge-note").textContent = ms.length ? "" : "No technique measures for this stroke yet. The expert replay is shown for comparison.";

  Replay.load();
}

async function rerunCoach(family) {
  if (family === S.family || !S.pose) return;
  const run = S.run;
  $("#screen-results").style.opacity = ".55";
  try {
    const coach = await api("/api/coach", { session: S.pose.session, family });
    if (run !== S.run) return;
    S.coach = coach; S.family = family;
    renderResults();
    Replay.play();
  } catch (e) {
    if (run === S.run) fail(e.message);
  } finally {
    $("#screen-results").style.opacity = "";
  }
}

/* side-by-side replay: you (video + skeleton, or skeleton only) vs expert average */
const Replay = {
  raf: 0, i: 0, playing: false, speed: 1, last: 0, acc: 0, stoppedAtContact: false,
  mode: "video", focusJoints: null, box: null,
  load() {
    const c = S.coach;
    this.T = c.player.length;
    this.i = 0; this.acc = 0; this.stoppedAtContact = false;
    this.fps = (S.pose && S.pose.fps) || 18;
    this.flagged = new Set(c.items.flatMap((it) => it.joints));
    const all = [...c.player.flat(), ...c.expert.flat()];
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
    this.box = { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
    const scrub = $("#scrub");
    scrub.max = String(this.T - 1);
    scrub.value = "0";
    const marks = $("#marks");
    marks.innerHTML = "";
    c.window.forEach((f, n) => {
      const m = document.createElement("i");
      if (n === 1) m.className = "contact";
      m.style.left = `${(f / Math.max(1, this.T - 1)) * 100}%`;
      marks.appendChild(m);
    });
    $("#exp-caption").textContent = `Expert average · ${c.n_experts} players`;
    const canVideo = S.clip && S.pose;
    if (!canVideo) this.mode = "skeleton";
    $("#btn-view").hidden = !canVideo;
    $("#btn-view").textContent = this.mode === "video" ? "Skeleton only" : "Show video";
    this.pause();
    this.draw();
  },
  resize() { if (S.coach) this.draw(); },
  play() {
    if (!S.coach) return;
    if (this.i >= this.T - 1) this.i = 0;
    this.playing = true; this.last = performance.now();
    $("#btn-play").textContent = "❚❚";
    this.loop();
  },
  pause() { this.playing = false; $("#btn-play").textContent = "▶"; },
  toggle() { this.playing ? this.pause() : this.play(); },
  stop() { this.pause(); cancelAnimationFrame(this.raf); this.raf = 0; },
  seek(i) { this.pause(); this.i = Math.max(0, Math.min(this.T - 1, i)); this.acc = 0; this.loop(); },
  loop() {
    cancelAnimationFrame(this.raf);
    const tick = (now) => {
      if (this.playing) {
        this.acc += ((now - this.last) / 1000) * this.fps * this.speed;
        this.last = now;
        while (this.acc >= 1) {
          this.acc -= 1;
          this.i++;
          if (!this.stoppedAtContact && this.i === S.coach.window[1]) {
            this.stoppedAtContact = true; this.pause(); this.acc = 0;
            setTimeout(() => { if (S.screen === "results" && !this.playing && this.i === S.coach.window[1]) this.play(); }, 2200);
            break;
          }
          if (this.i >= this.T) { this.i = 0; }
        }
      }
      this.draw();
      this.raf = requestAnimationFrame(tick);  // keeps the rings pulsing while paused
    };
    this.raf = requestAnimationFrame(tick);
  },
  phase(i) {
    const [s, c, e] = S.coach.window;
    if (Math.abs(i - c) <= 1) return "Contact";
    if (i < s) return "Preparation";
    if (i < c) return "Forward swing";
    if (i <= e) return "Follow-through";
    return "Recovery";
  },
  draw() {
    const c = S.coach;
    if (!c) return;
    const i = Math.min(this.i, this.T - 1);
    $("#scrub").value = String(i);
    $("#phase-label").textContent = `${this.phase(i)} · ${i + 1}/${this.T}`;
    const rings = this.focusJoints || this.flagged;
    const you = $("#cv-you"), exp = $("#cv-exp");
    const a = fitCanvas(you), b = fitCanvas(exp);
    // shared scale for both skeleton views
    const { x0, x1, y0, y1 } = this.box;
    const s = Math.min((a.w * 0.86) / (x1 - x0 || 1), (a.h * 0.86) / (y1 - y0 || 1));
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const map = (W, H) => (p) => [W / 2 + (p[0] - cx) * s, H / 2 + (p[1] - cy) * s];
    const lw = Math.max(2.5, a.h / 90);

    const yc = you.getContext("2d");
    yc.clearRect(0, 0, a.w, a.h);
    if (this.mode === "video") {
      const k = S.pose.used[0] + i;
      const img = clipFrameAt(S.pose.timestamps_ms[Math.min(k, S.pose.timestamps_ms.length - 1)]);
      const r = containRect(a.w, a.h, img.width, img.height);
      yc.globalAlpha = 0.7; yc.drawImage(img, r.x, r.y, r.w, r.h); yc.globalAlpha = 1;
      drawSkeleton(yc, overlayPts(k, r), c.edges, COLORS.you, lw, rings);
    } else {
      drawSkeleton(yc, c.player[i].map(map(a.w, a.h)), c.edges, COLORS.you, lw, rings);
    }
    const ec = exp.getContext("2d");
    ec.clearRect(0, 0, b.w, b.h);
    const ref = c.expert[Math.max(0, Math.min(c.expert.length - 1, c.to_ref[i]))];
    drawSkeleton(ec, ref.map(map(b.w, b.h)), c.edges, COLORS.expert, lw, rings, "#9fe1cb");
  },
};

/* ---------------- wiring ---------------- */
function onClick(sel, fn) { $(sel).addEventListener("click", (e) => { e.currentTarget.blur(); fn(); }); }
onClick("#btn-record", record);
onClick("#btn-retry", reset);
onClick("#btn-next", reset);
onClick("#btn-play", () => Replay.toggle());
onClick("#btn-contact", () => S.coach && Replay.seek(S.coach.window[1]));
onClick("#btn-speed", () => {
  Replay.speed = Replay.speed === 1 ? 0.5 : 1;
  $("#btn-speed").textContent = Replay.speed === 1 ? "½×" : "1×";
});
onClick("#btn-view", () => {
  Replay.mode = Replay.mode === "video" ? "skeleton" : "video";
  $("#btn-view").textContent = Replay.mode === "video" ? "Skeleton only" : "Show video";
  Replay.draw();
});
$("#scrub").addEventListener("input", (e) => Replay.seek(Number(e.target.value)));
$("#file-in").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; fromFile(f); });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && f.type.startsWith("video")) fromFile(f); });
window.addEventListener("resize", () => { drawCamOverlay(); Replay.resize(); });

window.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === " ") {
    e.preventDefault();
    if (S.screen === "record") record();
    else if (S.screen === "results") Replay.toggle();
    else if (!$("#err-card").hidden) reset();
  } else if ((k === "enter" || k === "n") && S.screen === "results") {
    e.preventDefault(); reset();
  } else if (k === "enter" && !$("#err-card").hidden) {
    reset();
  } else if (k === "escape") {
    reset();
  } else if (k === "u" && !S.recording) {
    $("#file-in").click();
  } else if (S.screen === "results" && (k === "arrowright" || k === "arrowleft")) {
    Replay.seek(Replay.i + (k === "arrowright" ? 1 : -1));
  }
});

startCamera();
