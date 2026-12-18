import { FaceLandmarker, HandLandmarker, FilesetResolver, DrawingUtils } from './lib/vision_bundle.mjs';

const $ = id => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), octx = overlay.getContext('2d');
const chart = $('chart'), cctx = chart.getContext('2d');
const BASE_MS = 20000, LIVE_MS = 4000, CHART_MS = 30000;

// ---- Cue definitions -------------------------------------------------------
// floor: smallest spread trusted from a short baseline. two: deviation in either direction counts.
const CUES = [
  { k: 'pitch',   ch: 'voice', name: 'Voice pitch',          floor: 8,    unit: v => v.toFixed(0) + ' Hz', how: 'Average pitch of voiced speech, found by autocorrelation. Stress tightens the vocal folds and raises it.' },
  { k: 'pitchVar',ch: 'voice', name: 'Pitch wobble',          floor: 0.03, unit: v => (v * 100).toFixed(0) + '%', how: 'How much the pitch swings within the answer.' },
  { k: 'jitter',  ch: 'voice', name: 'Voice tremor',          floor: 0.01, unit: v => (v * 100).toFixed(1) + '%', how: 'Frame-to-frame pitch instability, a rough measure of jitter.' },
  { k: 'loud',    ch: 'voice', name: 'Loudness swings',       floor: 0.06, unit: v => (v * 100).toFixed(0) + '%', how: 'Spread of loudness while speaking.' },
  { k: 'pauses',  ch: 'voice', name: 'Hesitation pauses',     floor: 3,    unit: v => v.toFixed(0) + '/min', how: 'Silences of 0.4 to 3 seconds in the middle of speech.' },
  { k: 'latency', ch: 'voice', name: 'Delay before answering',floor: 0,    unit: v => v.toFixed(1) + ' s', how: 'Time from Start answer to the first sustained speech, compared with the other answers.' },
  { k: 'blink',   ch: 'face',  name: 'Blink rate',            floor: 6,    two: true, unit: v => v.toFixed(0) + '/min', how: 'Blinks per minute from the eyelid blendshapes. Blinks tend to drop during effort and burst afterwards, so both directions count.' },
  { k: 'gaze',    ch: 'face',  name: 'Looking away',          floor: 0.08, unit: v => (v * 100).toFixed(0) + '%', how: 'Share of time the eyes point well off-centre.' },
  { k: 'micro',   ch: 'face',  name: 'Micro-expressions',     floor: 2,    unit: v => v.toFixed(0) + '/min', how: 'Flashes of fear, disgust, sadness, surprise or a one-sided smile that last under half a second.' },
  { k: 'lip',     ch: 'face',  name: 'Lip pressing',          floor: 0.04, unit: v => (v * 100).toFixed(0), how: 'Lips pressed together or rolled in.' },
  { k: 'brow',    ch: 'face',  name: 'Brow tension',          floor: 0.04, unit: v => (v * 100).toFixed(0), how: 'Brows lowered or pulled up in the middle.' },
  { k: 'asym',    ch: 'face',  name: 'Lopsided expression',   floor: 0.03, unit: v => (v * 100).toFixed(0), how: 'Difference between the left and right sides of the smile and brows.' },
  { k: 'head',    ch: 'face',  name: 'Head movement',         floor: 0.03, unit: v => v.toFixed(2), how: 'Speed of the nose tip, in face-widths per second.' },
  { k: 'fidget',  ch: 'hands', name: 'Hand fidgeting',        floor: 0.08, unit: v => v.toFixed(2), how: 'Average speed of the 21 points of each hand, in hand-lengths per second.' },
  { k: 'touch',   ch: 'hands', name: 'Touching the face',     floor: 0.05, unit: v => (v * 100).toFixed(0) + '%', how: 'Share of time a fingertip is on the face, a common self-soothing gesture.' },
];
const CH = { voice: 'var(--voice)', face: 'var(--face)', hands: 'var(--hands)' };
const WEIGHT = { voice: 0.35, face: 0.45, hands: 0.2 };

$('cuetable').innerHTML = CUES.map(c => `<tr><td>${c.name}</td><td>${c.ch[0].toUpperCase() + c.ch.slice(1)}</td><td>${c.how}</td></tr>`).join('');
$('cues').innerHTML = CUES.map(c => `<div class="cue" id="c-${c.k}"><span class="d" style="background:${CH[c.ch]}"></span><span>${c.name}</span><em>–</em></div>`).join('');

// ---- State -----------------------------------------------------------------
let face = null, hands = null, drawer = null;
let mode = null, t0 = 0, lastT = 0, lastVis = 0, lastLive = 0;
let audioCtx = null, analyser = null, mediaSrc = null, micSrc = null, micStream = null, abuf = null;
let S;
function fresh() {
  S = { frames: [], audio: [], events: [], segs: [], trace: [], base: null, cur: null,
        prevNose: null, prevHands: {}, blinkOn: false, touchOn: false, micro: {}, noise: 0.01, lastPitch: 0, lastPitchT: 0 };
}
fresh();

const clock = () => mode === 'file' ? video.currentTime * 1000 : performance.now() - t0;
const status = s => { $('status').textContent = s; };
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const mean = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : null;
const sd = a => { if (a.length < 2) return null; const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// ---- Model loading ----------------------------------------------------------
async function fetchBytes(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; onBytes(value.length); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
async function makeTask(Task, opts) {
  try { return await Task.createFromOptions(fileset, { ...opts, baseOptions: { ...opts.baseOptions, delegate: 'GPU' } }); }
  catch { return await Task.createFromOptions(fileset, { ...opts, baseOptions: { ...opts.baseOptions, delegate: 'CPU' } }); }
}
let fileset;
async function loadModels() {
  let got = 0;
  const show = n => { got += n; $('load').textContent = (got / 1048576).toFixed(1) + ' MB of about 11 MB received'; };
  const [fb, hb] = await Promise.all([fetchBytes('models/face_landmarker.task', show), fetchBytes('models/hand_landmarker.task', show)]);
  $('load').textContent = 'Starting the tracking engine…';
  fileset = await FilesetResolver.forVisionTasks(new URL('lib/wasm', location.href).href.replace(/\/$/, ''));
  face = await makeTask(FaceLandmarker, { baseOptions: { modelAssetBuffer: fb }, runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true });
  hands = await makeTask(HandLandmarker, { baseOptions: { modelAssetBuffer: hb }, runningMode: 'VIDEO', numHands: 2 });
  drawer = new DrawingUtils(octx);
  showMsg('<strong>Ready.</strong><br>Start the camera, or upload a video of someone talking.');
}
loadModels().catch(e => showMsg('<strong>The tracking models did not load.</strong><br><span class="small">' + String(e.message || e).replace(/[<>&]/g, '') + '</span>'));

function showMsg(html) { const m = $('msg'); if (html) { m.innerHTML = html; m.hidden = false; } else m.hidden = true; }

// ---- Sources ---------------------------------------------------------------
function ensureAudio() {
  if (!audioCtx) {
    audioCtx = new AudioContext();
    analyser = audioCtx.createAnalyser(); analyser.fftSize = 2048;
    abuf = new Float32Array(analyser.fftSize);
  }
  audioCtx.resume();
}
function stopMic() {
  if (micSrc) { micSrc.disconnect(); micSrc = null; }
  if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
}
function begin(m) {
  mode = m; fresh(); t0 = performance.now(); lastT = 0;
  $('stage').classList.toggle('mirror', m === 'live');
  $('base').disabled = false; $('reset').disabled = false; $('ask').disabled = true;
  setScore(null); renderLog();
  status(m === 'live' ? 'Step 2: record a baseline while answering easy, true questions.' : 'Step 2: press Record baseline while a calm, honest stretch of the video plays.');
}

$('cam').addEventListener('click', async () => {
  if (!face) { status('The models are still loading.'); return; }
  ensureAudio();
  try {
    const st = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    stopMic(); if (mediaSrc) mediaSrc.disconnect(analyser);
    micStream = st;
    micSrc = audioCtx.createMediaStreamSource(st); micSrc.connect(analyser);
    video.removeAttribute('src'); video.controls = false; video.muted = true;
    video.srcObject = new MediaStream(st.getVideoTracks());
    await video.play();
    showMsg(null); begin('live');
  } catch (e) {
    showMsg('<strong>The camera or microphone is not available here.</strong><br>Inside Claude\'s viewer, pages cannot use the camera. Upload a recorded video instead, or open this app from your own web server to use it live.');
    status('Camera blocked: ' + (e.name || 'error') + '. Upload a video to continue.');
  }
});

$('file').addEventListener('change', async e => {
  const f = e.target.files[0]; if (!f) return;
  if (!face) { status('The models are still loading. Try again in a moment.'); e.target.value = ''; return; }
  ensureAudio(); stopMic();
  if (!mediaSrc) { mediaSrc = audioCtx.createMediaElementSource(video); mediaSrc.connect(audioCtx.destination); }
  mediaSrc.connect(analyser);
  video.srcObject = null;
  if (video.src) URL.revokeObjectURL(video.src);
  video.src = URL.createObjectURL(f); video.muted = false; video.controls = true;
  showMsg(null); begin('file');
  try { await video.play(); } catch { status('Press play on the video, then record a baseline.'); }
  e.target.value = '';
});

// ---- Baseline and answers --------------------------------------------------
$('base').addEventListener('click', () => {
  if (S.cur) return;
  S.segs = S.segs.filter(s => s.kind !== 'base'); S.base = null;
  S.cur = { kind: 'base', label: 'Baseline', t0: clock() };
  $('base').disabled = true; $('ask').disabled = true;
  $('tag').textContent = 'Baseline'; $('tag').hidden = false;
  if (mode === 'file' && video.paused) video.play();
});

$('ask').addEventListener('click', () => {
  if (S.cur && S.cur.kind === 'q') return finishAnswer();
  const n = S.segs.filter(s => s.kind === 'q').length + 1;
  S.cur = { kind: 'q', label: 'Q' + n, text: $('qtext').value.trim(), t0: clock() };
  $('ask').textContent = 'Finish answer'; $('ask').classList.replace('pri', 'rec');
  $('base').disabled = true;
  $('tag').textContent = 'Answer ' + n; $('tag').hidden = false;
  status('Recording the answer. Press Finish answer when the reply is over.');
  if (mode === 'file' && video.paused) video.play();
});

function finishAnswer() {
  const s = S.cur; s.t1 = clock(); S.cur = null;
  $('ask').textContent = 'Start answer'; $('ask').classList.replace('rec', 'pri');
  $('base').disabled = false; $('tag').hidden = true; $('qtext').value = '';
  const prevLat = S.segs.filter(x => x.kind === 'q' && x.latency != null).map(x => x.latency);
  s.latency = latency(s.t0, s.t1);
  const f = feats(s.t0, s.t1);
  f.latency = s.latency;
  s.result = score(f, prevLat);
  s.quality = quality(s.t0, s.t1);
  S.segs.push(s);
  renderLog();
  status(`${s.label} scored ${Math.round(s.result.total * 100)}. Ask another, and mix in easy, true questions for comparison.`);
}

function finishBaseline() {
  const s = S.cur; s.t1 = clock(); S.cur = null; S.segs.push(s);
  $('tag').hidden = true; $('base').disabled = false;
  const wins = [];
  for (let a = s.t0; a + 2000 <= s.t1; a += 1000) wins.push(feats(a, a + 2000));
  const whole = feats(s.t0, s.t1);
  const m = {}, sp = {};
  for (const c of CUES) {
    if (c.k === 'latency') continue;
    const vals = wins.map(w => w[c.k]).filter(v => v != null);
    m[c.k] = whole[c.k] ?? mean(vals);
    sp[c.k] = sd(vals);
  }
  S.base = { m, s: sp };
  const q = quality(s.t0, s.t1);
  $('ask').disabled = false;
  status('Baseline saved. Step 3: type a question, press Start answer, then ask it.' + (q.length ? ' Note: ' + q.join(' ') : ''));
}

$('reset').addEventListener('click', () => {
  if (S.cur && S.cur.kind === 'q') { $('ask').textContent = 'Start answer'; $('ask').classList.replace('rec', 'pri'); }
  begin(mode); $('tag').hidden = true;
});

// ---- Per-frame analysis ----------------------------------------------------
const MICRO = {
  'Surprise':          b => (b.eyeWideLeft + b.eyeWideRight) / 2 * 0.6 + b.browInnerUp * 0.4,
  'Worry':             b => b.browInnerUp,
  'Anger':             b => (b.browDownLeft + b.browDownRight) / 2,
  'Disgust':           b => (b.noseSneerLeft + b.noseSneerRight) / 2,
  'Sadness':           b => (b.mouthFrownLeft + b.mouthFrownRight) / 2,
  'Fear':              b => (b.mouthStretchLeft + b.mouthStretchRight) / 2,
  'One-sided smile':   b => Math.abs(b.mouthSmileLeft - b.mouthSmileRight),
};
const TIPS = [4, 8, 12, 16, 20];

function analyse(t, now) {
  const fr = face.detectForVideo(video, now);
  const hr = hands.detectForVideo(video, now);
  const lm = fr.faceLandmarks?.[0];
  const F = { t, face: !!lm, hands: hr.landmarks.length, fidget: 0, touch: false };
  let box = null;
  if (lm) {
    const b = {}; for (const c of fr.faceBlendshapes[0].categories) b[c.categoryName] = c.score;
    const blink = (b.eyeBlinkLeft + b.eyeBlinkRight) / 2;
    if (!S.blinkOn && blink > 0.5) { S.blinkOn = true; S.events.push({ t, type: 'blink' }); }
    else if (S.blinkOn && blink < 0.3) S.blinkOn = false;
    if (blink < 0.4) {
      const h = ((b.eyeLookOutLeft - b.eyeLookInLeft) + (b.eyeLookInRight - b.eyeLookOutRight)) / 2;
      const v = ((b.eyeLookUpLeft + b.eyeLookUpRight) - (b.eyeLookDownLeft + b.eyeLookDownRight)) / 2;
      F.gaze = Math.hypot(h, v);
    }
    F.lip = (b.mouthPressLeft + b.mouthPressRight + b.mouthRollLower + b.mouthRollUpper) / 4;
    F.brow = (b.browDownLeft + b.browDownRight) / 2 * 0.6 + b.browInnerUp * 0.4;
    F.asym = Math.abs(b.mouthSmileLeft - b.mouthSmileRight) + Math.abs(b.browDownLeft - b.browDownRight) / 2;
    const fw = dist(lm[234], lm[454]) || 0.1;
    if (S.prevNose && t > S.prevNose.t) F.head = Math.min(3, dist(lm[1], S.prevNose.p) / fw / ((t - S.prevNose.t) / 1000));
    S.prevNose = { p: lm[1], t };
    // micro-expressions: a short spike above the slow average
    for (const [name, fn] of Object.entries(MICRO)) {
      const v = fn(b), st = S.micro[name] ??= { ema: v, on: 0 };
      const d = v - st.ema;
      if (!st.on && d > 0.18) st.on = t;
      else if (st.on && d < 0.08) {
        const dur = t - st.on; st.on = 0;
        if (dur >= 40 && dur <= 500) S.events.push({ t, type: 'micro', name });
      }
      if (st.on && t - st.on > 1500) st.on = 0;
      st.ema += (v - st.ema) * (st.on ? 0.01 : 0.04);
    }
    let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    for (const p of lm) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
    const pad = (x1 - x0) * 0.08; box = { x0: x0 - pad, y0: y0 - pad, x1: x1 + pad, y1: y1 + pad };
  }
  const seen = {}, moves = [];
  hr.landmarks.forEach((h, i) => {
    const key = hr.handedness[i]?.[0]?.categoryName || 'h' + i;
    const prev = S.prevHands[key], size = dist(h[0], h[9]) || 0.1;
    if (prev && t > prev.t && t - prev.t < 300) {
      let s = 0; for (let j = 0; j < 21; j++) s += dist(h[j], prev.p[j]);
      moves.push(Math.min(5, s / 21 / size / ((t - prev.t) / 1000)));
    }
    seen[key] = { p: h, t };
    if (box && TIPS.some(j => h[j].x > box.x0 && h[j].x < box.x1 && h[j].y > box.y0 && h[j].y < box.y1)) F.touch = true;
  });
  S.prevHands = seen;
  F.fidget = moves.length ? Math.max(...moves) : 0;
  if (F.touch && !S.touchOn) S.events.push({ t, type: 'touch' });
  S.touchOn = F.touch;
  S.frames.push(F);
  draw(fr, hr, box);
}

function draw(fr, hr, box) {
  const w = video.videoWidth, h = video.videoHeight;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  octx.clearRect(0, 0, w, h);
  const lw = Math.max(1.5, w / 500);
  const fc = '#f06bc4', hc = '#ffffff';
  for (const lm of fr.faceLandmarks || []) {
    for (const set of [FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, FaceLandmarker.FACE_LANDMARKS_LIPS, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS, FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS])
      drawer.drawConnectors(lm, set, { color: fc, lineWidth: lw });
  }
  for (const lm of hr.landmarks || []) {
    drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: hc, lineWidth: lw * 1.6 });
    drawer.drawLandmarks(lm, { color: '#1f5fbf', fillColor: hc, radius: lw * 1.5, lineWidth: lw * 0.6 });
  }
  if (box && S.touchOn) {
    octx.strokeStyle = '#ff5b4a'; octx.lineWidth = lw * 2; octx.setLineDash([lw * 4, lw * 3]);
    octx.strokeRect(box.x0 * w, box.y0 * h, (box.x1 - box.x0) * w, (box.y1 - box.y0) * h); octx.setLineDash([]);
  }
}

// ---- Audio -----------------------------------------------------------------
function pitchOf(buf, sr) {
  const n = buf.length, minL = Math.floor(sr / 400), maxL = Math.floor(sr / 70), m = n - maxL;
  let mu = 0; for (let i = 0; i < n; i++) mu += buf[i]; mu /= n;
  let e0 = 0; for (let i = 0; i < m; i++) e0 += (buf[i] - mu) ** 2;
  if (e0 <= 0) return 0;
  let best = 0, bl = 0; const r = new Float32Array(maxL + 2);
  for (let L = minL; L <= maxL + 1; L++) {
    let s = 0, eL = 0;
    for (let i = 0; i < m; i++) { const b = buf[i + L] - mu; s += (buf[i] - mu) * b; eL += b * b; }
    r[L] = s / Math.sqrt(e0 * eL || 1);
  }
  // first strong peak avoids octave errors
  const top = Math.max(...r.subarray(minL, maxL + 1));
  for (let L = minL + 1; L <= maxL; L++) if (r[L] > r[L - 1] && r[L] >= r[L + 1] && r[L] > top * 0.9) { best = r[L]; bl = L; break; }
  if (best < 0.55 || !bl) return 0;
  const a = r[bl - 1], b = r[bl], c = r[bl + 1], sh = (a - c) / (2 * (a - 2 * b + c) || 1);
  return sr / (bl + clamp(sh, -1, 1));
}
function sampleAudio(t) {
  if (!analyser) return;
  analyser.getFloatTimeDomainData(abuf);
  let s = 0; for (let i = 0; i < abuf.length; i++) s += abuf[i] * abuf[i];
  const rms = Math.sqrt(s / abuf.length);
  if (rms < S.noise * 2.5) S.noise += (rms - S.noise) * 0.02; else S.noise *= 1.0005;
  S.noise = clamp(S.noise, 0.0008, 0.05);
  const voiced = rms > Math.max(0.006, S.noise * 3);
  let pitch = 0, jit = null;
  if (voiced) {
    pitch = pitchOf(abuf, audioCtx.sampleRate);
    if (pitch && S.lastPitch && t - S.lastPitchT < 120) { const j = Math.abs(pitch - S.lastPitch) / S.lastPitch; if (j < 0.2) jit = j; }
    if (pitch) { S.lastPitch = pitch; S.lastPitchT = t; }
  }
  S.audio.push({ t, rms, voiced, pitch, jit });
}

// ---- Features and scoring ---------------------------------------------------
function slice(arr, a, b) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m].t < a) lo = m + 1; else hi = m; }
  const out = []; for (let i = lo; i < arr.length && arr[i].t <= b; i++) out.push(arr[i]);
  return out;
}
function feats(a, b) {
  const F = slice(S.frames, a, b), A = slice(S.audio, a, b), E = slice(S.events, a, b);
  const ff = F.filter(f => f.face), mins = Math.max((b - a) / 60000, 1 / 60);
  const faceMins = F.length ? mins * ff.length / F.length : 0;
  const pick = k => ff.map(f => f[k]).filter(v => v != null);
  const o = {};
  if (ff.length >= 5) {
    o.blink = E.filter(e => e.type === 'blink').length / faceMins;
    o.micro = E.filter(e => e.type === 'micro').length / faceMins;
    const g = pick('gaze'); o.gaze = g.length ? g.filter(v => v > 0.35).length / g.length : null;
    o.lip = mean(pick('lip')); o.brow = mean(pick('brow')); o.asym = mean(pick('asym')); o.head = mean(pick('head'));
  }
  if (F.length >= 5) { o.fidget = mean(F.map(f => f.fidget)); o.touch = F.filter(f => f.touch).length / F.length; }
  const P = A.filter(x => x.pitch).map(x => x.pitch);
  if (P.length >= 8) {
    const m = mean(P); o.pitch = m; o.pitchVar = sd(P) / m;
    const J = A.map(x => x.jit).filter(v => v != null); o.jitter = J.length >= 5 ? mean(J) : null;
    const R = A.filter(x => x.voiced).map(x => x.rms); o.loud = sd(R) / mean(R);
    let pauses = 0, spoke = false, silStart = null;
    for (const x of A) {
      if (x.voiced) { if (spoke && silStart != null) { const d = x.t - silStart; if (d >= 400 && d <= 3000) pauses++; } spoke = true; silStart = null; }
      else if (silStart == null) silStart = x.t;
    }
    o.pauses = pauses / mins;
  }
  return o;
}
function latency(a, b) {
  const A = slice(S.audio, a, b); let run = null;
  for (const x of A) {
    if (x.voiced) { run ??= x.t; if (x.t - run >= 150) return (run - a) / 1000; } else run = null;
  }
  return null;
}
function quality(a, b) {
  const F = slice(S.frames, a, b), A = slice(S.audio, a, b), out = [];
  if (F.length && F.filter(f => f.face).length / F.length < 0.6) out.push('The face was out of view for much of it.');
  if (A.filter(x => x.pitch).length < 15) out.push('Little speech was heard.');
  if (F.length && F.filter(f => f.hands).length / F.length < 0.2) out.push('The hands were mostly out of view.');
  return out;
}
function score(f, prevLat) {
  const base = S.base, cues = [], ch = { voice: [], face: [], hands: [] };
  for (const c of CUES) {
    const v = f[c.k]; if (v == null) continue;
    let z;
    if (c.k === 'latency') {
      const ref = prevLat && prevLat.length >= 2 ? prevLat.slice().sort((x, y) => x - y)[prevLat.length >> 1] : 1.2;
      z = (v - ref) / 0.6;
    } else {
      if (base.m[c.k] == null) continue;
      const spread = Math.max(base.s[c.k] ?? 0, c.floor);
      z = (v - base.m[c.k]) / spread;
    }
    const s = clamp(((c.two ? Math.abs(z) : z) - 0.5) / 2.5);
    cues.push({ ...c, v, z, s }); ch[c.ch].push(s);
  }
  const chs = {}; let tot = 0, wt = 0;
  for (const k in ch) { chs[k] = ch[k].length ? mean(ch[k]) : null; if (chs[k] != null) { tot += chs[k] * WEIGHT[k]; wt += WEIGHT[k]; } }
  // a few strongly deviating cues should lift the total even when the rest are calm
  const peak = cues.length ? mean(cues.map(c => c.s).sort((a, b) => b - a).slice(0, 3)) : 0;
  const total = wt ? clamp((tot / wt) * 0.6 + peak * 0.4) : 0;
  return { cues, ch: chs, total };
}
const verdict = x => x < 0.3 ? 'Matches the baseline' : x < 0.55 ? 'Elevated stress cues' : 'Strong stress cues';

// ---- Readout ---------------------------------------------------------------
function setScore(r) {
  $('score').textContent = r ? Math.round(r.total * 100) : '–';
  $('score').style.color = r && r.total >= 0.55 ? 'var(--red)' : '';
  $('verdict').textContent = r ? verdict(r.total) : (mode ? 'Record a baseline first' : 'Start a source');
  for (const k of ['voice', 'face', 'hands']) {
    const v = r?.ch[k];
    $('b-' + k).style.width = v == null ? '0' : (v * 100).toFixed(0) + '%';
    $('n-' + k).textContent = v == null ? '–' : Math.round(v * 100);
  }
  const byK = {}; (r?.cues || []).forEach(c => byK[c.k] = c);
  for (const c of CUES) {
    const el = $('c-' + c.k), x = byK[c.k];
    el.classList.toggle('hot', !!x && x.s > 0.5);
    el.querySelector('em').textContent = x ? `${c.unit(x.v)} · ${x.z >= 0 ? '+' : '−'}${Math.abs(x.z).toFixed(1)} sd` : '–';
  }
}

function esc(s) { return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
function renderLog() {
  const qs = S.segs.filter(s => s.kind === 'q');
  if (!qs.length) { $('log').innerHTML = '<p class="empty">Scored answers show up here, one card per question.</p>'; return; }
  $('log').innerHTML = qs.slice().reverse().map(s => {
    const r = s.result, n = Math.round(r.total * 100);
    const top = r.cues.filter(c => c.s > 0.15).sort((a, b) => b.s - a.s).slice(0, 4);
    const dur = ((s.t1 - s.t0) / 1000).toFixed(0);
    return `<article class="card">
      <div class="small">${s.label} · ${dur} s${s.latency != null ? ' · answered after ' + s.latency.toFixed(1) + ' s' : ''}</div>
      ${s.text ? `<div class="q">${esc(s.text)}</div>` : ''}
      <div class="n"><strong style="${n >= 55 ? 'color:var(--red)' : ''}">${n}</strong><span>${verdict(r.total)}</span></div>
      ${['voice', 'face', 'hands'].map(k => `<div class="bar"><span>${k[0].toUpperCase() + k.slice(1)}</span><i><b style="width:${((r.ch[k] ?? 0) * 100).toFixed(0)}%;background:${CH[k]}"></b></i><span>${r.ch[k] == null ? '–' : Math.round(r.ch[k] * 100)}</span></div>`).join('')}
      ${top.length ? `<ul>${top.map(c => `<li>${c.name}: ${c.unit(c.v)}, ${Math.abs(c.z).toFixed(1)} sd ${c.z >= 0 ? 'above' : 'below'} ${c.k === 'latency' ? 'the usual delay' : 'baseline'}</li>`).join('')}</ul>` : '<div class="small">No cue moved far from the baseline.</div>'}
      ${s.quality.length ? `<div class="warn">${s.quality.join(' ')}</div>` : ''}
    </article>`;
  }).join('');
}

// ---- Polygraph chart -------------------------------------------------------
let colors = {};
function readColors() {
  const probe = document.createElement('span'); document.body.appendChild(probe);
  for (const n of ['--ink', '--mute', '--grid', '--grid2', '--red', '--voice', '--face', '--hands', '--bg']) { probe.style.color = `var(${n})`; colors[n] = getComputedStyle(probe).color; }
  probe.remove();
}
readColors();
new MutationObserver(readColors).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', readColors);

const LANES = [
  { name: 'Voice pitch', col: '--voice' }, { name: 'Loudness', col: '--voice' },
  { name: 'Eyes and blinks', col: '--face' }, { name: 'Face tension', col: '--face' },
  { name: 'Hands', col: '--hands' }, { name: 'Stress index', col: '--red' },
];
function drawChart(now) {
  const dpr = devicePixelRatio || 1, W = chart.clientWidth, H = chart.clientHeight;
  if (chart.width !== Math.round(W * dpr) || chart.height !== Math.round(H * dpr)) { chart.width = Math.round(W * dpr); chart.height = Math.round(H * dpr); }
  const c = cctx; c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  const lh = H / LANES.length, a = now - CHART_MS, X = t => W - (now - t) / CHART_MS * W;
  // paper grid, one line per second
  c.strokeStyle = colors['--grid']; c.lineWidth = 1;
  const off = (now % 1000) / 1000 * (W / 30);
  for (let x = W - off; x > 0; x -= W / 30) { c.beginPath(); c.moveTo(x, 0); c.lineTo(x, H); c.stroke(); }
  // segments
  const segs = S.segs.concat(S.cur ? [{ ...S.cur, t1: now }] : []);
  for (const s of segs) {
    if (s.t1 < a) continue;
    const x0 = Math.max(0, X(s.t0)), x1 = X(s.t1);
    c.fillStyle = s.kind === 'base' ? 'rgba(128,128,128,.16)' : 'rgba(217,43,28,.12)';
    c.fillRect(x0, 0, x1 - x0, H);
    c.fillStyle = colors['--ink']; c.font = '600 13px "IBM Plex Sans",sans-serif'; c.fillText(s.label, Math.max(x0 + 4, 100), 5 * lh + 15);
  }
  c.font = '13px "IBM Plex Sans",sans-serif';
  LANES.forEach((L, i) => {
    c.strokeStyle = colors['--grid']; c.beginPath(); c.moveTo(0, (i + 1) * lh); c.lineTo(W, (i + 1) * lh); c.stroke();
    c.fillStyle = colors['--mute']; c.fillText(L.name, 6, i * lh + 15);
  });
  const lane = (i, pts, col, lw = 1.6) => {
    const top = i * lh + 18, h = lh - 22;
    c.strokeStyle = col; c.lineWidth = lw; c.beginPath(); let pen = false, lastT = 0;
    for (const [t, v] of pts) {
      if (v == null || t - lastT > 400) pen = false;
      const x = X(t), y = top + h - clamp(v) * h;
      if (v != null) { pen ? c.lineTo(x, y) : c.moveTo(x, y); pen = true; lastT = t; }
    }
    c.stroke();
  };
  const A = slice(S.audio, a, now), F = slice(S.frames, a, now), E = slice(S.events, a, now);
  lane(0, A.map(x => [x.t, x.pitch ? (x.pitch - 70) / 280 : null]), colors['--voice']);
  lane(1, A.map(x => [x.t, Math.sqrt(x.rms) * 2.2]), colors['--voice'], 1);
  lane(2, F.map(f => [f.t, f.gaze != null ? f.gaze * 1.4 : null]), colors['--face']);
  lane(3, F.map(f => [f.t, f.face ? (f.lip + f.brow + f.asym) * 1.6 : null]), colors['--face']);
  lane(4, F.map(f => [f.t, f.fidget / 2.5]), colors['--hands']);
  lane(5, S.trace.filter(p => p.t >= a).map(p => [p.t, p.total]), colors['--red'], 2.6);
  for (const e of E) {
    const x = X(e.t);
    if (e.type === 'blink') { c.fillStyle = colors['--face']; c.fillRect(x - 1, 3 * lh - 10, 2, 8); }
    if (e.type === 'micro') { c.fillStyle = colors['--face']; c.beginPath(); c.arc(x, 3 * lh + 22, 4, 0, 7); c.fill(); c.fillText(e.name, x + 6, 3 * lh + 27); }
    if (e.type === 'touch') { c.fillStyle = colors['--hands']; c.fillText('touches face', x + 4, 4 * lh + 30); c.fillRect(x - 1, 4 * lh + 18, 2, lh - 22); }
  }
}

// ---- Main loop -------------------------------------------------------------
function tick() {
  requestAnimationFrame(tick);
  if (!mode || !face) { drawChart(lastT); return; }
  const running = mode === 'live' ? video.readyState >= 2 : (!video.paused && !video.ended && video.readyState >= 2);
  const t = clock(), now = performance.now();
  if (t < lastT - 200) { const m = mode; begin(m); status('The video jumped back, so the analysis was cleared. Record a new baseline.'); }
  if (running) {
    if (now - lastVis >= 45 && t > lastT) { lastVis = now; analyse(t, now); }
    sampleAudio(t);
    lastT = t;
    if (S.cur?.kind === 'base') {
      const left = Math.ceil((BASE_MS - (t - S.cur.t0)) / 1000);
      status(`Recording baseline: ${left} s left. Answer easy, true questions in a normal voice.`);
      if (t - S.cur.t0 >= BASE_MS) finishBaseline();
    }
    if (S.base && now - lastLive > 250) {
      lastLive = now;
      const r = score(feats(t - LIVE_MS, t), null);
      S.trace.push({ t, total: r.total }); setScore(r);
    }
    if (S.frames.length > 40000) { S.frames.splice(0, 10000); }
    if (S.audio.length > 120000) { S.audio.splice(0, 30000); }
  }
  drawChart(lastT);
}
requestAnimationFrame(tick);
