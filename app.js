import { FaceLandmarker, HandLandmarker, PoseLandmarker, FilesetResolver, DrawingUtils } from './lib/vision_bundle.mjs';
import { CUES, SOURCES, CHANNELS, QUESTIONS, COURT } from './research.js';
import { AUS, EMOTIONS, makeSense, senseFrame, senseAudio } from './sense.js';
import { buildGeneral, judge, GEN_CUES } from './genmodel.js';
import { feats, latency, train, predict, crossCheck, deviation, chanceOf, slice, mean, sd, clamp, effect, evidenceWeight } from './model.js';

const $ = id => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), octx = overlay.getContext('2d');
const chart = $('chart'), cctx = chart.getContext('2d');
const LIVE_MS = 4000, CHART_MS = 30000, AFTER_MS = 2600;
const CH_COL = { voice: 'var(--voice)', face: 'var(--face)', hands: 'var(--hands)', body: 'var(--body)' };
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const srcNum = id => SOURCES.findIndex(s => s.id === id) + 1;

// ---- Static content ---------------------------------------------------------
$('cuetable').innerHTML = CUES.map(c => `<tr><td><b>${c.name}</b></td><td>${CHANNELS[c.ch]}</td><td>${c.how}</td><td>${c.res}${c.rl ? ' ' + c.rl : ''} <span class="small">[${c.src.concat(c.rl ? ['rlt'] : []).map(srcNum).join(', ')}]</span></td><td><span class="ev ${c.ev}">${c.ev === 'none' ? 'little' : c.ev}</span></td></tr>`).join('');
$('sources').innerHTML = SOURCES.map(s => `<li><a href="${s.url}">${s.short}</a>: ${s.title}</li>`).join('');
$('cues').innerHTML = CUES.map(c => `<div class="cue" id="c-${c.k}"><span class="d" style="background:${CH_COL[c.ch]}"></span><span>${c.name}</span><em>–</em></div>`).join('');
$('aus').innerHTML = AUS.map(([k, n]) => `<div class="au" title="${n}"><span>${k}</span><i><b id="au-${k}"></b></i><span id="av-${k}">0</span></div>`).join('');
$('aus').insertAdjacentHTML('afterend', '<div class="small" style="margin-top:6px">' + AUS.map(([k, n]) => k + ' ' + n.toLowerCase()).join(' · ') + '</div>');
$('emos').innerHTML = EMOTIONS.map(([n]) => `<div class="bar"><span>${n}</span><i><b id="em-${n}" style="background:var(--face)"></b></i><span id="ev-${n}">0</span></div>`).join('');

// ---- State --------------------------------------------------------------------
let face, hands, body, drawer, fileset;
let lastHead = 0, lastMedia = 0;
let mode = null, t0 = 0, lastT = 0, lastVis = 0, lastLive = 0, lastPanel = 0, visN = 0, lastPose = null;
let audioCtx, analyser, mediaSrc, micSrc, micStream, tbuf, fbuf;
let S;
function fresh() {
  S = { frames: [], audio: [], events: [], segs: [], trace: [], items: [], model: null, cv: null, cur: null, pending: [],
        sense: makeSense(), waiter: null, calib: null, lastBox: null, lastFrame: null, feedN: 0 };
  S.items = loadPerson(person());
}
fresh();
// analysis time: wall clock for the camera; for videos, time spent playing (keeps rising when you seek back)
let playClock = 0, lastTickNow = 0, isRunning = false;
const clock = () => mode === 'live' ? performance.now() - t0 : playClock;
const status = s => { $('status').textContent = s; };
const sleep = ms => new Promise(r => setTimeout(r, ms));

// ---- Models -------------------------------------------------------------------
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
async function loadModels() {
  let got = 0;
  const show = n => { got += n; $('load').textContent = (got / 1048576).toFixed(1) + ' MB of about 17 MB received'; };
  const [fb, hb, pb] = await Promise.all(['face_landmarker', 'hand_landmarker', 'pose_landmarker_lite'].map(n => fetchBytes(`models/${n}.task`, show)));
  $('load').textContent = 'Starting the tracking engine…';
  fileset = await FilesetResolver.forVisionTasks(new URL('lib/wasm', location.href).href);
  face = await makeTask(FaceLandmarker, { baseOptions: { modelAssetBuffer: fb }, runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
  hands = await makeTask(HandLandmarker, { baseOptions: { modelAssetBuffer: hb }, runningMode: 'VIDEO', numHands: 2 });
  body = await makeTask(PoseLandmarker, { baseOptions: { modelAssetBuffer: pb }, runningMode: 'VIDEO', numPoses: 1 });
  drawer = new DrawingUtils(octx);
  showMsg('<strong>Ready.</strong><br>Start the camera, or upload a video of someone talking.');
}
loadModels().catch(e => showMsg('<strong>The tracking models did not load.</strong><br><span class="small">' + esc(e.message || e) + '</span>'));
function showMsg(html) { const m = $('msg'); if (html) { m.innerHTML = html; m.hidden = false; } else m.hidden = true; }

// ---- Sources ------------------------------------------------------------------
function ensureAudio() {
  if (!audioCtx) {
    audioCtx = new AudioContext();
    analyser = audioCtx.createAnalyser(); analyser.fftSize = 2048; analyser.smoothingTimeConstant = 0;
    tbuf = new Float32Array(analyser.fftSize); fbuf = new Float32Array(analyser.frequencyBinCount);
  }
  audioCtx.resume();
}
function useVideoElementAudio() {
  ensureAudio(); stopMic(); stopCapture();
  if (!mediaSrc) { mediaSrc = audioCtx.createMediaElementSource(video); mediaSrc.connect(audioCtx.destination); }
  mediaSrc.connect(analyser);
  video.srcObject = null;
}
function stopMic() {
  if (micSrc) { micSrc.disconnect(); micSrc = null; }
  if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
}
function begin(m) {
  stopCalibration();
  mode = m; fresh(); t0 = performance.now(); lastT = 0; playClock = 0;
  $('stage').classList.toggle('mirror', m === 'live');
  $('ytbox').hidden = m !== 'yt'; $('stage').classList.remove('nocap'); video.style.opacity = m === 'yt' ? 0 : 1;
  if (m !== 'yt') stopCapture();
  clipUI();
  for (const id of ['ask', 'reset', 'save']) $(id).disabled = false;
  $('calib').disabled = m !== 'live';
  $('calnote').textContent = m === 'live' ? '' : 'Calibration needs the live camera. For a video, pick known-truth parts in step 3.';
  setAskIdle(); retrain(); renderAll(); renderData();
  status(m === 'live' ? 'Step 2: run the calibration.' : 'Pick the parts to check in step 3: at least 15 seconds of known truth, then the parts to check for lies.');
}

$('cam').addEventListener('click', async () => {
  if (!face) { status('The models are still loading.'); return; }
  ensureAudio();
  try {
    const st = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    stopMic(); stopCapture(); if (mediaSrc) try { mediaSrc.disconnect(analyser); } catch {}
    micStream = st; micSrc = audioCtx.createMediaStreamSource(st); micSrc.connect(analyser);
    video.removeAttribute('src'); video.removeAttribute('crossorigin'); video.controls = false; video.muted = true;
    video.srcObject = new MediaStream(st.getVideoTracks());
    await video.play();
    showMsg(null); begin('live');
  } catch (e) {
    showMsg('<strong>The camera or microphone is not available.</strong><br>Allow access in the browser, or upload a recorded video instead.');
    status('Camera blocked: ' + (e.name || 'error') + '.');
  }
});

$('file').addEventListener('change', async e => {
  const f = e.target.files[0]; if (!f) return;
  if (!face) { status('The models are still loading. Try again in a moment.'); e.target.value = ''; return; }
  useVideoElementAudio(); parts.length = 0;
  if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src);
  video.removeAttribute('crossorigin');
  video.src = URL.createObjectURL(f); video.muted = false; video.controls = true;
  showMsg(null); begin('file');
  try { await video.play(); } catch { status('Press play on the video.'); }
  e.target.value = '';
});

// ---- Answer recording -----------------------------------------------------------
function setAskIdle() { $('ask').textContent = 'Start answer'; $('ask').classList.remove('rec'); $('ask').classList.add('pri'); $('tag').hidden = true; }

function startSeg(kind, text, label) {
  const n = S.segs.filter(s => s.kind === kind).length + 1;
  S.cur = { kind, text, label: label || ({ truth: 'T', lie: 'L', test: 'Q' }[kind] + n), t0: clock() };
  $('tag').textContent = { truth: 'Known truth', lie: 'Known lie', test: 'Answer' }[kind] + ' ' + n; $('tag').hidden = false;
  return S.cur;
}
function endSeg() {
  const s = S.cur; if (!s) return null;
  s.t1 = clock(); S.cur = null; $('tag').hidden = true;
  s.latency = s.clip ? null : latency(S, s.t0, s.t1);
  S.segs.push(s); S.pending.push(s);
  return s;
}
// resolves once the speaker has talked and then gone quiet, or after a time limit
function waitForAnswerEnd(seg, maxMs = 8000) {
  return new Promise(resolve => { S.waiter = { seg, resolve, maxMs }; });
}
function checkWaiter(t) {
  const w = S.waiter; if (!w) return;
  const A = slice(S.audio, w.seg.t0, t), spoke = A.filter(x => x.voiced).length * 16 > 300;
  const lastV = [...A].reverse().find(x => x.voiced)?.t ?? w.seg.t0;
  if ((spoke && t - lastV > 1100) || t - w.seg.t0 > w.maxMs || (!spoke && t - w.seg.t0 > 6500)) { S.waiter = null; w.resolve(); }
}

$('ask').addEventListener('click', async () => {
  if (S.calib) return;
  if (S.cur) { finishManual(); return; }
  if (S.clipRun) return;
  if (mode === 'yt' && !(await connectCapture())) return;
  const kind = $('kind').value;
  const s = startSeg(kind, $('qtext').value.trim());
  $('ask').textContent = 'Finish answer'; $('ask').classList.replace('pri', 'rec');
  status('Recording the answer…');
  if (mode === 'file' && video.paused) video.play();
  if ($('auto').checked) { await waitForAnswerEnd(s, 20000); if (S.cur === s) finishManual(); }
});
function finishManual() {
  S.waiter = null;
  const s = endSeg(); setAskIdle(); $('qtext').value = '';
  if (s) status(`${s.label} recorded. Scoring once 2.5 more seconds have passed, to catch blinks after the answer.`);
}

// once the after-answer window has passed, turn a segment into a known item or a scored answer
function processPending(t) {
  for (const s of S.pending.slice()) {
    if (t < s.t1 + AFTER_MS) continue;
    S.pending.splice(S.pending.indexOf(s), 1);
    s.f = feats(S, s.t0, s.t1, s);
    s.quality = quality(s.t0, s.t1);
    if (s.kind === 'test') scoreAnswer(s);
    else if (!s.noSpeech && !s.bad) { addItem({ kind: s.kind, f: s.f, src: s.cal ? 'calibration' : s.clip ? 'video' : 'manual', text: s.text || s.label, when: Date.now() }); retrain(); }
    renderAll();
  }
}
function quality(a, b) {
  const F = slice(S.frames, a, b), A = slice(S.audio, a, b), out = [];
  if (F.length && F.filter(f => f.face).length / F.length < 0.6) out.push('Face out of view for much of it.');
  if (A.filter(x => x.pitch).length < 8) out.push('Little speech heard.');
  return out;
}
function retrain() {
  const T = S.items.filter(i => i.kind === 'truth').length, L = S.items.filter(i => i.kind === 'lie').length;
  // cross-check only the latest 150 answers, to stay quick
  if (T >= 3 && L >= 3) { S.model = train(S.items); S.cv = crossCheck(S.items.slice(-150)); }
  else { S.model = null; S.cv = null; }
  for (const s of S.segs) if (s.kind === 'test' && s.f) scoreAnswer(s);
}
function rate(f) {
  const truths = S.items.filter(i => i.kind === 'truth').map(i => i.f);
  if (S.model?.used.length) return { r: predict(S.model, f), how: 'model' };
  if (truths.length >= 3) return { r: deviation(truths, f), how: 'dev' };
  return { r: null, how: null };
}
function scoreAnswer(s) {
  ({ r: s.r, how: s.how } = rate(s.f));
  s.chunks = null;
  if (s.clip && s.r && s.t1 - s.t0 > 7000) {
    s.chunks = [];
    for (let a = s.t0; a + 3000 <= s.t1; a += 5000) s.chunks.push({ m: s.m0 + (a - s.t0) / 1000, p: rate(feats(S, a, Math.min(s.t1, a + 5000))).r?.p ?? 0 });
  }
}

// ---- Guided calibration ------------------------------------------------------------
function buildPlan() {
  const qs = QUESTIONS.slice().sort(() => Math.random() - 0.5).slice(0, 12);
  for (;;) {
    const kinds = ['truth', 'truth', 'truth', 'truth', 'truth', 'truth', 'lie', 'lie', 'lie', 'lie', 'lie', 'lie'].sort(() => Math.random() - 0.5);
    if (!kinds.some((k, i) => i >= 2 && k === kinds[i - 1] && k === kinds[i - 2]) && kinds[0] === 'truth') return qs.map((q, i) => ({ q: q[0], ans: q[1], kind: kinds[i] }));
  }
}
function prompt(kind, q, say) {
  $('prompt').hidden = !kind && !q;
  $('pk').textContent = kind || ''; $('pk').hidden = !kind; $('pk').classList.toggle('lie', /lie/i.test(kind || ''));
  $('pq').textContent = q || ''; $('ps').textContent = say || '';
}
function speak(text) {
  return new Promise(res => {
    if (!$('speak').checked || !('speechSynthesis' in window)) return res();
    const u = new SpeechSynthesisUtterance(text); u.rate = 1.05;
    let done = false; const fin = () => { if (!done) { done = true; setTimeout(res, 250); } };
    u.onend = fin; u.onerror = fin; setTimeout(fin, 5000);
    speechSynthesis.cancel(); speechSynthesis.speak(u);
  });
}
function stopCalibration() {
  if (!S?.calib) return;
  S.calib.stop = true; S.waiter?.resolve(); S.waiter = null; window.speechSynthesis?.cancel();
}
$('stopcal').addEventListener('click', stopCalibration);
$('calib').addEventListener('click', async () => {
  if (S.calib || S.cur || mode !== 'live') return;
  const cal = S.calib = { stop: false };
  $('calib').disabled = true; $('stopcal').hidden = false; $('ask').disabled = true;
  try {
    prompt('Get ready', 'Look at the camera, sit still and stay quiet', 'Measuring your resting face and the room noise');
    const r0 = clock(); await sleep(6000); if (cal.stop) throw 0;
    const F = slice(S.frames, r0 + 1000, clock()).filter(f => f.yaw != null);
    if (F.length > 10) {
      const med = a => a.slice().sort((x, y) => x - y)[a.length >> 1];
      S.sense.neutral = { yaw: med(F.map(f => f.yaw)), pitch: med(F.map(f => f.pitch)) };
      const sw = slice(S.frames, r0, clock()).filter(f => f.sw).map(f => f.sw); if (sw.length > 10) S.sense.neutralSw = med(sw);
    }
    const plan = buildPlan(); let redo = 0;
    for (let i = 0; i < plan.length; i++) {
      const p = plan[i], say = p.kind === 'lie' ? (p.ans === 'Yes' ? 'No' : 'Yes') : p.ans;
      const label = p.kind === 'lie' ? 'Lie on purpose' : 'Tell the truth';
      prompt(`${label} · ${i + 1} of ${plan.length}`, p.q, `Say "${say}" ${p.kind === 'lie' ? 'and make it convincing' : ''}. Look at the screen.`);
      status(`Calibration question ${i + 1} of ${plan.length}.`);
      await speak(p.q); if (cal.stop) throw 0;
      const s = startSeg(p.kind, p.q + ` (said "${say}")`); s.cal = true;
      await waitForAnswerEnd(s); if (cal.stop) throw 0;
      const done = endSeg();
      if (!slice(S.audio, done.t0, done.t1).some(x => x.pitch)) done.noSpeech = true;
      const fr2 = slice(S.frames, done.t0, done.t1), camShare = fr2.length ? fr2.filter(f => f.cam).length / fr2.length : 0;
      const faceShare = fr2.length ? fr2.filter(f => f.face).length / fr2.length : 0;
      done.bad = done.noSpeech || camShare > 0.25 || faceShare < 0.6;
      let why = done.noSpeech ? 'No answer heard' : camShare > 0.25 ? 'The camera moved' : faceShare < 0.6 ? 'Your face was out of view' : '';
      if (done.bad && redo < 4) {
        redo++;
        const used = new Set(plan.map(x => x.q)), spare = QUESTIONS.filter(q => !used.has(q[0]));
        const q = spare[(Math.random() * spare.length) | 0];
        plan.push({ q: q[0], ans: q[1], kind: p.kind });
        why += ', so that one is skipped and another question is added';
      }
      prompt(why || 'Got it', 'Next question coming…', done.bad ? 'Keep the computer still and look at the screen' : '');
      await sleep(AFTER_MS + 300); if (cal.stop) throw 0;
    }
    prompt('Calibration done', 'Building your truth and lie patterns', '');
    await sleep(400);
    processPending(clock() + AFTER_MS);
    const acc = S.cv ? `${S.cv.right} of ${S.cv.n}` : 'not enough answers';
    status(`Calibration done. On your known answers the model was right ${acc}. See "Your lie signature" below, then ask real questions.`);
    setTimeout(() => prompt(), 2500);
    $('sigsec').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  } catch {
    if (S.cur) { S.cur = null; $('tag').hidden = true; }
    prompt(); status('Calibration stopped.');
  }
  S.calib = null; $('calib').disabled = mode !== 'live'; $('stopcal').hidden = true; $('ask').disabled = false;
});

$('reset').addEventListener('click', () => { if (mode) begin(mode); prompt(); });
$('save').addEventListener('click', () => {
  const out = {
    when: new Date().toString(),
    model: S.model && { used: S.model.used.map(c => ({ cue: c.name, truthMean: c.mT, lieMean: c.mL, d: c.d })), crossCheck: S.cv && { right: S.cv.right, of: S.cv.n } },
    answers: S.segs.map(s => ({ label: s.label, kind: s.kind, text: s.text, seconds: (s.t1 - s.t0) / 1000, latency: s.latency, lieMatch: s.r?.p, features: s.f })),
  };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' }));
  a.download = 'lie-detector-results.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
});

// ---- Rendering ---------------------------------------------------------------------
const verdict = (p, how) => how === 'dev'
  ? (p < 0.3 ? 'Like your truthful answers' : p < 0.55 ? 'Somewhat different' : 'Very different from your truths')
  : (p < 0.35 ? 'Closer to your truth pattern' : p <= 0.65 ? 'Unclear' : 'Closer to your lie pattern');

function setLive(r, how) {
  $('scorelabel').textContent = how === 'dev' ? 'Difference from your known truths, last 4 seconds' : 'Lie-pattern match, last 4 seconds';
  $('score').style.opacity = 1;
  $('score').textContent = r ? Math.round(r.p * 100) + (how === 'model' ? '%' : '') : '–';
  $('score').style.color = r && r.p > 0.65 ? 'var(--red)' : '';
  $('verdict').textContent = r ? verdict(r.p, how) : (mode ? 'Calibrate first' : 'Start a source');
  const byCh = { voice: [], face: [], hands: [], body: [] };
  for (const c of r?.parts || []) byCh[c.ch].push(how === 'model' ? clamp(c.z / 2 * 0.5 + 0.5) : c.s);
  for (const k in byCh) {
    const v = byCh[k].length ? mean(byCh[k]) : null;
    $('b-' + k).style.width = v == null ? '0' : (v * 100).toFixed(0) + '%';
    $('n-' + k).textContent = v == null ? '–' : Math.round(v * 100);
  }
}
function setCueList(f, r) {
  const used = new Set((S.model?.used || []).map(c => c.k));
  const parts = Object.fromEntries((r?.parts || []).map(p => [p.k, p]));
  for (const c of CUES) {
    const el = $('c-' + c.k), v = f?.[c.k], p = parts[c.k];
    el.classList.toggle('used', used.has(c.k));
    el.classList.toggle('hot', !!p && (p.s > 0.5 || p.z > 1));
    el.querySelector('em').textContent = v == null ? '–' : c.unit(v);
  }
}
function renderModelNote() {
  const m = S.model, T = S.items.filter(i => i.kind === 'truth').length, L = S.items.filter(i => i.kind === 'lie').length;
  $('modelnote').textContent = m
    ? (m.used.length ? `Model from ${T} truths and ${L} lies, using ${m.used.length} cues. Right on ${S.cv.right} of ${S.cv.n} known answers.` : `${T} truths and ${L} lies saved, but no cue tells them apart clearly yet.`)
    : T >= 3 ? `${T} known truths, ${L} known lies. Add ${Math.max(0, 3 - L)} more known lies for a truth/lie model.`
    : `${T} known truths, ${L} known lies so far. Calibrate, or mark known answers.`;
}
function renderSig() {
  const m = S.model;
  if (!m) { $('sig').innerHTML = '<p class="empty">After calibration, this shows how your lies differed from your truths, and how often the model could tell them apart.</p>'; return; }
  if (!m.used.length) { $('sig').innerHTML = `<p>None of the ${m.cues.length} cues separated this person's ${m.nT} truths from their ${m.nL} lies clearly enough to rely on. Scores fall back to "how different from the truths". More known answers, steady light and a still camera help. The full table is under "Your data" below.</p>`; return; }
  const cv = S.cv, chance = chanceOf(cv.right, cv.n);
  const good = cv.n && cv.right / cv.n >= 0.75 && chance < 0.1;
  const dots = S.items.slice(-150).map((it, i) => { const r = cv.res[i]; const col = !r ? 'var(--mute)' : r.ok ? 'var(--ink)' : 'var(--red)'; return `<i style="background:${col}" title="${esc(it.text || '')}">${it.kind === 'lie' ? 'L' : 'T'}</i>`; }).join('');
  const rows = m.cues.slice().sort((a, b) => Math.abs(b.dShr) - Math.abs(a.dShr)).slice(0, 12).map(c => {
    const w = clamp(Math.abs(c.dShr) / 2.5) * 50, left = c.dShr >= 0 ? 50 : 50 - w;
    const dir = c.dShr >= 0 ? 'more when lying' : 'less when lying';
    return `<div class="sigrow"><span>${c.name}</span><span class="axis"><b style="left:${left}%;width:${w}%;background:${c.dShr >= 0 ? 'var(--red)' : CH_COL[c.ch]}"></b></span><span class="small">${Math.abs(c.dShr) < 0.35 ? 'no change' : dir}</span></div>`;
  }).join('');
  $('sig').innerHTML = `<div class="sig">
    <div>
      <div class="small">Right on your known answers, each one left out and predicted</div>
      <div class="acc" style="${good ? '' : 'color:var(--red)'}">${cv.right} of ${cv.n}</div>
      <div class="dots">${dots}</div>
      <p class="small">T = truth, L = lie. Dark = predicted right, red = wrong. Guessing would get ${cv.right} or more right ${(chance * 100).toFixed(0)}% of the time.</p>
      <p>${good ? 'Your practice lies looked clearly different from your truths. Scores on new answers are worth looking at, though real lies may look different from practice ones.' : 'Your truths and lies did not separate well. Treat scores on new answers as noise. Try again with clearer light, hands in view, and run more known questions.'}</p>
    </div>
    <div>
      <div class="small" style="margin-bottom:6px">How your lies differed from your truths (bar length = effect size, centre line = no difference)</div>
      ${rows}
      <p class="small">${m.used.length} cues with a clear difference are used for scoring: ${m.used.map(c => c.name.toLowerCase()).join(', ') || 'none'}.</p>
    </div></div>`;
}
function renderLog() {
  const qs = S.segs.filter(s => s.f && (s.kind === 'test' || (!s.cal && !s.clip)));
  if (!qs.length) { $('log').innerHTML = '<p class="empty">Scored answers show up here, one card per question.</p>'; return; }
  $('log').innerHTML = qs.slice().reverse().map(s => {
    const r = s.r, n = r ? Math.round(r.p * 100) : null;
    const top = (r?.parts || []).filter(c => s.how === 'model' ? Math.abs(c.z) > 0.3 : c.s > 0.15).slice(0, 4);
    const kindNote = s.kind === 'test' ? '' : ` · marked as known ${s.kind}`;
    return `<article class="card">
      <div class="small">${s.label} · ${s.m0 != null ? fmt(s.m0) + '–' + fmt(s.m1) + ' in the video · ' : ''}${((s.t1 - s.t0) / 1000).toFixed(0)} s${s.latency != null ? ' · answered after ' + s.latency.toFixed(1) + ' s' : ''}${kindNote}</div>
      ${s.text ? `<div class="q">${esc(s.text)}</div>` : ''}
      ${r ? `<div class="n"><strong style="${r.p > 0.65 ? 'color:var(--red)' : ''}">${n}${s.how === 'model' ? '%' : ''}</strong><span>${verdict(r.p, s.how)}</span></div>
      <div class="small">${s.how === 'model' ? 'Match with your lie pattern' : (S.items.some(i => i.kind === 'lie') ? 'Difference from your known truths (no cue told your truths and lies apart yet)' : 'Difference from your known truths (no known lies yet)')}</div>` : '<div class="small">Needs at least 3 known truths before it can be scored.</div>'}
      ${top.length ? `<ul>${top.map(c => `<li>${c.name}: ${c.unit(c.x)}${s.how === 'model' ? (c.z > 0 ? ', like your lies' : ', like your truths') : `, ${Math.abs(c.z).toFixed(1)} sd ${c.z >= 0 ? 'above' : 'below'} your truths`}</li>`).join('')}</ul>` : ''}
      ${s.chunks?.length > 1 ? `<div class="small">Every 5 seconds</div><div class="strip">${s.chunks.map(c => `<i title="${fmt(c.m)}: ${Math.round(c.p * 100)}" style="height:${Math.max(4, c.p * 100)}%;${c.p > 0.65 ? 'background:var(--red)' : ''}"></i>`).join('')}</div><div class="small strip-l"><span>${fmt(s.m0)}</span><span>${fmt(s.m1)}</span></div>` : ''}
      ${s.quality?.length ? `<div class="warn">${s.quality.join(' ')}</div>` : ''}
    </article>`;
  }).join('');
}
function renderAll() { renderModelNote(); renderSig(); renderLog(); if (!S.model && !S.items.length) setLive(null); }

let flashTimer = 0;
function pushFeed(e) {
  const names = { micro: `Micro-expression: ${e.name} (${Math.round(e.dur)} ms)`, touch: `Touches ${e.name === 'mouth' ? 'mouth' : e.name}`, shrug: 'Shoulder shrug', shift: 'Posture shift' };
  if (!names[e.type]) return;
  const ts = ((e.t / 1000) | 0), mm = (ts / 60) | 0, ss = String(ts % 60).padStart(2, '0');
  const feed = $('feed'); if (!S.feedN++) feed.innerHTML = '';
  feed.insertAdjacentHTML('afterbegin', `<li><span>${mm}:${ss}</span>${esc(names[e.type])}</li>`);
  while (feed.children.length > 40) feed.lastChild.remove();
  if (e.type === 'micro') { $('flash').textContent = `${e.name} · ${Math.round(e.dur)} ms`; $('flash').hidden = false; clearTimeout(flashTimer); flashTimer = setTimeout(() => $('flash').hidden = true, 1500); }
}
function renderFacePanel() {
  const f = S.lastFrame;
  if (!f?.face) return;
  AUS.forEach(([k], i) => { const v = f.au[i]; $('au-' + k).style.width = (v * 100).toFixed(0) + '%'; $('av-' + k).textContent = Math.round(v * 100); });
  for (const [n] of EMOTIONS) { const v = clamp(f.emo[n] * 2.5); $('em-' + n).style.width = (v * 100).toFixed(0) + '%'; $('ev-' + n).textContent = Math.round(v * 100); }
  if (f.yaw != null) $('headpose').textContent = `turn ${f.yaw.toFixed(0)}°, nod ${f.pitch.toFixed(0)}°, tilt ${f.roll.toFixed(0)}°`;
}

// ---- Overlay -----------------------------------------------------------------------
const FACE_SETS = ['FACE_LANDMARKS_FACE_OVAL', 'FACE_LANDMARKS_LIPS', 'FACE_LANDMARKS_LEFT_EYE', 'FACE_LANDMARKS_RIGHT_EYE', 'FACE_LANDMARKS_LEFT_EYEBROW', 'FACE_LANDMARKS_RIGHT_EYEBROW', 'FACE_LANDMARKS_LEFT_IRIS', 'FACE_LANDMARKS_RIGHT_IRIS'];
const UPPER = PoseLandmarker.POSE_CONNECTIONS.filter(c => c.start >= 11 && c.end >= 11 && c.start <= 24 && c.end <= 24 && !(c.start >= 17 && c.start <= 22) && !(c.end >= 17 && c.end <= 22));
function draw(fr, hr, pr, boxes) {
  const w = video.videoWidth, h = video.videoHeight;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  octx.clearRect(0, 0, w, h);
  const mesh = $('mesh').value; if (mesh === 'off' || (mode === 'yt' && !capRestricted)) return;
  const lw = Math.max(1.5, w / 520);
  const pl = pr?.landmarks?.[0];
  if (pl) drawer.drawConnectors(pl, UPPER, { color: 'rgba(224,168,58,.9)', lineWidth: lw * 2 });
  for (const lm of fr.faceLandmarks || []) {
    if (mesh === 'full') drawer.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, { color: 'rgba(240,107,196,.35)', lineWidth: 1 });
    for (const set of FACE_SETS) drawer.drawConnectors(lm, FaceLandmarker[set], { color: '#f06bc4', lineWidth: lw });
  }
  for (const lm of hr.landmarks || []) {
    drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: '#ffffff', lineWidth: lw * 1.6 });
    drawer.drawLandmarks(lm, { color: '#1f5fbf', fillColor: '#ffffff', radius: lw * 1.4, lineWidth: lw * 0.6 });
  }
  if (S.sense.touch && boxes.box) {
    const b = S.sense.touch === 'mouth' ? boxes.mouthBox : boxes.box;
    octx.strokeStyle = '#ff5b4a'; octx.lineWidth = lw * 2; octx.setLineDash([lw * 4, lw * 3]);
    octx.strokeRect(b.x0 * w, b.y0 * h, (b.x1 - b.x0) * w, (b.y1 - b.y0) * h); octx.setLineDash([]);
  }
}

// ---- Chart ---------------------------------------------------------------------------
let colors = {};
function readColors() {
  const probe = document.createElement('span'); document.body.appendChild(probe);
  for (const n of ['--ink', '--mute', '--grid', '--red', '--voice', '--face', '--hands', '--body']) { probe.style.color = `var(${n})`; colors[n] = getComputedStyle(probe).color; }
  probe.remove();
}
readColors();
new MutationObserver(readColors).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', readColors);
const LANES = ['Voice pitch', 'Loudness', 'Eyes: gaze and blinks', 'Face: tension and leaked emotion', 'Hands', 'Body', 'Lie-pattern match'];
function drawChart(now) {
  const dpr = devicePixelRatio || 1, W = chart.clientWidth, H = chart.clientHeight;
  if (chart.width !== Math.round(W * dpr) || chart.height !== Math.round(H * dpr)) { chart.width = Math.round(W * dpr); chart.height = Math.round(H * dpr); }
  const c = cctx; c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  const lh = H / LANES.length, a = now - CHART_MS, X = t => W - (now - t) / CHART_MS * W;
  c.strokeStyle = colors['--grid']; c.lineWidth = 1;
  const off = (now % 1000) / 1000 * (W / 30);
  for (let x = W - off; x > 0; x -= W / 30) { c.beginPath(); c.moveTo(x, 0); c.lineTo(x, H); c.stroke(); }
  const segs = S.segs.concat(S.cur ? [{ ...S.cur, t1: now }] : []);
  c.font = '600 13px "IBM Plex Sans",sans-serif';
  for (const s of segs) {
    if (s.t1 < a) continue;
    const x0 = Math.max(0, X(s.t0)), x1 = X(s.t1);
    c.fillStyle = s.kind === 'truth' ? 'rgba(128,128,128,.18)' : s.kind === 'lie' ? 'rgba(217,43,28,.15)' : 'rgba(31,95,191,.14)';
    c.fillRect(x0, 0, x1 - x0, H);
    c.fillStyle = colors['--ink']; c.fillText(s.label, Math.max(x0 + 4, 4), 6 * lh + 30);
  }
  c.font = '13px "IBM Plex Sans",sans-serif';
  LANES.forEach((L, i) => {
    c.strokeStyle = colors['--grid']; c.beginPath(); c.moveTo(0, (i + 1) * lh); c.lineTo(W, (i + 1) * lh); c.stroke();
    c.fillStyle = colors['--mute']; c.fillText(L, 6, i * lh + 15);
  });
  const lane = (i, pts, col, lw = 1.6) => {
    const top = i * lh + 18, h = lh - 22;
    c.strokeStyle = col; c.lineWidth = lw; c.beginPath(); let pen = false, lt = 0;
    for (const [t, v] of pts) {
      if (v == null || t - lt > 400) pen = false;
      if (v != null) { const x = X(t), y = top + h - clamp(v) * h; pen ? c.lineTo(x, y) : c.moveTo(x, y); pen = true; lt = t; }
    }
    c.stroke();
  };
  const A = slice(S.audio, a, now), F = slice(S.frames, a, now), E = slice(S.events, a, now);
  lane(0, A.map(x => [x.t, x.pitch ? (x.pitch - 70) / 280 : null]), colors['--voice']);
  lane(1, A.map(x => [x.t, (x.db + 60) / 50]), colors['--voice'], 1);
  lane(2, F.map(f => [f.t, f.gaze != null ? f.gaze * 1.4 : null]), colors['--face']);
  lane(3, F.map(f => [f.t, f.face ? (f.lipPress + f.browLower + f.chin) * 1.5 : null]), colors['--face'], 1);
  lane(3, F.map(f => [f.t, f.face ? f.negLeak * 3 : null]), colors['--red'], 1.4);
  lane(4, F.map(f => [f.t, f.fidget / 2.5]), colors['--hands']);
  lane(5, F.map(f => [f.t, f.body ? (f.bodyMove ?? 0) / 1.5 : null]), colors['--body']);
  lane(6, S.trace.filter(p => p.t >= a).map(p => [p.t, p.p]), colors['--red'], 2.6);
  for (const e of E) {
    const x = X(e.t);
    if (e.type === 'blink') { c.fillStyle = colors['--face']; c.fillRect(x - 1, 3 * lh - 9, 2, 7); }
    else if (e.type === 'micro') { c.fillStyle = colors['--red']; c.beginPath(); c.arc(x, 3 * lh + 24, 4, 0, 7); c.fill(); c.fillText(e.name, x + 6, 3 * lh + 29); }
    else if (e.type === 'touch') { c.fillStyle = colors['--hands']; c.fillRect(x - 1, 4 * lh + 18, 2, lh - 22); c.fillText(e.name, x + 4, 4 * lh + 30); }
    else if (e.type === 'shrug' || e.type === 'shift') { c.fillStyle = colors['--body']; c.fillRect(x - 1, 5 * lh + 18, 2, lh - 22); c.fillText(e.type, x + 4, 5 * lh + 30); }
    else if (e.type === 'syl') { c.fillStyle = colors['--voice']; c.fillRect(x - 0.5, 2 * lh - 6, 1, 4); }
  }
}

// ---- Main loop -----------------------------------------------------------------------
function autoNeutral() {
  const sn = S.sense; if (sn.neutral && sn.neutralSw) return;
  const F = S.frames.slice(-60);
  if (F.length < 60) return;
  const med = a => a.slice().sort((x, y) => x - y)[a.length >> 1];
  const y = F.filter(f => f.yaw != null); if (!sn.neutral && y.length > 40) sn.neutral = { yaw: med(y.map(f => f.yaw)), pitch: med(y.map(f => f.pitch)) };
  const w = F.filter(f => f.sw).map(f => f.sw); if (!sn.neutralSw && w.length > 40) sn.neutralSw = med(w);
}
function tick() {
  requestAnimationFrame(tick);
  if (!mode || !face) { drawChart(lastT); return; }
  const now = performance.now();
  const running = mode === 'live' ? video.readyState >= 2
    : mode === 'yt' ? !!capStream && ytPlaying() && video.readyState >= 2
    : (!video.paused && !video.ended && video.readyState >= 2);
  if (running && mode !== 'live') {
    // follow the video's own time while it plays normally; after a seek, just step forward
    const m = mediaTime(), d = m - lastMedia;
    playClock += d > 0 && d < 1 ? d * 1000 : Math.min(100, now - lastTickNow);
    lastMedia = m;
  } else if (mode !== 'live') lastMedia = mediaTime();
  lastTickNow = now; isRunning = running;
  const t = clock();
  if (mode !== 'live' && now - lastHead > 250) { lastHead = now; drawPlayhead(); }
  if (running) {
    analyser.getFloatTimeDomainData(tbuf); analyser.getFloatFrequencyData(fbuf);
    const evs = [];
    S.audio.push(senseAudio(S.sense, t, tbuf, fbuf, audioCtx.sampleRate, evs));
    if (now - lastVis >= 45 && t > lastT) {
      lastVis = now; visN++;
      const fr = face.detectForVideo(video, now), hr = hands.detectForVideo(video, now);
      if (visN % 2 === 0) lastPose = body.detectForVideo(video, now);
      if (cameraMoved(S.lastBoxes, fr, hr, lastPose)) S.camUntil = t + 500;
      const cam = t < (S.camUntil || 0);
      const { F, box, mouthBox } = senseFrame(S.sense, t, fr, hr, visN % 2 === 0 ? lastPose : null, evs, cam);
      S.lastBoxes = { box };
      $('cammove').hidden = !cam;
      S.frames.push(F); S.lastFrame = F;
      draw(fr, hr, lastPose, { box, mouthBox });
      autoNeutral();
    }
    evs.sort((x, y) => x.t - y.t);
    for (const e of evs) { S.events.push(e); pushFeed(e); }
    lastT = t;
    checkWaiter(t);
    processPending(t);
    if (now - lastLive > 300) {
      lastLive = now;
      const f = feats(S, t - LIVE_MS, t);
      const truths = S.items.filter(i => i.kind === 'truth').map(i => i.f);
      let r = null, how = null;
      if (S.model?.used.length) { r = predict(S.model, f); how = 'model'; }
      else if (truths.length >= 3) { r = deviation(truths, f); how = 'dev'; }
      // the model learned from spoken answers, so only score while someone is talking
      const talking = t - S.sense.lastVoiced < 1500;
      if (r && talking) { S.trace.push({ t, p: r.p }); setLive(r, how); }
      else if (r) { $('verdict').textContent = 'Waiting for speech'; $('score').style.opacity = 0.35; }
      setCueList(f, talking ? r : null);
    }
    if (now - lastPanel > 120) { lastPanel = now; renderFacePanel(); }
    if (S.frames.length > 60000) S.frames.splice(0, 15000);
    if (S.audio.length > 200000) S.audio.splice(0, 50000);
    if (S.events.length > 40000) S.events.splice(0, 10000);
  }
  drawChart(lastT);
}
requestAnimationFrame(tick);


// ---- Video links, YouTube and picking parts ---------------------------------------------
let ytPlayer = null, ytReady = null, capStream = null, capSrc = null, capRestricted = false;
const parts = [];
const KIND_NAME = { truth: 'Known truth', lie: 'Known lie', test: 'Check for lies' };
const KIND_COL = { truth: 'var(--mute)', lie: 'var(--red)', test: 'var(--voice)' };

function fmt(sec) {
  sec = Math.max(0, Math.round(sec));
  const h = (sec / 3600) | 0, m = ((sec % 3600) / 60) | 0, s2 = String(sec % 60).padStart(2, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${s2}` : `${m}:${s2}`;
}
function parseTime(str) {
  str = String(str).trim(); if (!str) return null;
  const hms = str.match(/^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?$/i);
  if (hms && (hms[1] || hms[2] || hms[3])) return (+hms[1] || 0) * 3600 + (+hms[2] || 0) * 60 + (+hms[3] || 0);
  const p = str.split(':').map(Number); if (p.some(isNaN) || p.length > 3) return null;
  return p.reduce((a, x) => a * 60 + x, 0);
}
function youtubeId(url) {
  try {
    const u = new URL(url.trim());
    const host = u.hostname.replace(/^www\.|^m\.|^music\./, '');
    let id = null;
    if (host === 'youtu.be') id = u.pathname.slice(1).split('/')[0];
    else if (host === 'youtube.com' || host === 'youtube-nocookie.com') {
      id = u.searchParams.get('v') || (u.pathname.match(/^\/(?:embed|shorts|live|v)\/([^/?#]+)/) || [])[1];
    }
    if (!id || !/^[\w-]{6,20}$/.test(id)) return null;
    return { id, start: parseTime(u.searchParams.get('t') || u.searchParams.get('start') || '') || 0 };
  } catch { return null; }
}
const mediaTime = () => mode === 'yt' ? (ytPlayer?.getCurrentTime?.() ?? 0) : video.currentTime;
const mediaDuration = () => mode === 'yt' ? (ytPlayer?.getDuration?.() || 0) : (isFinite(video.duration) ? video.duration : 0);
const ytPlaying = () => ytPlayer?.getPlayerState?.() === 1;
function seekMedia(sec) { if (mode === 'yt') ytPlayer.seekTo(sec, true); else video.currentTime = sec; }
function playMedia() { if (mode === 'yt') ytPlayer.playVideo(); else video.play().catch(() => {}); }
function pauseMedia() { if (mode === 'yt') ytPlayer?.pauseVideo?.(); else video.pause(); }
const mediaEnded = () => mode === 'yt' ? ytPlayer?.getPlayerState?.() === 0 : video.ended;

function loadYTApi() {
  if (window.YT?.Player) return Promise.resolve();
  return ytReady ??= new Promise((res, rej) => {
    window.onYouTubeIframeAPIReady = res;
    const sc = document.createElement('script'); sc.src = 'https://www.youtube.com/iframe_api';
    sc.onerror = () => rej(new Error('Could not load the YouTube player.')); document.head.appendChild(sc);
  });
}

$('loadurl').addEventListener('click', loadLink);
$('url').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); loadLink(); } });
async function loadLink() {
  const url = $('url').value.trim(); if (!url) return;
  if (!face) { status('The models are still loading.'); return; }
  const yt = youtubeId(url);
  if (yt) {
    try { await loadYTApi(); } catch (e) { status(e.message); return; }
    stopMic(); stopCapture(); video.pause(); parts.length = 0;
    begin('yt'); showMsg(null);
    if (!ytPlayer) {
      await new Promise(res => {
        ytPlayer = new YT.Player('ytplayer', {
          width: '100%', height: '100%', videoId: yt.id,
          playerVars: { start: yt.start, playsinline: 1, rel: 0, modestbranding: 1 },
          events: { onReady: res, onError: e => status(e.data === 101 || e.data === 150 ? 'The owner of this video does not allow it to be played on other sites. Try another video.' : 'YouTube could not play this video.') },
        });
      });
    } else ytPlayer.cueVideoById({ videoId: yt.id, startSeconds: yt.start });
    if (yt.start) $('pf').value = fmt(yt.start);
    status('YouTube video loaded. Add the parts to check below, then press Analyze parts. Your browser will ask to share this tab: pick this tab and switch on tab audio.');
  } else {
    if (!/^https?:\/\//i.test(url)) { status('That does not look like a web link.'); return; }
    useVideoElementAudio(); parts.length = 0;
    video.crossOrigin = 'anonymous'; video.src = url; video.muted = false; video.controls = true;
    try {
      await new Promise((res, rej) => { video.onloadedmetadata = res; video.onerror = rej; });
      showMsg(null); begin('file');
      status('Video loaded. Add the parts to check below, then press Analyze parts.');
    } catch {
      video.removeAttribute('src'); video.load();
      status('That link can\'t be read here. It must be a direct video file (.mp4, .webm) from a site that allows other pages to use it. Otherwise, download the video and use Upload a video.');
    }
  }
}

// Share this tab, then keep only the YouTube player's pixels (Element Capture), or crop to it (Region Capture).
async function connectCapture() {
  if (capStream && capStream.getVideoTracks()[0]?.readyState === 'live') return true;
  ensureAudio();
  const opts = audio => ({
    video: { frameRate: 30 },
    audio: audio && { echoCancellation: false, noiseSuppression: false, autoGainControl: false, suppressLocalAudioPlayback: false },
    preferCurrentTab: true, selfBrowserSurface: 'include', surfaceSwitching: 'exclude', systemAudio: 'exclude',
  });
  try {
    try { capStream = await navigator.mediaDevices.getDisplayMedia(opts(true)); }
    catch (e) { if (e.name !== 'NotReadableError') throw e; capStream = await navigator.mediaDevices.getDisplayMedia(opts(false)); }
  } catch (e) {
    capStream = null;
    status(e.name === 'NotAllowedError' ? 'Sharing was cancelled. The app needs to see this tab to read the YouTube video.' : 'This browser can\'t share a tab (' + e.name + '). Use Chrome or Edge on a computer.');
    return false;
  }
  const [track] = capStream.getVideoTracks();
  capRestricted = false;
  try {
    if (window.RestrictionTarget && track.restrictTo) { await track.restrictTo(await RestrictionTarget.fromElement($('ytbox'))); capRestricted = true; }
    else if (window.CropTarget && track.cropTo) await track.cropTo(await CropTarget.fromElement($('ytbox')));
  } catch {
    status('Pick this tab (not another tab or window) when the browser asks what to share.');
    stopCapture(); return false;
  }
  track.addEventListener('ended', () => { capStream = null; status('Tab sharing stopped. Press Analyze parts or Start answer to share again.'); });
  video.srcObject = new MediaStream([track]); video.muted = true; video.controls = false;
  await video.play().catch(() => {});
  if (mediaSrc) try { mediaSrc.disconnect(analyser); } catch {}
  stopMic();
  if (capSrc) capSrc.disconnect();
  const at = capStream.getAudioTracks();
  if (at.length) { capSrc = audioCtx.createMediaStreamSource(new MediaStream(at)); capSrc.connect(analyser); }
  else status('Tab audio was not shared, so the voice can\'t be analysed. Stop sharing and share again with "Also share tab audio" switched on.');
  $('stage').classList.toggle('nocap', !capRestricted);
  if (!capRestricted) $('mesh').title = 'Overlay is hidden while sharing, because this browser would feed it back into the tracking.';
  return true;
}
function stopCapture() {
  if (capSrc) { capSrc.disconnect(); capSrc = null; }
  if (capStream) { capStream.getTracks().forEach(t => t.stop()); capStream = null; }
}

// parts editor
function clipUI() {
  const on = mode === 'yt' || mode === 'file';
  for (const id of ['pf', 'pt', 'pfnow', 'ptnow', 'pkind', 'addpart', 'analyze']) $(id).disabled = !on;
  $('analyze').disabled = !on || !parts.length;
  renderParts();
}
$('pfnow').addEventListener('click', () => { const t = mediaTime(); $('pf').value = fmt(t); if (!parseTime($('pt').value) || parseTime($('pt').value) <= t) $('pt').value = fmt(t + 15); });
$('ptnow').addEventListener('click', () => { $('pt').value = fmt(mediaTime()); });
$('addpart').addEventListener('click', () => {
  const from = parseTime($('pf').value), to = parseTime($('pt').value), dur = mediaDuration();
  if (from == null || to == null) { status('Write times like 1:05 or 65.'); return; }
  if (to - from < 3) { status('A part needs to be at least 3 seconds long.'); return; }
  if (dur && from >= dur) { status('That start time is past the end of the video.'); return; }
  if (parts.some(p => from < p.to && to > p.from)) { status('That part overlaps one you already added.'); return; }
  parts.push({ from, to: dur ? Math.min(to, dur) : to, kind: $('pkind').value });
  parts.sort((a, b) => a.from - b.from);
  $('pf').value = fmt(to); $('pt').value = fmt(to + 15);
  clipUI(); status('Part added.');
});
$('partlist').addEventListener('click', e => {
  const b = e.target.closest('button[data-i]'); if (!b) return;
  parts.splice(+b.dataset.i, 1); clipUI();
});
$('tl').addEventListener('click', e => {
  const d = mediaDuration(); if (!d || S.clipRun) return;
  const r = $('tl').getBoundingClientRect(); seekMedia((e.clientX - r.left) / r.width * d);
});
function renderParts() {
  const truthSec = parts.filter(p => p.kind === 'truth').reduce((a, p) => a + p.to - p.from, 0);
  $('partlist').innerHTML = parts.length ? parts.map((p, i) => `<li><span class="sw" style="background:${KIND_COL[p.kind]}"></span><span>${fmt(p.from)}–${fmt(p.to)} · ${KIND_NAME[p.kind]}</span><button type="button" data-i="${i}">Remove</button></li>`).join('')
    : '<li class="empty">No parts yet.</li>';
  const known = S.items.filter(i => i.kind === 'truth').length;
  $('clipnote').textContent = !parts.length ? ''
    : truthSec < 15 && known < 3 ? `Add ${Math.ceil(15 - truthSec)} more seconds of known truth, or the parts to check have nothing to be compared with.`
    : `${fmt(truthSec)} of known truth. Known parts are cut into 5-second pieces to learn how this person normally looks and sounds.`;
  const d = mediaDuration();
  $('tl').innerHTML = d ? parts.map(p => `<b style="left:${p.from / d * 100}%;width:${(p.to - p.from) / d * 100}%;background:${KIND_COL[p.kind]}"></b>`).join('') + '<i id="ph"></i>' : '<i id="ph"></i>';
  $('tlend').textContent = d ? fmt(d) : '';
}
function drawPlayhead() {
  const d = mediaDuration(), ph = $('ph');
  if (ph && d) ph.style.left = (mediaTime() / d * 100) + '%';
  if (d && !$('tlend').textContent) renderParts();
  $('tlnow').textContent = d ? fmt(mediaTime()) : '';
}

const until = (fn, run) => new Promise((res, rej) => {
  const iv = setInterval(() => {
    if (run.stop) { clearInterval(iv); rej(new Error('stopped')); }
    else if (fn()) { clearInterval(iv); res(); }
  }, 60);
});
$('stopan').addEventListener('click', () => { if (S.clipRun) S.clipRun.stop = true; });
$('analyze').addEventListener('click', async () => {
  if (S.clipRun || S.cur || !parts.length) return;
  if (mode === 'yt' && !(await connectCapture())) return;
  if (mode === 'file') useVideoElementAudioIfNeeded();
  const run = S.clipRun = { stop: false };
  $('analyze').hidden = true; $('stopan').hidden = false; $('ask').disabled = true;
  // known parts first, so the parts to check can be scored against them
  const order = parts.filter(p => p.kind !== 'test').concat(parts.filter(p => p.kind === 'test'));
  const counts = { truth: 0, lie: 0, test: 0 };
  try {
    for (const [i, p] of order.entries()) {
      status(`Playing part ${i + 1} of ${order.length}: ${fmt(p.from)}–${fmt(p.to)} (${KIND_NAME[p.kind].toLowerCase()}).`);
      seekMedia(Math.max(0, p.from - 0.4)); playMedia();
      await until(() => isRunning && mediaTime() >= p.from && mediaTime() < p.from + 2, run).catch(e => { if (run.stop) throw e; });
      const pieces = [];
      if (p.kind === 'test') pieces.push([p.from, p.to]);
      else for (let a = p.from; a < p.to - 2.5; ) { const b = p.to - a < 7.5 ? p.to : a + 5; pieces.push([a, b]); a = b; }
      for (const [a, b] of pieces) {
        const n = ++counts[p.kind];
        const s = startSeg(p.kind, `${fmt(a)}–${fmt(b)} in the video`, (p.kind === 'test' ? 'Part ' : p.kind === 'truth' ? 'T' : 'L') + n);
        s.clip = true; s.m0 = a;
        await until(() => mediaTime() >= b || mediaEnded(), run);
        const done = endSeg(); done.m1 = Math.min(b, mediaTime());
      }
      const endAt = mediaTime();
      await until(() => mediaTime() >= endAt + AFTER_MS / 1000 || mediaEnded(), run);
    }
    pauseMedia();
    processPending(clock() + AFTER_MS);
    const tests = S.segs.filter(x => x.clip && x.kind === 'test' && x.r);
    status(tests.length ? `Done. ${tests.length} part${tests.length > 1 ? 's' : ''} scored; see Answers below.` : 'Done. Nothing could be scored yet: add at least 15 seconds of known truth.');
    $('log').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  } catch {
    if (S.cur) { S.cur = null; $('tag').hidden = true; }
    pauseMedia(); status('Analysis stopped.');
  }
  S.clipRun = null; $('analyze').hidden = false; $('stopan').hidden = true; $('ask').disabled = false;
});
function useVideoElementAudioIfNeeded() { if (video.srcObject) useVideoElementAudio(); }


// ---- Camera movement: if the background shifts, the camera moved, not the person ---------------
const mc = document.createElement('canvas'); mc.width = 48; mc.height = 36;
const mctx = mc.getContext('2d', { willReadFrequently: true });
let prevGray = null;
function cameraMoved(boxes, fr, hr, pr) {
  if (!video.videoWidth) return false;
  mctx.drawImage(video, 0, 0, 48, 36);
  const px = mctx.getImageData(0, 0, 48, 36).data, g = new Uint8Array(48 * 36);
  for (let i = 0; i < g.length; i++) g[i] = (px[i * 4] * 3 + px[i * 4 + 1] * 6 + px[i * 4 + 2]) / 10;
  const prev = prevGray; prevGray = g;
  if (!prev) return false;
  // leave out the person: face, hands and upper body, with a margin
  const boxesOut = [];
  const add = (pts, m) => { if (!pts?.length) return; let x0 = 1, y0 = 1, x1 = 0, y1 = 0; for (const p of pts) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); } const w = (x1 - x0) * m, h = (y1 - y0) * m; boxesOut.push([x0 - w, y0 - h, x1 + w, y1 + h]); };
  add(fr.faceLandmarks?.[0], 0.6); for (const h of hr.landmarks || []) add(h, 0.4);
  const pl = pr?.landmarks?.[0]; if (pl) add(pl.slice(0, 25).filter(p => p.visibility > 0.4), 0.15);
  if (fr.faceLandmarks?.[0]) { const f = fr.faceLandmarks[0]; let x0 = 1, x1 = 0, y0 = 1; for (const p of f) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); } const w = x1 - x0; boxesOut.push([x0 - w * 1.4, y0, x1 + w * 1.4, 1]); }
  const W = 48, H = 36, R = 3, mask = new Uint8Array(W * H);
  let n = 0, mg = 0, mp = 0;
  for (let y = R; y < H - R; y++) for (let x = R; x < W - R; x++) {
    const u = (x + 0.5) / W, v = (y + 0.5) / H;
    if (boxesOut.some(b => u > b[0] && u < b[2] && v > b[1] && v < b[3])) continue;
    mask[y * W + x] = 1; n++; mg += g[y * W + x]; mp += prev[y * W + x];
  }
  if (n < 80) return false;
  const off = (mg - mp) / n; // ignore overall brightness changes (auto exposure)
  // find how far the background shifted: the camera moved if a shift explains the change much better than no shift
  let best = Infinity, bx = 0, by = 0, err0 = 0;
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
    let e = 0;
    for (let y = R; y < H - R; y++) for (let x = R; x < W - R; x++) {
      const i = y * W + x; if (!mask[i]) continue;
      e += Math.abs(g[i] - off - prev[(y - dy) * W + x - dx]);
    }
    e /= n;
    if (!dx && !dy) err0 = e;
    if (e < best) { best = e; bx = dx; by = dy; }
  }
  return (bx !== 0 || by !== 0) && err0 > 4 && best < err0 * 0.7;
}

// ---- Saved data: every known truth and lie, per person, kept in this browser -------------------
function readStore() { try { return JSON.parse(localStorage.getItem('lie-detector-data-v1')) || { people: {} }; } catch { return { people: {} }; } }
function writeStore(st) { try { localStorage.setItem('lie-detector-data-v1', JSON.stringify(st)); return true; } catch { return false; } }
function person() { return ($('person')?.value || 'Me').trim() || 'Me'; }
function loadPerson(name) { return (readStore().people[name] || []).map(x => ({ ...x })); }
function addItem(it) {
  S.items.push(it);
  const st = readStore(); (st.people[person()] ||= []).push(it);
  if (!writeStore(st)) status('This browser would not save the data, so it only lasts until the page is closed.');
  renderData();
}
$('person').addEventListener('change', () => { S.items = loadPerson(person()); retrain(); renderAll(); renderData(); });
$('exportdata').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ app: 'lie-detector', version: 1, ...readStore(), videos: lib.filter(v => v.f).map(v => ({ ...v, err: undefined })) })], { type: 'application/json' }));
  a.download = 'lie-detector-data.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
});
$('importdata').addEventListener('change', async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try {
    const inc = JSON.parse(await f.text()); if (!inc.people || typeof inc.people !== 'object') throw 0;
    const st = readStore(); let n = 0;
    for (const [name, items] of Object.entries(inc.people)) {
      if (!Array.isArray(items)) continue;
      const have = new Set((st.people[name] || []).map(i => i.when + i.kind));
      const ok = items.filter(i => (i.kind === 'truth' || i.kind === 'lie') && i.f && typeof i.f === 'object' && !have.has(i.when + i.kind))
        .map(i => ({ kind: i.kind, f: Object.fromEntries(Object.entries(i.f).filter(([, v]) => typeof v === 'number' || v === null)), src: String(i.src || 'import'), text: String(i.text || ''), when: +i.when || 0 }));
      (st.people[String(name).slice(0, 60)] ||= []).push(...ok); n += ok.length;
    }
    let nv = 0;
    if (Array.isArray(inc.videos)) {
      const have = new Set(lib.map(v => v.id));
      for (const v of inc.videos) {
        if (!v || typeof v !== 'object' || !v.f || have.has(String(v.id))) continue;
        lib.push({ id: String(v.id), name: String(v.name || 'video').slice(0, 200), label: ['truth', 'lie'].includes(v.label) ? v.label : 'unknown',
          person: String(v.person || '').slice(0, 60), src: String(v.src || 'file'), url: typeof v.url === 'string' && /^https:\/\//.test(v.url) ? v.url : '',
          from: +v.from || 0, to: +v.to || 0, dur: +v.dur || 0, when: +v.when || 0,
          f: Object.fromEntries(Object.entries(v.f).filter(([, x]) => typeof x === 'number' || x === null)),
          chunks: Array.isArray(v.chunks) ? v.chunks.filter(c => c && c.f).map(c => ({ m: +c.m || 0, f: Object.fromEntries(Object.entries(c.f).filter(([, x]) => typeof x === 'number' || x === null)) })) : [] });
        nv++;
      }
      saveLib(); rebuildGen();
    }
    writeStore(st); S.items = loadPerson(person()); retrain(); renderAll(); renderData();
    status(`Imported ${n} known answers and ${nv} videos.`);
  } catch { status('That file is not a lie-detector data file.'); }
});
$('cleardata').addEventListener('click', () => {
  const b = $('cleardata');
  if (b.dataset.armed !== '1') { b.dataset.armed = '1'; b.textContent = `Really delete ${person()}'s data?`; setTimeout(() => { b.dataset.armed = ''; b.textContent = 'Delete this person\'s data'; }, 4000); return; }
  const st = readStore(); delete st.people[person()]; writeStore(st);
  b.dataset.armed = ''; b.textContent = 'Delete this person\'s data';
  S.items = []; retrain(); renderAll(); renderData(); status('Deleted.');
});

// What the saved data shows: lie minus truth for each cue, for this person and for everyone pooled.
function renderData() {
  const st = readStore(), names = Object.keys(st.people);
  $('people').innerHTML = names.map(n => `<option value="${esc(n)}">`).join('');
  const mine = S.items, T = mine.filter(i => i.kind === 'truth'), L = mine.filter(i => i.kind === 'lie');
  const total = names.reduce((a, n) => a + st.people[n].length, 0);
  $('datacount').textContent = `${person()}: ${T.length} truths and ${L.length} lies saved. Everyone in this browser: ${total} answers from ${names.length} ${names.length === 1 ? 'person' : 'people'}.`;
  const rows = [];
  for (const c of CUES) {
    const e = effect(T.map(i => i.f[c.k]).filter(v => v != null), L.map(i => i.f[c.k]).filter(v => v != null), c.floor);
    // pooled: each person's own difference, weighted by how many answers they gave
    let num = 0, den = 0, ppl = 0;
    for (const n of names) {
      const it = st.people[n], t = it.filter(i => i.kind === 'truth').map(i => i.f[c.k]).filter(v => v != null), l = it.filter(i => i.kind === 'lie').map(i => i.f[c.k]).filter(v => v != null);
      const pe = effect(t, l, c.floor); if (!pe) continue;
      const w = 1 / (1 / pe.n1 + 1 / pe.n2); num += pe.d * w; den += w; ppl++;
    }
    rows.push({ c, e, pooled: den ? { d: num / den, se: Math.sqrt(1 / den), ppl } : null });
  }
  rows.sort((a, b) => Math.abs(b.e?.d ?? b.pooled?.d ?? 0) - Math.abs(a.e?.d ?? a.pooled?.d ?? 0));
  const bar = (d, lo, hi) => {
    const X = v => 50 + clamp(v / 3, -1, 1) * 50;
    return `<span class="axis"><b style="left:${Math.min(X(0), X(d))}%;width:${Math.abs(X(d) - X(0))}%;background:${d > 0 ? 'var(--red)' : 'var(--voice)'}"></b>${lo != null ? `<u style="left:${X(lo)}%;width:${X(hi) - X(lo)}%"></u>` : ''}</span>`;
  };
  const show = rows.filter(r => r.e || r.pooled);
  $('datatable').innerHTML = show.length ? show.map(({ c, e, pooled }) => {
    const sure = e && (e.lo > 0 || e.hi < 0);
    return `<tr><td>${c.name}</td>
      <td>${e ? c.unit(e.mT) : '–'}</td><td>${e ? c.unit(e.mL) : '–'}</td>
      <td>${e ? bar(e.d, e.lo, e.hi) + `<span class="small">${e.d >= 0 ? '+' : ''}${e.d.toFixed(2)}${sure ? ' (clear)' : ''}</span>` : '–'}</td>
      <td>${pooled ? bar(pooled.d, pooled.d - 1.96 * pooled.se, pooled.d + 1.96 * pooled.se) + `<span class="small">${pooled.d >= 0 ? '+' : ''}${pooled.d.toFixed(2)}, ${pooled.ppl} ${pooled.ppl === 1 ? 'person' : 'people'}</span>` : '–'}</td></tr>`;
  }).join('') : '<tr><td colspan="5" class="empty">No saved truths and lies yet. Run a calibration or mark known parts of a video.</td></tr>';
}

// What 121 real courtroom videos show (hand-coded behaviour)
$('court').innerHTML = COURT.map(([n, l, t, p]) => `<div class="crow"><span>${n}</span>
  <span class="cb"><b style="width:${l}%;background:var(--red)"></b></span><span class="small">${l}%</span>
  <span class="cb"><b style="width:${t}%;background:var(--ink)"></b></span><span class="small">${t}%</span>
  <span class="small">${p < 0.001 ? 'p < 0.001' : 'p = ' + p.toFixed(p < 0.01 ? 3 : 2)}</span></div>`).join('');
renderData();

retrain(); renderAll();


// ---- Video library: whole videos labelled truth or lie, and a model across people ----------------
const LIBKEY = 'lie-detector-videos-v1';
let lib = (() => { try { return JSON.parse(localStorage.getItem(LIBKEY)) || []; } catch { return []; } })();
const libFiles = new Map();
let gen = null, libRun = null;
function saveLib() { try { localStorage.setItem(LIBKEY, JSON.stringify(lib)); } catch { status('This browser would not save the library, so it lasts only until the page is closed.'); } }
function rebuildGen() { gen = buildGeneral(lib); renderLib(); }
const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
function addOpts() {
  const from = parseTime($('libfrom').value) || 0, to = parseTime($('libto').value) || 0;
  return { label: $('liblabel').value, person: $('libperson').value.trim().slice(0, 60), from, to: to > from ? to : 0 };
}
$('libfiles').addEventListener('change', e => {
  const o = addOpts();
  for (const f of e.target.files) { const id = newId(); libFiles.set(id, f); lib.push({ id, name: f.name, src: 'file', ...o, when: Date.now() }); }
  e.target.value = ''; saveLib(); rebuildGen(); status('Added. Press Process videos to measure them.');
});
$('libaddurl').addEventListener('click', () => {
  const url = $('liburl').value.trim(); if (!url) return;
  const yt = youtubeId(url);
  if (!yt && !/^https?:\/\//i.test(url)) { status('That does not look like a web link.'); return; }
  const o = addOpts(); if (yt && !o.from && yt.start) o.from = yt.start;
  lib.push({ id: newId(), name: yt ? 'YouTube ' + yt.id : url.split('/').pop().slice(0, 80) || url, src: yt ? 'youtube' : 'link', url, ytid: yt?.id, ...o, when: Date.now() });
  $('liburl').value = ''; saveLib(); rebuildGen(); status('Added. Press Process videos to measure it.');
});
$('libtable').addEventListener('change', e => {
  const sel = e.target.closest('select[data-id]'); if (!sel) return;
  const v = lib.find(x => x.id === sel.dataset.id); if (v) { v.label = sel.value; saveLib(); rebuildGen(); }
});
$('libtable').addEventListener('click', e => {
  const b = e.target.closest('button[data-del]'); if (!b || libRun) return;
  lib = lib.filter(x => x.id !== b.dataset.del); libFiles.delete(b.dataset.del); saveLib(); rebuildGen();
});
$('libstop').addEventListener('click', () => { if (libRun) libRun.stop = true; });

// switch what feeds the trackers without wiping the session
function setSource(m) {
  ensureAudio(); stopMic();
  if (m === 'file') {
    if (!mediaSrc) { mediaSrc = audioCtx.createMediaElementSource(video); mediaSrc.connect(audioCtx.destination); }
    if (capSrc) try { capSrc.disconnect(); } catch {}
    mediaSrc.connect(analyser);
    video.srcObject = null; video.controls = true; video.muted = false;
  } else {
    if (mediaSrc) try { mediaSrc.disconnect(analyser); } catch {}
    const tr = capStream?.getVideoTracks()[0];
    if (tr) { video.srcObject = new MediaStream([tr]); video.muted = true; video.controls = false; video.play().catch(() => {}); }
    if (capSrc) { try { capSrc.disconnect(); } catch {} capSrc.connect(analyser); }
  }
  mode = m; showMsg(null);
  $('stage').classList.remove('mirror');
  $('ytbox').hidden = m !== 'yt'; video.style.opacity = m === 'yt' ? 0 : 1;
  if (m === 'yt') $('stage').classList.toggle('nocap', !capRestricted); else $('stage').classList.remove('nocap');
  for (const id of ['ask', 'reset', 'save']) $(id).disabled = false;
}
async function ensureYtPlayer() {
  await loadYTApi();
  if (ytPlayer) return;
  $('ytbox').hidden = false;
  await new Promise(res => { ytPlayer = new YT.Player('ytplayer', { width: '100%', height: '100%', playerVars: { playsinline: 1, rel: 0, modestbranding: 1 }, events: { onReady: res } }); });
}
const waitFor = (fn, run, ms = 1e9) => new Promise((res, rej) => {
  const t0w = performance.now();
  const iv = setInterval(() => {
    if (run.stop) { clearInterval(iv); rej(new Error('stopped')); }
    else if (fn()) { clearInterval(iv); res(); }
    else if (performance.now() - t0w > ms) { clearInterval(iv); rej(new Error('timeout')); }
  }, 80);
});

$('libgo').addEventListener('click', async () => {
  if (libRun || S.clipRun || S.calib) return;
  if (!face) { status('The models are still loading.'); return; }
  const todo = lib.filter(v => !v.f && (v.src !== 'file' || libFiles.has(v.id)));
  if (!todo.length) { status(lib.some(v => !v.f) ? 'Videos added from files in an earlier visit need to be added again.' : 'Nothing new to process.'); return; }
  const run = libRun = { stop: false };
  $('libgo').hidden = true; $('libstop').hidden = false;
  // YouTube first: sharing the tab needs the click that started this
  todo.sort((a, b) => (b.src === 'youtube') - (a.src === 'youtube'));
  let ytOk = true;
  if (todo.some(v => v.src === 'youtube')) {
    try { await ensureYtPlayer(); setSource('yt'); ytOk = await connectCapture(); if (ytOk) setSource('yt'); } catch { ytOk = false; }
  }
  for (const v of todo) {
    if (run.stop) break;
    if (v.src === 'youtube' && !ytOk) { v.err = 'Tab sharing was not allowed'; continue; }
    try { v.err = ''; await processVideo(v, run); saveLib(); rebuildGen(); }
    catch (e) { if (run.stop) break; v.err = e.message === 'timeout' ? 'Did not start playing' : e.message; renderLib(); }
  }
  pauseMedia();
  libRun = null; $('libgo').hidden = false; $('libstop').hidden = true; $('libprog').textContent = '';
  saveLib(); rebuildGen();
  status(run.stop ? 'Stopped.' : 'Videos processed. Verdicts are in the library table.');
});

async function processVideo(v, run) {
  const label = `${lib.indexOf(v) + 1}. ${v.name}`;
  $('libprog').textContent = `Loading ${label}…`;
  if (v.src === 'youtube') {
    setSource('yt');
    ytPlayer.loadVideoById({ videoId: v.ytid, startSeconds: v.from || 0 });
    await waitFor(() => ytPlaying(), run, 30000);
  } else {
    setSource('file');
    if (v.src === 'link') video.crossOrigin = 'anonymous'; else video.removeAttribute('crossorigin');
    if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src);
    video.src = v.src === 'file' ? URL.createObjectURL(libFiles.get(v.id)) : v.url;
    await new Promise((res, rej) => { video.onloadedmetadata = res; video.onerror = () => rej(new Error(v.src === 'link' ? 'This link can\'t be read here' : 'This file can\'t be played')); });
    if (v.from) video.currentTime = v.from;
    await video.play().catch(() => {});
  }
  const dur = mediaDuration(), start = v.from || 0, end = Math.min(v.to || dur || 1e9, dur || 1e9);
  await waitFor(() => isRunning && mediaTime() >= start - 0.05, run, 30000);
  const a = clock(), marks = [{ m: mediaTime(), t: a }];
  let next = marks[0].m + 5;
  await waitFor(() => {
    const m = mediaTime();
    if (m >= next) { marks.push({ m, t: clock() }); next = m + 5; }
    $('libprog').textContent = `Measuring ${label}: ${fmt(m)} of ${fmt(end)}`;
    return m >= end - 0.1 || mediaEnded();
  }, run);
  const b = clock(); pauseMedia();
  marks.push({ m: mediaTime(), t: b });
  v.f = feats(S, a, b);
  v.chunks = marks.slice(0, -1).map((k, i) => ({ m: k.m, f: feats(S, k.t, marks[i + 1].t) })).filter(c => Object.keys(c.f).length).slice(0, 150);
  const F = slice(S.frames, a, b), A = slice(S.audio, a, b);
  v.q = { face: F.length ? F.filter(f => f.face).length / F.length : 0, speech: A.length ? A.filter(x => x.pitch).length / A.length : 0 };
  v.dur = (b - a) / 1000; v.when = Date.now();
}

function libVerdict(p, trained) {
  if (trained) return p >= 0.65 ? 'Leans lie' : p <= 0.35 ? 'Leans truth' : 'Can\'t tell';
  return p >= 0.65 ? 'Many lie signs' : p <= 0.35 ? 'Few lie signs' : 'Average';
}
function renderLib() {
  const g = gen;
  const done = lib.filter(v => v.f);
  $('libcount').textContent = lib.length ? `${done.length} of ${lib.length} measured · ${lib.filter(v => v.f && v.label === 'truth').length} truths, ${lib.filter(v => v.f && v.label === 'lie').length} lies` : '';
  // summary
  let sum = '';
  if (done.length < 3) sum = `<p class="empty">Measure at least 3 videos (any mix) so each one can be compared with the others. ${done.length ? done.length + ' so far.' : ''}</p>`;
  else {
    const chance = g.n ? chanceOf(g.right, g.n) : 1;
    sum = g.trained
      ? `<p><b>Learned from ${g.nT} truth and ${g.nL} lie videos.</b> Tested by leaving each ${lib.some(v => v.person) ? 'person' : 'video'} out and judging it with a model trained on the rest: <b>right on ${g.right} of ${g.n}</b>. Guessing would do that well ${(chance * 100).toFixed(0)}% of the time${chance < 0.1 ? '.' : ', so this is not yet better than luck. Add more labelled videos.'}</p>`
      : `<p><b>Not trained yet.</b> Each video is scored with the signs from the courtroom study, compared with the other ${done.length - 1} videos. Label at least 2 truth and 2 lie videos to train it on your own.${g.n ? ` On the ${g.n} you labelled, these signs alone were right ${g.right} times.` : ''}</p>`;
    const top = g.weights.slice(0, 8);
    if (top.length) sum += `<div class="small" style="margin:6px 0">What the model looks at (bar = weight; red = points to a lie, blue = points to the truth)</div>` + top.map(c => {
      const wv = Math.min(1, Math.abs(c.w) / 1.5) * 50;
      return `<div class="wt"><span>${c.name}</span><span class="axis"><b style="left:${c.w > 0 ? 50 : 50 - wv}%;width:${wv}%;background:${c.w > 0 ? 'var(--red)' : 'var(--voice)'}"></b></span><span class="small">${c.w > 0 ? 'more in lies' : 'less in lies'}${!g.trained || Math.abs(c.w - c.prior) < 0.1 ? ', from the courtroom study' : ', learned from your videos'}</span></div>`;
    }).join('');
  }
  $('libsum').innerHTML = sum;
  // rows
  $('libtable').innerHTML = lib.length ? lib.map(v => {
    let verdict = '<span class="small">–</span>', why = '';
    const status2 = v.f ? '' : v.err ? `<span class="warn">${esc(v.err)}</span>` : (v.src === 'file' && !libFiles.has(v.id)) ? '<span class="warn">Add the file again to measure it</span>' : '<span class="small">Waiting to be measured</span>';
    if (v.f && g && done.length >= 3) {
      const labelled = v.label === 'truth' || v.label === 'lie';
      const r = judge(g.model, g.sc, v.f);
      const p = labelled && g.loo.has(v.id) ? g.loo.get(v.id).p : r.p;
      const ok = labelled && g.loo.has(v.id) ? g.loo.get(v.id).ok : null;
      verdict = `<span class="pct" style="${p >= 0.65 ? 'color:var(--red)' : ''}">${Math.round(p * 100)}%</span> ${libVerdict(p, g.trained)}${ok == null ? '' : `<div class="small">${ok ? 'Matches your label' : 'Wrong: you said ' + v.label}${g.trained ? ' (judged with this video left out)' : ''}</div>`}`;
      // 5-second timeline: which moments look most like lying, compared with the rest of this video
      if (v.chunks?.length > 2) {
        const cs = v.chunks.map(c => judge(g.model, g.sc, c.f).p);
        verdict += `<div class="strip" title="Each bar is 5 seconds">${cs.map((p2, i) => `<i title="${fmt(v.chunks[i].m)}: ${Math.round(p2 * 100)}%" style="height:${Math.max(4, p2 * 100)}%;${p2 >= 0.65 ? 'background:var(--red)' : ''}"></i>`).join('')}</div>`;
      }
      why = r.parts.slice(0, 3).map(c => `${c.name}: ${c.z > 0 ? 'high' : 'low'}${c.push > 0 ? ' (lie sign)' : ' (truth sign)'}`).join('<br>');
    }
    const q = v.q && (v.q.face < 0.5 ? '<div class="warn">Face hard to see</div>' : v.q.speech < 0.05 ? '<div class="warn">Little speech heard</div>' : '');
    return `<tr><td><b>${esc(v.name)}</b><div class="small">${[v.person && esc(v.person), v.from || v.to ? fmt(v.from) + '–' + (v.to ? fmt(v.to) : 'end') : '', v.dur ? Math.round(v.dur) + ' s measured' : ''].filter(Boolean).join(' · ')}</div>${status2}${q || ''}</td>
      <td><select data-id="${esc(v.id)}" aria-label="Truth or lie"><option value="unknown"${v.label === 'unknown' ? ' selected' : ''}>Judge it</option><option value="truth"${v.label === 'truth' ? ' selected' : ''}>Truth</option><option value="lie"${v.label === 'lie' ? ' selected' : ''}>Lie</option></select></td>
      <td>${verdict}</td><td class="small">${why}</td><td><button type="button" data-del="${esc(v.id)}">Remove</button></td></tr>`;
  }).join('') : '<tr><td colspan="5" class="empty">No videos yet.</td></tr>';
}
rebuildGen();
