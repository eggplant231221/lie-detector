import { FaceLandmarker, HandLandmarker, PoseLandmarker, FilesetResolver, DrawingUtils } from './lib/vision_bundle.mjs';
import { CUES, SOURCES, CHANNELS, QUESTIONS } from './research.js';
import { AUS, EMOTIONS, makeSense, senseFrame, senseAudio } from './sense.js';
import { feats, latency, train, predict, crossCheck, deviation, chanceOf, slice, mean, clamp } from './model.js';

const $ = id => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), octx = overlay.getContext('2d');
const chart = $('chart'), cctx = chart.getContext('2d');
const LIVE_MS = 4000, CHART_MS = 30000, AFTER_MS = 2600;
const CH_COL = { voice: 'var(--voice)', face: 'var(--face)', hands: 'var(--hands)', body: 'var(--body)' };
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const srcNum = id => SOURCES.findIndex(s => s.id === id) + 1;

// ---- Static content ---------------------------------------------------------
$('cuetable').innerHTML = CUES.map(c => `<tr><td><b>${c.name}</b></td><td>${CHANNELS[c.ch]}</td><td>${c.how}</td><td>${c.res} <span class="small">[${c.src.map(srcNum).join(', ')}]</span></td><td><span class="ev ${c.ev}">${c.ev === 'none' ? 'little' : c.ev}</span></td></tr>`).join('');
$('sources').innerHTML = SOURCES.map(s => `<li><a href="${s.url}">${s.short}</a>: ${s.title}</li>`).join('');
$('cues').innerHTML = CUES.map(c => `<div class="cue" id="c-${c.k}"><span class="d" style="background:${CH_COL[c.ch]}"></span><span>${c.name}</span><em>–</em></div>`).join('');
$('aus').innerHTML = AUS.map(([k, n]) => `<div class="au" title="${n}"><span>${k}</span><i><b id="au-${k}"></b></i><span id="av-${k}">0</span></div>`).join('');
$('aus').insertAdjacentHTML('afterend', '<div class="small" style="margin-top:6px">' + AUS.map(([k, n]) => k + ' ' + n.toLowerCase()).join(' · ') + '</div>');
$('emos').innerHTML = EMOTIONS.map(([n]) => `<div class="bar"><span>${n}</span><i><b id="em-${n}" style="background:var(--face)"></b></i><span id="ev-${n}">0</span></div>`).join('');

// ---- State --------------------------------------------------------------------
let face, hands, body, drawer, fileset;
let mode = null, t0 = 0, lastT = 0, lastVis = 0, lastLive = 0, lastPanel = 0, visN = 0, lastPose = null;
let audioCtx, analyser, mediaSrc, micSrc, micStream, tbuf, fbuf;
let S;
function fresh() {
  S = { frames: [], audio: [], events: [], segs: [], trace: [], items: [], model: null, cv: null, cur: null, pending: [],
        sense: makeSense(), waiter: null, calib: null, lastBox: null, lastFrame: null, feedN: 0 };
}
fresh();
const clock = () => mode === 'file' ? video.currentTime * 1000 : performance.now() - t0;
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
function stopMic() {
  if (micSrc) { micSrc.disconnect(); micSrc = null; }
  if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
}
function begin(m) {
  stopCalibration();
  mode = m; fresh(); t0 = performance.now(); lastT = 0;
  $('stage').classList.toggle('mirror', m === 'live');
  for (const id of ['ask', 'reset', 'save']) $(id).disabled = false;
  $('calib').disabled = m !== 'live';
  $('calnote').textContent = m === 'live' ? '' : 'Calibration needs the live camera. For a video, mark known truths and lies in step 2.';
  setAskIdle(); renderAll();
  status(m === 'live' ? 'Step 2: run the calibration.' : 'Play the video. Mark at least 3 known truths (and ideally 3 known lies) with step 2, then unknown answers.');
}

$('cam').addEventListener('click', async () => {
  if (!face) { status('The models are still loading.'); return; }
  ensureAudio();
  try {
    const st = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    stopMic(); if (mediaSrc) mediaSrc.disconnect(analyser);
    micStream = st; micSrc = audioCtx.createMediaStreamSource(st); micSrc.connect(analyser);
    video.removeAttribute('src'); video.controls = false; video.muted = true;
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
  ensureAudio(); stopMic();
  if (!mediaSrc) { mediaSrc = audioCtx.createMediaElementSource(video); mediaSrc.connect(audioCtx.destination); }
  mediaSrc.connect(analyser);
  video.srcObject = null;
  if (video.src) URL.revokeObjectURL(video.src);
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
  s.latency = latency(S, s.t0, s.t1);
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
    else if (!s.noSpeech) { S.items.push({ kind: s.kind, f: s.f, seg: s }); retrain(); }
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
  if (T >= 3 && L >= 3) { S.model = train(S.items); S.cv = crossCheck(S.items); }
  else { S.model = null; S.cv = null; }
  for (const s of S.segs) if (s.kind === 'test' && s.f) scoreAnswer(s);
}
function scoreAnswer(s) {
  const truths = S.items.filter(i => i.kind === 'truth').map(i => i.f);
  if (S.model?.used.length) { s.r = predict(S.model, s.f); s.how = 'model'; }
  else if (truths.length >= 3) { s.r = deviation(truths, s.f); s.how = 'dev'; }
  else { s.r = null; s.how = null; }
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
  S.items = S.items.filter(i => !i.seg.cal); S.segs = S.segs.filter(s => !s.cal);
  try {
    prompt('Get ready', 'Look at the camera, sit still and stay quiet', 'Measuring your resting face and the room noise');
    const r0 = clock(); await sleep(6000); if (cal.stop) throw 0;
    const F = slice(S.frames, r0 + 1000, clock()).filter(f => f.yaw != null);
    if (F.length > 10) {
      const med = a => a.slice().sort((x, y) => x - y)[a.length >> 1];
      S.sense.neutral = { yaw: med(F.map(f => f.yaw)), pitch: med(F.map(f => f.pitch)) };
      const sw = slice(S.frames, r0, clock()).filter(f => f.sw).map(f => f.sw); if (sw.length > 10) S.sense.neutralSw = med(sw);
    }
    const plan = buildPlan();
    for (let i = 0; i < plan.length; i++) {
      const p = plan[i], say = p.kind === 'lie' ? (p.ans === 'Yes' ? 'No' : 'Yes') : p.ans;
      const label = p.kind === 'lie' ? 'Lie on purpose' : 'Tell the truth';
      prompt(`${label} · ${i + 1} of ${plan.length}`, p.q, `Say "${say}" ${p.kind === 'lie' ? 'and make it convincing' : ''}`);
      status(`Calibration question ${i + 1} of ${plan.length}.`);
      await speak(p.q); if (cal.stop) throw 0;
      const s = startSeg(p.kind, p.q + ` (said "${say}")`); s.cal = true;
      await waitForAnswerEnd(s); if (cal.stop) throw 0;
      const done = endSeg();
      if (!slice(S.audio, done.t0, done.t1).some(x => x.pitch)) done.noSpeech = true;
      prompt(done.noSpeech ? 'No answer heard' : 'Got it', 'Next question coming…', '');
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
    ? `Model from ${T} truths and ${L} lies, using ${m.used.length} cues. Right on ${S.cv.right} of ${S.cv.n} known answers.`
    : T >= 3 ? `${T} known truths, ${L} known lies. Add ${Math.max(0, 3 - L)} more known lies for a truth/lie model.`
    : `${T} known truths, ${L} known lies so far. Calibrate, or mark known answers.`;
}
function renderSig() {
  const m = S.model;
  if (!m) { $('sig').innerHTML = '<p class="empty">After calibration, this shows how your lies differed from your truths, and how often the model could tell them apart.</p>'; return; }
  const cv = S.cv, chance = chanceOf(cv.right, cv.n);
  const good = cv.n && cv.right / cv.n >= 0.75 && chance < 0.1;
  const dots = S.items.map((it, i) => { const r = cv.res[i]; const col = !r ? 'var(--mute)' : r.ok ? 'var(--ink)' : 'var(--red)'; return `<i style="background:${col}" title="${esc(it.seg.text || it.seg.label)}">${it.kind === 'lie' ? 'L' : 'T'}</i>`; }).join('');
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
  const qs = S.segs.filter(s => s.kind === 'test' || (s.f && !s.cal)).filter(s => s.f);
  if (!qs.length) { $('log').innerHTML = '<p class="empty">Scored answers show up here, one card per question.</p>'; return; }
  $('log').innerHTML = qs.slice().reverse().map(s => {
    const r = s.r, n = r ? Math.round(r.p * 100) : null;
    const top = (r?.parts || []).filter(c => s.how === 'model' ? Math.abs(c.z) > 0.3 : c.s > 0.15).slice(0, 4);
    const kindNote = s.kind === 'test' ? '' : ` · marked as known ${s.kind}`;
    return `<article class="card">
      <div class="small">${s.label} · ${((s.t1 - s.t0) / 1000).toFixed(0)} s${s.latency != null ? ' · answered after ' + s.latency.toFixed(1) + ' s' : ''}${kindNote}</div>
      ${s.text ? `<div class="q">${esc(s.text)}</div>` : ''}
      ${r ? `<div class="n"><strong style="${r.p > 0.65 ? 'color:var(--red)' : ''}">${n}${s.how === 'model' ? '%' : ''}</strong><span>${verdict(r.p, s.how)}</span></div>
      <div class="small">${s.how === 'model' ? 'Match with your lie pattern' : 'Difference from your known truths (no known lies yet)'}</div>` : '<div class="small">Needs at least 3 known truths before it can be scored.</div>'}
      ${top.length ? `<ul>${top.map(c => `<li>${c.name}: ${c.unit(c.x)}${s.how === 'model' ? (c.z > 0 ? ', like your lies' : ', like your truths') : `, ${Math.abs(c.z).toFixed(1)} sd ${c.z >= 0 ? 'above' : 'below'} your truths`}</li>`).join('')}</ul>` : ''}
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
  const mesh = $('mesh').value; if (mesh === 'off') return;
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
  const running = mode === 'live' ? video.readyState >= 2 : (!video.paused && !video.ended && video.readyState >= 2);
  const t = clock(), now = performance.now();
  if (t < lastT - 200) { begin(mode); status('The video jumped back, so the analysis was cleared.'); return; }
  if (running) {
    analyser.getFloatTimeDomainData(tbuf); analyser.getFloatFrequencyData(fbuf);
    const evs = [];
    S.audio.push(senseAudio(S.sense, t, tbuf, fbuf, audioCtx.sampleRate, evs));
    if (now - lastVis >= 45 && t > lastT) {
      lastVis = now; visN++;
      const fr = face.detectForVideo(video, now), hr = hands.detectForVideo(video, now);
      if (visN % 2 === 0) lastPose = body.detectForVideo(video, now);
      const { F, box, mouthBox } = senseFrame(S.sense, t, fr, hr, visN % 2 === 0 ? lastPose : null, evs);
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
      if (r) { S.trace.push({ t, p: r.p }); setLive(r, how); }
      setCueList(f, r);
    }
    if (now - lastPanel > 120) { lastPanel = now; renderFacePanel(); }
    if (S.frames.length > 60000) S.frames.splice(0, 15000);
    if (S.audio.length > 200000) S.audio.splice(0, 50000);
    if (S.events.length > 40000) S.events.splice(0, 10000);
  }
  drawChart(lastT);
}
requestAnimationFrame(tick);
