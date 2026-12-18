// Turns raw tracker output (face, hands, body, microphone) into one record per frame plus events.

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const avg = (...v) => v.reduce((s, x) => s + x, 0) / v.length;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// FACS action units approximated from MediaPipe's 52 face blendshapes.
export const AUS = [
  ['AU1', 'Inner brow raise', b => b.browInnerUp],
  ['AU2', 'Outer brow raise', b => avg(b.browOuterUpLeft, b.browOuterUpRight)],
  ['AU4', 'Brow lowerer', b => avg(b.browDownLeft, b.browDownRight)],
  ['AU5', 'Upper lid raise', b => avg(b.eyeWideLeft, b.eyeWideRight)],
  ['AU6', 'Cheek raise', b => avg(b.cheekSquintLeft, b.cheekSquintRight)],
  ['AU7', 'Lid tightener', b => avg(b.eyeSquintLeft, b.eyeSquintRight)],
  ['AU9', 'Nose wrinkle', b => avg(b.noseSneerLeft, b.noseSneerRight)],
  ['AU10', 'Upper lip raise', b => avg(b.mouthUpperUpLeft, b.mouthUpperUpRight)],
  ['AU12', 'Lip corner pull', b => avg(b.mouthSmileLeft, b.mouthSmileRight)],
  ['AU14', 'Dimpler', b => avg(b.mouthDimpleLeft, b.mouthDimpleRight)],
  ['AU15', 'Lip corner down', b => avg(b.mouthFrownLeft, b.mouthFrownRight)],
  ['AU16', 'Lower lip down', b => avg(b.mouthLowerDownLeft, b.mouthLowerDownRight)],
  ['AU17', 'Chin raise', b => b.mouthShrugLower],
  ['AU18', 'Lip pucker', b => b.mouthPucker],
  ['AU20', 'Lip stretch', b => avg(b.mouthStretchLeft, b.mouthStretchRight)],
  ['AU22', 'Lip funnel', b => b.mouthFunnel],
  ['AU24', 'Lip press', b => avg(b.mouthPressLeft, b.mouthPressRight)],
  ['AU26', 'Jaw drop', b => b.jawOpen],
  ['AU28', 'Lip suck', b => avg(b.mouthRollLower, b.mouthRollUpper)],
  ['AU45', 'Blink', b => avg(b.eyeBlinkLeft, b.eyeBlinkRight)],
];
const AUX = Object.fromEntries(AUS.map(([k], i) => [k, i]));

// Ekman's prototype action-unit combinations for the seven universal emotions.
export const EMOTIONS = [
  ['Happiness', ['AU6', 'AU12']],
  ['Sadness', ['AU1', 'AU4', 'AU15']],
  ['Surprise', ['AU1', 'AU2', 'AU5', 'AU26']],
  ['Fear', ['AU1', 'AU2', 'AU4', 'AU5', 'AU20']],
  ['Anger', ['AU4', 'AU5', 'AU7', 'AU24']],
  ['Disgust', ['AU9', 'AU10', 'AU15']],
  ['Contempt', null], // one-sided lip corner pull and dimple
];
export const NEGATIVE = ['Sadness', 'Fear', 'Anger', 'Disgust', 'Contempt'];

const TIPS = [4, 8, 12, 16, 20];

export function makeSense() {
  return {
    rest: null, restN: 0, emo: {}, blinkStart: 0, prevGaze: null, prevPose: null, prevHands: {}, prevBody: null,
    neck: null, shrugAt: 0, lastShift: 0, touch: '', noise: 0.01, lastPitch: 0, lastPitchT: 0, lastRms: 0, lastRmsT: 0,
    env: 0, envPeak: 0, envValley: 1, rising: true, lastSyl: 0, run: null, lastVoiced: -1e9, speaking: false,
    neutral: null,
  };
}

// Head pose in degrees from the facial transformation matrix (column-major 4x4).
function pose(m) {
  const r20 = m[2], r21 = m[6], r22 = m[10], r10 = m[1], r00 = m[0];
  return {
    yaw: Math.asin(clamp(-r20, -1, 1)) * 57.3,
    pitch: Math.atan2(r21, r22) * 57.3,
    roll: Math.atan2(r10, r00) * 57.3,
  };
}

// cam: the camera itself moved (background shifted), so motion measurements are skipped for this frame
export function senseFrame(st, t, fr, hr, pr, events, cam = false) {
  const F = { t, face: false, hands: hr.landmarks.length, body: false, cam };
  if (cam) { st.prevPose = null; st.prevBody = null; st.prevHands = {}; st.prevGaze = null; }
  const lm = fr.faceLandmarks?.[0];
  let box = null, mouthBox = null, nose = null, fw = 0.1;
  if (lm) {
    F.face = true;
    const b = {}; for (const c of fr.faceBlendshapes[0].categories) b[c.categoryName] = c.score;
    const au = AUS.map(a => a[2](b));
    F.au = au;
    // resting face: a slow, low-percentile tracker per action unit
    if (!st.rest) st.rest = au.slice();
    for (let i = 0; i < au.length; i++) st.rest[i] += (au[i] < st.rest[i] ? 0.08 : 0.003) * (au[i] - st.rest[i]);
    const rel = au.map((v, i) => Math.max(0, v - st.rest[i]));
    const A = k => rel[AUX[k]];

    // blinks (AU45) with duration
    const blink = au[AUX.AU45];
    if (!st.blinkStart && blink > 0.5) st.blinkStart = t;
    else if (st.blinkStart && blink < 0.32) { events.push({ t, type: 'blink', dur: t - st.blinkStart }); st.blinkStart = 0; }
    if (st.blinkStart && t - st.blinkStart > 2000) st.blinkStart = 0;

    // gaze from eye-look blendshapes
    if (blink < 0.4) {
      const h = ((b.eyeLookOutLeft - b.eyeLookInLeft) + (b.eyeLookInRight - b.eyeLookOutRight)) / 2;
      const v = ((b.eyeLookUpLeft + b.eyeLookUpRight) - (b.eyeLookDownLeft + b.eyeLookDownRight)) / 2;
      F.gaze = Math.hypot(h, v);
      if (!cam && st.prevGaze && t - st.prevGaze.t < 150 && Math.hypot(h - st.prevGaze.h, v - st.prevGaze.v) > 0.22) events.push({ t, type: 'saccade' });
      st.prevGaze = { h, v, t };
    }
    F.widen = A('AU5'); F.lidTight = A('AU7');
    F.browRaise = (A('AU1') + A('AU2')) / 2; F.browLower = A('AU4');
    F.lipPress = Math.max(A('AU24'), A('AU28')); F.chin = A('AU17'); F.frown = A('AU15');
    F.smile = au[AUX.AU12];
    F.smiling = F.smile > 0.3; F.duchenne = F.smiling && au[AUX.AU6] > 0.2;
    F.asym = Math.abs(b.mouthSmileLeft - b.mouthSmileRight) + Math.abs(b.mouthDimpleLeft - b.mouthDimpleRight) + Math.abs(b.browDownLeft - b.browDownRight) / 2;

    // emotions and micro-expressions
    F.emo = {};
    for (const [name, units] of EMOTIONS) {
      const v = units
        ? (() => { const vals = units.map(A); return Math.min(...vals) > 0.05 ? avg(...vals) : avg(...vals) * 0.35; })()
        : Math.max(0, Math.abs(b.mouthSmileLeft - b.mouthSmileRight) * 0.7 + Math.abs(b.mouthDimpleLeft - b.mouthDimpleRight) * 0.6 - 0.04);
      F.emo[name] = v;
      const s = st.emo[name] ??= { ema: v, on: 0, peak: 0 };
      const d = v - s.ema;
      if (!s.on && d > 0.15) { s.on = t; s.peak = v; }
      else if (s.on) {
        s.peak = Math.max(s.peak, v);
        if (d < 0.06) {
          const dur = t - s.on; s.on = 0;
          events.push({ t, type: dur >= 40 && dur <= 500 ? 'micro' : 'expression', name, dur, peak: s.peak });
        } else if (t - s.on > 3000) s.on = 0;
      }
      s.ema += (v - s.ema) * (s.on ? 0.008 : 0.05);
    }
    F.negLeak = Math.max(...NEGATIVE.map(n => F.emo[n]));

    // head pose
    const m = fr.facialTransformationMatrixes?.[0]?.data;
    if (m) {
      const p = pose(m);
      F.yaw = p.yaw; F.pitch = p.pitch; F.roll = p.roll;
      if (st.prevPose && t > st.prevPose.t) {
        const dt = (t - st.prevPose.t) / 1000;
        F.head = Math.min(200, Math.hypot(p.yaw - st.prevPose.yaw, p.pitch - st.prevPose.pitch, p.roll - st.prevPose.roll) / dt);
      }
      st.prevPose = { ...p, t };
      if (st.neutral) F.headAway = Math.hypot(p.yaw - st.neutral.yaw, p.pitch - st.neutral.pitch);
    }

    let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    for (const p of lm) { x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y); x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y); }
    fw = x1 - x0;
    box = { x0: x0 - fw * 0.06, y0: y0 - fw * 0.06, x1: x1 + fw * 0.06, y1: y1 + fw * 0.06 };
    const mw = dist(lm[61], lm[291]);
    mouthBox = { x0: lm[61].x - mw * 0.35, x1: lm[291].x + mw * 0.35, y0: lm[0].y - mw * 0.35, y1: lm[17].y + mw * 0.35 };
    if (mouthBox.x0 > mouthBox.x1) [mouthBox.x0, mouthBox.x1] = [mouthBox.x1, mouthBox.x0];
    nose = lm[1];
  }

  // body pose
  const pl = pr?.landmarks?.[0];
  let shoulders = null;
  if (pl && pl[11].visibility > 0.5 && pl[12].visibility > 0.5) {
    F.body = true;
    const sw = dist(pl[11], pl[12]) || 0.1;
    const mid = { x: (pl[11].x + pl[12].x) / 2, y: (pl[11].y + pl[12].y) / 2 };
    shoulders = { sw, mid, l: pl[11], r: pl[12] };
    F.sw = sw;
    if (st.prevBody && t > st.prevBody.t && t - st.prevBody.t < 400) {
      const sp = dist(mid, st.prevBody.mid) / sw / ((t - st.prevBody.t) / 1000);
      F.bodyMove = Math.min(5, sp);
      if (!cam && sp > 0.9 && t - st.lastShift > 1200) { st.lastShift = t; events.push({ t, type: 'shift' }); }
    }
    st.prevBody = { mid, t };
    // shrug: neck (nose to shoulder line) shortens quickly, then recovers
    const neck = (mid.y - pl[0].y) / sw;
    if (st.neck == null) st.neck = neck;
    const drop = (st.neck - neck) / Math.max(0.1, st.neck);
    if (!st.shrugAt && drop > 0.12) st.shrugAt = t;
    else if (st.shrugAt && drop < 0.05) { if (t - st.shrugAt < 1500 && !cam) events.push({ t, type: 'shrug' }); st.shrugAt = 0; }
    if (st.shrugAt && t - st.shrugAt > 3000) st.shrugAt = 0;
    st.neck += (neck - st.neck) * (st.shrugAt ? 0.002 : 0.02);
  }

  // hands
  const seen = {}, speeds = [], fingers = [], palms = [];
  let touch = '';
  hr.landmarks.forEach((h, i) => {
    const key = hr.handedness[i]?.[0]?.categoryName || 'h' + i;
    const prev = st.prevHands[key], size = dist(h[0], h[9]) || 0.1;
    const palm = { x: (h[0].x + h[5].x + h[17].x) / 3, y: (h[0].y + h[5].y + h[17].y) / 3 };
    palms.push({ palm, size });
    if (prev && t > prev.t && t - prev.t < 300) {
      const dt = (t - prev.t) / 1000;
      speeds.push(Math.min(5, dist(palm, prev.palm) / size / dt));
      let fs = 0;
      for (const j of TIPS) fs += Math.hypot((h[j].x - h[0].x) - (prev.p[j].x - prev.p[0].x), (h[j].y - h[0].y) - (prev.p[j].y - prev.p[0].y));
      fingers.push(Math.min(5, fs / TIPS.length / size / dt));
    }
    seen[key] = { p: h, palm, t };
    for (const j of TIPS) {
      const p = h[j];
      if (mouthBox && p.x > mouthBox.x0 && p.x < mouthBox.x1 && p.y > mouthBox.y0 && p.y < mouthBox.y1) { touch = 'mouth'; break; }
      if (nose && dist(p, nose) < fw * 0.18) touch ||= 'nose';
      else if (box && p.x > box.x0 && p.x < box.x1 && p.y > box.y0 && p.y < box.y1) touch ||= p.y < box.y0 + (box.y1 - box.y0) * 0.18 ? 'hair' : 'face';
      else if (box && shoulders && p.y > box.y1 - fw * 0.05 && p.y < shoulders.mid.y && p.x > box.x0 && p.x < box.x1) touch ||= 'neck';
      else if (box && p.y < box.y0 + fw * 0.1 && p.y > box.y0 - fw * 0.35 && p.x > box.x0 && p.x < box.x1) touch ||= 'hair';
    }
  });
  st.prevHands = seen;
  F.fidget = speeds.length ? Math.max(...speeds) : 0;
  F.fingers = fingers.length ? Math.max(...fingers) : 0;
  F.touch = touch;
  F.rub = palms.length === 2 && dist(palms[0].palm, palms[1].palm) < 1.6 * Math.max(palms[0].size, palms[1].size) && speeds.length === 2 && Math.min(...speeds) > 0.25;
  F.speaking = st.speaking;
  F.gesture = st.speaking && !touch && F.fidget > 0.5;
  if (touch && touch !== st.touch) events.push({ t, type: 'touch', name: touch });
  st.touch = touch;

  return { F, box, mouthBox };
}

// ---------- Voice
function pitchOf(buf, sr) {
  const n = buf.length, minL = Math.floor(sr / 400), maxL = Math.floor(sr / 70), m = n - maxL;
  let mu = 0; for (let i = 0; i < n; i++) mu += buf[i]; mu /= n;
  let e0 = 0; for (let i = 0; i < m; i++) e0 += (buf[i] - mu) ** 2;
  if (e0 <= 0) return null;
  const r = new Float32Array(maxL + 2);
  for (let L = minL; L <= maxL + 1; L++) {
    let s = 0, eL = 0;
    for (let i = 0; i < m; i++) { const b = buf[i + L] - mu; s += (buf[i] - mu) * b; eL += b * b; }
    r[L] = s / Math.sqrt(e0 * eL || 1);
  }
  let top = 0; for (let L = minL; L <= maxL; L++) top = Math.max(top, r[L]);
  let bl = 0;
  for (let L = minL + 1; L <= maxL; L++) if (r[L] > r[L - 1] && r[L] >= r[L + 1] && r[L] > top * 0.9) { bl = L; break; }
  if (!bl || r[bl] < 0.5) return null;
  const a = r[bl - 1], b = r[bl], c = r[bl + 1], sh = (a - c) / (2 * (a - 2 * b + c) || 1);
  return { f: sr / (bl + clamp(sh, -1, 1)), r: b };
}

export function senseAudio(st, t, time, freq, sr, events) {
  let s = 0; for (let i = 0; i < time.length; i++) s += time[i] * time[i];
  const rms = Math.sqrt(s / time.length);
  if (rms < st.noise * 2.5) st.noise += (rms - st.noise) * 0.02; else st.noise *= 1.0005;
  st.noise = clamp(st.noise, 0.0008, 0.05);
  const voiced = rms > Math.max(0.006, st.noise * 3);
  const a = { t, rms, voiced, db: 20 * Math.log10(rms + 1e-6) };
  if (voiced) {
    st.lastVoiced = t;
    const p = pitchOf(time, sr);
    if (p) {
      a.pitch = p.f;
      a.hnr = clamp(10 * Math.log10(p.r / Math.max(1e-3, 1 - p.r)), 0, 30);
      if (st.lastPitch && t - st.lastPitchT < 120) { const j = Math.abs(p.f - st.lastPitch) / st.lastPitch; if (j < 0.2) a.jit = j; }
      st.lastPitch = p.f; st.lastPitchT = t;
    }
    if (st.lastRms && t - st.lastRmsT < 120) a.shim = Math.min(1, Math.abs(rms - st.lastRms) / Math.max(rms, st.lastRms));
    st.lastRms = rms; st.lastRmsT = t;
    // vocal tension: 1–4 kHz energy against 80 Hz–1 kHz energy
    const hz = sr / 2 / freq.length; let lo = 0, hi = 0;
    for (let i = Math.floor(80 / hz); i < Math.floor(1000 / hz); i++) lo += 10 ** (freq[i] / 10);
    for (let i = Math.floor(1000 / hz); i < Math.floor(4000 / hz); i++) hi += 10 ** (freq[i] / 10);
    a.tension = 10 * Math.log10((hi + 1e-12) / (lo + 1e-12));
  }
  st.speaking = t - st.lastVoiced < 400;

  // syllable nuclei: peaks in the smoothed loudness envelope
  st.env += (rms - st.env) * 0.35;
  if (st.rising) {
    if (st.env > st.envPeak) st.envPeak = st.env;
    else if (st.env < st.envPeak * 0.75 && st.envPeak > Math.max(0.006, st.noise * 3) && st.envPeak > st.envValley * 1.3) {
      if (t - st.lastSyl > 90) { events.push({ t, type: 'syl' }); st.lastSyl = t; }
      st.rising = false; st.envValley = st.env;
    }
  } else {
    if (st.env < st.envValley) st.envValley = st.env;
    else if (st.env > st.envValley * 1.3) { st.rising = true; st.envPeak = st.env; }
  }

  // filler sounds: a flat voiced stretch with steady pitch and steady loudness
  if (voiced) {
    st.run ??= { t0: t, p: [], r: [] };
    if (a.pitch) st.run.p.push(a.pitch);
    st.run.r.push(rms);
  } else if (st.run) {
    const run = st.run; st.run = null;
    const dur = t - run.t0;
    if (dur >= 250 && dur < 1500 && run.p.length > 6) {
      const mp = run.p.reduce((x, y) => x + y, 0) / run.p.length;
      const sp = Math.sqrt(run.p.reduce((x, y) => x + (y - mp) ** 2, 0) / run.p.length) / mp;
      const mr = run.r.reduce((x, y) => x + y, 0) / run.r.length;
      const sr2 = Math.sqrt(run.r.reduce((x, y) => x + (y - mr) ** 2, 0) / run.r.length) / mr;
      if (sp < 0.03 && sr2 < 0.25) events.push({ t: run.t0, type: 'filled', dur });
    }
  }
  return a;
}
