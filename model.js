// Window features, the per-person truth/lie model, and its leave-one-out check.
import { CUES } from './research.js';

const mean = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : null;
const median = a => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : null; };
const sd = a => { if (a.length < 2) return null; const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
export { mean, sd, clamp };

export function slice(arr, a, b) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m].t < a) lo = m + 1; else hi = m; }
  const out = []; for (let i = lo; i < arr.length && arr[i].t <= b; i++) out.push(arr[i]);
  return out;
}

// Features of one stretch of time. seg (optional) adds answer-only cues: latency, length, blinks after.
export function feats(S, a, b, seg) {
  // frames where the camera moved are left out entirely
  const F = slice(S.frames, a, b).filter(f => !f.cam), A = slice(S.audio, a, b), E = slice(S.events, a, b);
  const mins = Math.max((b - a) / 60000, 1 / 120);
  const ff = F.filter(f => f.face), faceMins = F.length ? mins * ff.length / F.length : 0;
  const pick = (arr, k) => arr.map(f => f[k]).filter(v => v != null);
  const count = type => E.filter(e => e.type === type).length;
  const o = {};
  if (ff.length >= 4 && faceMins > 0) {
    const blinks = E.filter(e => e.type === 'blink');
    o.blink = blinks.length / faceMins;
    o.blinkDur = blinks.length ? mean(blinks.map(e => e.dur)) : null;
    const g = pick(ff, 'gaze'); o.gaze = g.length ? g.filter(v => v > 0.35).length / g.length : null;
    o.saccades = count('saccade') / faceMins;
    for (const k of ['widen', 'lidTight', 'browRaise', 'browLower', 'lipPress', 'chin', 'frown', 'smile', 'asym', 'negLeak']) {
      const v = pick(ff, k); o[k] = v.length ? mean(v) : null;
    }
    // medians, so one glance or one quick turn does not dominate the answer
    for (const k of ['head', 'headAway']) { const v = pick(ff, k); o[k] = v.length ? median(v) : null; }
    const sm = ff.filter(f => f.smiling);
    o.fakeSmile = sm.length >= 3 ? sm.filter(f => !f.duchenne).length / ff.length : 0;
    o.micro = count('micro') / faceMins;
    // overall face movement: mean spread of the action units (blink excluded)
    const n = ff[0].au.length - 1; let tot = 0;
    for (let i = 0; i < n; i++) tot += sd(ff.map(f => f.au[i])) || 0;
    o.expressive = tot / n;
  }
  if (F.length >= 4) {
    o.fidget = mean(F.map(f => f.fidget)); o.fingers = mean(F.map(f => f.fingers));
    o.touch = F.filter(f => f.touch && f.touch !== 'mouth').length / F.length;
    o.mouth = F.filter(f => f.touch === 'mouth').length / F.length;
    o.rub = F.filter(f => f.rub).length / F.length;
    o.hidden = F.filter(f => !f.hands).length / F.length;
    const sp = F.filter(f => f.speaking);
    o.gesture = sp.length >= 4 ? sp.filter(f => f.gesture).length / sp.length : null;
    const bf = F.filter(f => f.body);
    if (bf.length >= 4) {
      o.shrug = count('shrug') / mins; o.shift = count('shift') / mins;
      const bm = pick(bf, 'bodyMove'); o.still = bm.length ? mean(bm) : null;
      o.lean = S.sense.neutralSw ? mean(pick(bf, 'sw')) / S.sense.neutralSw - 1 : null;
    }
  }
  const P = A.filter(x => x.pitch);
  if (P.length >= 6) {
    const p = P.map(x => x.pitch), m = mean(p);
    o.pitch = m; o.pitchVar = sd(p) / m;
    const j = pick(A, 'jit'); o.jitter = j.length >= 4 ? mean(j) : null;
    const s = pick(A, 'shim'); o.shimmer = s.length >= 4 ? mean(s) : null;
    o.hnr = mean(pick(P, 'hnr'));
    const tn = pick(A, 'tension'); o.tension = tn.length ? mean(tn) : null;
    const V = A.filter(x => x.voiced);
    o.loud = mean(V.map(x => x.db));
    const speechSec = V.length ? V.length * ((b - a) / 1000) / A.length : 0;
    o.rate = speechSec > 0.4 ? E.filter(e => e.type === 'syl').length / speechSec : null;
    let pauses = 0, spoke = false, silStart = null;
    for (const x of A) {
      if (x.voiced) { if (spoke && silStart != null) { const d = x.t - silStart; if (d >= 300 && d <= 3000) pauses++; } spoke = true; silStart = null; }
      else if (silStart == null) silStart = x.t;
    }
    o.pauses = pauses / mins; o.filled = count('filled') / mins;
  }
  if (seg) {
    o.latency = seg.latency;
    o.length = seg.clip ? null : A.filter(x => x.voiced).length * ((b - a) / 1000) / Math.max(1, A.length);
    const after = slice(S.events, b, b + 2500).filter(e => e.type === 'blink').length;
    o.blinkAfter = slice(S.frames, b, b + 2500).length > 10 ? after / (2.5 / 60) : null;
  }
  return o;
}

// The moment speech starts: first voiced run of 150 ms or more.
export function latency(S, a, b) {
  let run = null;
  for (const x of slice(S.audio, a, b)) {
    if (x.voiced) { run ??= x.t; if (x.t - run >= 150) return (run - a) / 1000; } else run = null;
  }
  return null;
}

// ---- Truth/lie model: Gaussian naive Bayes per cue, keeping only cues that separated this person's known answers.
export const evidenceWeight = c => Math.max({ some: 1, mixed: 0.6, none: 0.35 }[c.ev] ?? 0.5, c.rlt ? 0.8 : 0);

export function train(items) {
  const T = items.filter(i => i.kind === 'truth'), L = items.filter(i => i.kind === 'lie');
  const cues = [];
  for (const c of CUES) {
    const t = T.map(i => i.f[c.k]).filter(v => v != null), l = L.map(i => i.f[c.k]).filter(v => v != null);
    if (t.length < 2 || l.length < 2) continue;
    const mT = mean(t), mL = mean(l);
    const pooled = Math.sqrt(((sd(t) ** 2) * t.length + (sd(l) ** 2) * l.length) / (t.length + l.length));
    const s = Math.max(pooled, c.floor);
    const d = (mL - mT) / s;
    // shrink small-sample effect sizes toward zero
    const n = Math.min(t.length, l.length), dShr = d * n / (n + 3);
    // cues with little outside support need a much bigger difference before they are trusted
    const w = evidenceWeight(c);
    cues.push({ ...c, mT, mL, s, d, dShr, w, nT: t.length, nL: l.length });
  }
  const used = cues.filter(c => Math.abs(c.dShr) * c.w >= 0.35).sort((a, b) => Math.abs(b.dShr) * b.w - Math.abs(a.dShr) * a.w).slice(0, 10);
  return { cues, used, nT: T.length, nL: L.length };
}

export function predict(model, f) {
  let llr = 0; const parts = [];
  for (const c of model.used) {
    const x = f[c.k]; if (x == null) continue;
    // log-likelihood ratio of lie vs truth with shared spread, capped so one cue cannot decide alone
    const z = clamp(((x - (c.mT + c.mL) / 2) / c.s) * Math.sign(c.d) * Math.min(Math.abs(c.dShr), 2) * c.w, -2, 2);
    llr += z; parts.push({ ...c, x, z });
  }
  const k = parts.length ? 1 / Math.sqrt(parts.length) : 0; // cues overlap, so don't add them up naively
  const p = 1 / (1 + Math.exp(-llr * k * 1.2));
  return { p, parts: parts.sort((a, b) => Math.abs(b.z) - Math.abs(a.z)) };
}

// Leave-one-out: retrain without each known answer and see if the model gets it right.
export function crossCheck(items) {
  let right = 0, n = 0;
  const res = [];
  items.forEach((it, i) => {
    const m = train(items.filter((_, j) => j !== i));
    if (!m.used.length) { res.push(null); return; }
    const p = predict(m, it.f).p;
    const ok = (p >= 0.5) === (it.kind === 'lie');
    res.push({ p, ok }); right += ok; n++;
  });
  return { right, n, res };
}

// Fallback when there are no known lies: how far an answer sits from the known truths.
export function deviation(truths, f) {
  const parts = [];
  for (const c of CUES) {
    const vals = truths.map(t => t[c.k]).filter(v => v != null), x = f[c.k];
    if (vals.length < 3 || x == null) continue;
    const z = (x - mean(vals)) / Math.max(sd(vals) || 0, c.floor);
    const s = clamp(((c.two ? Math.abs(z) : z) - 0.7) / 2.5);
    parts.push({ ...c, x, z, s });
  }
  parts.sort((a, b) => b.s - a.s);
  const top = parts.slice(0, 6).map(p => p.s);
  return { p: top.length ? clamp(mean(top) * 0.7 + mean(parts.map(p => p.s)) * 0.6) : 0, parts };
}

// Binomial tail: chance of getting at least `k` of `n` right by guessing.
export function chanceOf(k, n) {
  let s = 0;
  for (let i = k; i <= n; i++) { let c = 1; for (let j = 0; j < i; j++) c = c * (n - j) / (j + 1); s += c / 2 ** n; }
  return s;
}

// Standardised difference (lie minus truth) with an approximate 95% interval.
export function effect(tVals, lVals, floor) {
  const n1 = tVals.length, n2 = lVals.length;
  if (n1 < 2 || n2 < 2) return null;
  const pooled = Math.sqrt(((sd(tVals) ** 2) * n1 + (sd(lVals) ** 2) * n2) / (n1 + n2));
  const d = (mean(lVals) - mean(tVals)) / Math.max(pooled, floor);
  const se = Math.sqrt((n1 + n2) / (n1 * n2) + d * d / (2 * (n1 + n2)));
  return { d, lo: d - 1.96 * se, hi: d + 1.96 * se, mT: mean(tVals), mL: mean(lVals), n1, n2 };
}
export { median };
