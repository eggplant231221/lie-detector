// A model across people, for whole videos: learns from videos labelled truth or lie and judges new ones.
// Only cues that mean roughly the same for everyone are used (raw pitch, loudness and voice colour depend on
// the person and the microphone, so they are left out). Each cue starts from a prior direction taken from the
// courtroom data and the research, and labelled videos pull the weights away from that prior.
import { CUES } from './research.js';

// prior weight per standard deviation, in log-odds of "lie"
const PRIOR = {
  blink: -0.6, frown: -0.6, saccades: 0.5, gesture: 0.4, browRaise: -0.35, browLower: 0.35, smile: 0.4,
  fidget: 0.15, headAway: -0.2, lipPress: 0.15, chin: 0.2, negLeak: 0.15, micro: 0.1, fakeSmile: 0.1, widen: 0.1,
  lidTight: 0.1, asym: 0.1, still: -0.1, gaze: 0, head: 0, touch: 0, mouth: 0, rub: 0, shrug: 0, shift: 0,
  expressive: 0, blinkDur: 0, pitchVar: 0, jitter: 0, shimmer: 0, pauses: 0, filled: 0, rate: 0, fingers: 0,
};
export const GEN_CUES = CUES.filter(c => c.k in PRIOR).map(c => ({ ...c, prior: PRIOR[c.k] }));

const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const sig = z => 1 / (1 + Math.exp(-z));

// Scale every cue across all videos in the library (labelled or not), so a weight means "per typical spread".
export function scaler(videos) {
  const sc = {};
  for (const c of GEN_CUES) {
    const v = videos.map(x => x.f?.[c.k]).filter(x => x != null && isFinite(x));
    if (v.length < 3) continue;
    const m = mean(v), s = Math.sqrt(mean(v.map(x => (x - m) ** 2)));
    sc[c.k] = { m, s: Math.max(s, c.floor) };
  }
  return sc;
}
const vec = (f, sc) => GEN_CUES.map(c => { const s = sc[c.k], x = f?.[c.k]; return s && x != null && isFinite(x) ? Math.max(-3, Math.min(3, (x - s.m) / s.s)) : 0; });

// Logistic regression pulled toward the prior weights (strength lam).
export function fit(train, sc, lam = 3) {
  const X = train.map(v => vec(v.f, sc)), y = train.map(v => v.label === 'lie' ? 1 : 0);
  const w0 = GEN_CUES.map(c => sc[c.k] ? c.prior : 0);
  let w = w0.slice(), b = 0;
  const nL = y.filter(Boolean).length, nT = y.length - nL;
  if (!nL || !nT) return { w, b: 0, prior: true };
  // weight the classes equally, so a library with more truths than lies is not biased toward "truth"
  const cw = y.map(t => t ? y.length / (2 * nL) : y.length / (2 * nT));
  for (let it = 0; it < 500; it++) {
    const gw = w.map((wi, j) => lam * (wi - w0[j])), lr = 0.05;
    let gb = 0;
    X.forEach((x, i) => {
      const e = (sig(b + x.reduce((s, xi, j) => s + xi * w[j], 0)) - y[i]) * cw[i];
      gb += e; x.forEach((xi, j) => { gw[j] += e * xi; });
    });
    w = w.map((wi, j) => wi - lr * gw[j] / Math.max(1, X.length / 4));
    b -= lr * gb / Math.max(1, X.length / 4);
  }
  return { w, b, prior: false };
}
export function judge(model, sc, f) {
  const x = vec(f, sc);
  const z = model.b + x.reduce((s, xi, j) => s + xi * model.w[j], 0);
  const parts = GEN_CUES.map((c, j) => ({ ...c, x: f?.[c.k], z: x[j], push: x[j] * model.w[j] })).filter(p => p.x != null && Math.abs(p.push) > 0.05)
    .sort((a, b) => Math.abs(b.push) - Math.abs(a.push));
  return { p: sig(z), parts };
}

// Build the model from the library and test it honestly: each labelled video (or each person's videos,
// when names are given) is left out in turn and judged by a model trained on the rest.
export function buildGeneral(videos) {
  const done = videos.filter(v => v.f), labelled = done.filter(v => v.label === 'truth' || v.label === 'lie');
  const sc = scaler(done);
  const nT = labelled.filter(v => v.label === 'truth').length, nL = labelled.length - nT;
  const trained = nT >= 2 && nL >= 2;
  const model = trained ? fit(labelled, sc) : { w: GEN_CUES.map(c => sc[c.k] ? c.prior : 0), b: 0, prior: true };
  const loo = new Map();
  if (trained) {
    for (const v of labelled) {
      const out = v.person ? labelled.filter(o => o.person !== v.person) : labelled.filter(o => o !== v);
      const m = fit(out, sc);
      const p = judge(m, sc, v.f).p;
      loo.set(v.id, { p, ok: (p >= 0.5) === (v.label === 'lie') });
    }
  } else {
    // with no training, still report how the prior alone does on whatever is labelled
    for (const v of labelled) { const p = judge(model, sc, v.f).p; loo.set(v.id, { p, ok: (p >= 0.5) === (v.label === 'lie') }); }
  }
  const right = [...loo.values()].filter(r => r.ok).length;
  const weights = GEN_CUES.map((c, j) => ({ ...c, w: model.w[j] })).filter(c => sc[c.k] && Math.abs(c.w) > 0.05).sort((a, b) => Math.abs(b.w) - Math.abs(a.w));
  return { sc, model, trained, nT, nL, loo, right, n: loo.size, weights, count: done.length };
}
