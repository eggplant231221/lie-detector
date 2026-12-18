// Cue definitions, what the research says about each, and the known-answer question bank.

export const SOURCES = [
  { id: 'depaulo', short: 'DePaulo et al. 2003', title: 'Cues to deception (meta-analysis of 116 studies, 158 cues)', url: 'https://smg.media.mit.edu/library/DePauloEtAl.Cues%20to%20Deception.pdf' },
  { id: 'synth', short: 'Cue meta-analyses compared, 2018', title: 'Scientific evidence and cue theories in deception research', url: 'https://ijoc.org/index.php/ijoc/article/viewFile/7838/2374' },
  { id: 'bond', short: 'Bond & DePaulo 2006', title: 'Accuracy of deception judgments (206 documents, 24,483 judges)', url: 'https://pubmed.ncbi.nlm.nih.gov/16859438/' },
  { id: 'hartwig', short: 'Hartwig & Bond 2011', title: 'Why do lie-catchers fail? A lens model meta-analysis', url: 'https://pubmed.ncbi.nlm.nih.gov/21707129/' },
  { id: 'leal', short: 'Leal & Vrij 2008', title: 'Blinking during and after lying', url: 'https://link.springer.com/doi/10.1007/s10919-008-0051-0' },
  { id: 'porter', short: 'Porter & ten Brinke 2008', title: 'Reading between the lies: facial leakage in deceptive expressions', url: 'https://www.researchgate.net/publication/5386100_Reading_Between_the_Lies' },
  { id: 'fear', short: 'Fear-expression study 2021', title: 'Catching a liar through facial expression of fear (preprint)', url: 'https://www.biorxiv.org/content/10.1101/2021.02.24.432646.full.pdf' },
  { id: 'auto', short: 'Automated facial cues 2024', title: 'Exploring facial cues: automated deception detection using AI', url: 'https://link.springer.com/article/10.1007/s00521-024-09811-x' },
  { id: 'rlt', short: 'Pérez-Rosas et al. 2015', title: 'Deception detection using real-life trial data (121 courtroom videos, hand-coded gestures; analysed here)', url: 'https://doi.org/10.1145/2818346.2820758' },
  { id: 'vrij', short: 'Vrij 2012', title: 'Eliciting cues to deception and truth: what matters are the questions asked', url: 'https://www.sciencedirect.com/science/article/abs/pii/S2211368112000320' },
];

// ch: channel. two: a change either way counts in the "differs from truth" mode.
// floor: smallest spread trusted from a few answers. live: usable in the rolling 4-second readout.
// ev: research support. 'some' = small but repeated effect, 'mixed' = inconsistent, 'none' = popular belief, little support.
export const CUES = [
  // ---------- Voice
  { k: 'pitch', ch: 'voice', name: 'Voice pitch', floor: 6, live: 1, ev: 'some', src: ['depaulo', 'synth'],
    unit: v => v.toFixed(0) + ' Hz', how: 'Average pitch of voiced speech, found by autocorrelation.',
    res: 'The steadiest vocal finding: liars speak at a slightly higher pitch (d ≈ +0.21 across studies). Small, so it needs many answers to show.' },
  { k: 'pitchVar', ch: 'voice', name: 'Pitch range', floor: 0.02, two: 1, live: 1, ev: 'mixed', src: ['synth'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'How far the pitch swings within the answer.', res: 'Some liars flatten their voice, some get more animated. Only meaningful against the same person.' },
  { k: 'jitter', ch: 'voice', name: 'Pitch tremor (jitter)', floor: 0.006, live: 1, ev: 'mixed', src: ['synth'],
    unit: v => (v * 100).toFixed(1) + '%', how: 'Frame-to-frame pitch instability while voicing.', res: 'A stress marker in voice research. No meta-analysis has tested it as a lie cue.' },
  { k: 'shimmer', ch: 'voice', name: 'Loudness tremor (shimmer)', floor: 0.03, live: 1, ev: 'mixed', src: ['synth'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Frame-to-frame loudness instability while voicing.', res: 'Like jitter, linked to stress and arousal rather than to lying itself.' },
  { k: 'hnr', ch: 'voice', name: 'Voice clarity (harmonics)', floor: 1.5, two: 1, live: 1, ev: 'mixed', src: ['synth'],
    unit: v => v.toFixed(1) + ' dB', how: 'Harmonics-to-noise ratio from the pitch autocorrelation peak. Low means breathy or hoarse.', res: 'A tight throat or dry mouth under stress can change voice quality.' },
  { k: 'tension', ch: 'voice', name: 'Vocal tension', floor: 1.5, live: 1, ev: 'some', src: ['depaulo'],
    unit: v => v.toFixed(1) + ' dB', how: 'Energy from 1 to 4 kHz compared with energy below 1 kHz. A tense voice sounds brighter and harsher.', res: 'Listeners rate liars as sounding more tense; this is one of the cues with a reliable, small effect.' },
  { k: 'loud', ch: 'voice', name: 'Loudness', floor: 2, two: 1, live: 1, ev: 'mixed', src: ['synth'],
    unit: v => v.toFixed(0) + ' dB', how: 'Average loudness of speech.', res: 'No consistent direction across studies.' },
  { k: 'rate', ch: 'voice', name: 'Speaking rate', floor: 0.4, two: 1, ev: 'none', src: ['synth'],
    unit: v => v.toFixed(1) + ' syl/s', how: 'Syllables per second, counted from peaks in the loudness envelope.', res: 'Across studies, speech rate barely differs between lies and truths (d ≈ +0.07).' },
  { k: 'pauses', ch: 'voice', name: 'Silent pauses', floor: 3, ev: 'none', src: ['synth'],
    unit: v => v.toFixed(0) + '/min', how: 'Silences of 0.3 to 3 seconds inside an answer.', res: 'Widely believed, but the pooled effect is about zero (d ≈ +0.01).' },
  { k: 'filled', ch: 'voice', name: 'Fillers ("uh", "um")', floor: 2, ev: 'none', src: ['synth'],
    unit: v => v.toFixed(0) + '/min', how: 'Steady, flat voiced sounds of a quarter second or more with no syllable beats.', res: 'Pooled effect about zero (d ≈ 0.00). Can still matter for one person.' },
  { k: 'latency', ch: 'voice', name: 'Delay before answering', floor: 0.25, ev: 'mixed', src: ['depaulo', 'synth', 'vrij'],
    unit: v => v.toFixed(2) + ' s', how: 'From the end of the question to the first sustained speech.', res: 'Near zero in the largest review (d ≈ 0.02); larger in later work (≈ 0.21). Grows when the lie must be made up on the spot.' },
  { k: 'length', ch: 'voice', name: 'Answer length', floor: 0.3, two: 1, ev: 'some', src: ['depaulo'],
    unit: v => v.toFixed(1) + ' s', how: 'Seconds of actual speech in the answer.', res: 'Liars tend to give shorter, less detailed accounts, but with yes/no questions this mostly measures hesitation and add-ons.' },

  // ---------- Eyes
  { k: 'blink', rlt: 1, rl: 'Courtroom clips: repeated eye closing in 21% of lies vs 58% of truths, the biggest difference in that data.', ch: 'face', name: 'Blinking during the answer', floor: 5, two: 1, live: 1, ev: 'some', src: ['leal', 'porter'],
    unit: v => v.toFixed(0) + '/min', how: 'Blinks per minute from the eyelid blendshapes (FACS AU45).', res: 'Liars blinked less while lying (thinking hard suppresses blinks), then more right after. Masked emotions also raised blinking.' },
  { k: 'blinkAfter', ch: 'face', name: 'Blinking just after', floor: 6, ev: 'some', src: ['leal'],
    unit: v => v.toFixed(0) + '/min', how: 'Blinks per minute in the 2.5 seconds after the answer ends.', res: 'The rebound of blinks after a lie was the clearest difference between liars and truth tellers in Leal & Vrij.' },
  { k: 'blinkDur', ch: 'face', name: 'Blink length', floor: 40, two: 1, ev: 'mixed', src: ['leal'],
    unit: v => v.toFixed(0) + ' ms', how: 'How long the eyes stay shut per blink. Long closures are sometimes called eye blocking.', res: 'Not tested well as a lie cue.' },
  { k: 'gaze', rl: 'Courtroom clips: liars looked at the questioner slightly more (67% vs 58%), not a real difference.', ch: 'face', name: 'Looking away', floor: 0.08, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Share of time the eyes point well off-centre.', res: 'The best-known "tell", yet eye contact barely differs between liars and truth tellers.' },
  { k: 'saccades', rlt: 1, rl: 'Courtroom clips: other eye movements in 62% of lies vs 28% of truths.', ch: 'face', name: 'Eye darting', floor: 8, two: 1, live: 1, ev: 'mixed', src: ['depaulo'],
    unit: v => v.toFixed(0) + '/min', how: 'Quick jumps in gaze direction.', res: 'Often claimed; little direct evidence.' },
  { k: 'widen', ch: 'face', name: 'Eyes widened (AU5)', floor: 0.03, live: 1, ev: 'mixed', src: ['fear'],
    unit: v => (v * 100).toFixed(0), how: 'Upper eyelid raised.', res: 'Part of the fear expression, which one study found more in high-stakes liars.' },
  { k: 'lidTight', ch: 'face', name: 'Lids tightened (AU7)', floor: 0.03, live: 1, ev: 'mixed', src: ['fear'],
    unit: v => (v * 100).toFixed(0), how: 'Lower eyelid pulled up and tense.', res: 'Seen in fear and anger expressions.' },

  // ---------- Brows and mouth (FACS action units)
  { k: 'browRaise', rlt: 1, rl: 'Courtroom clips: raised brows in 39% of lies vs 62% of truths.', ch: 'face', name: 'Brows raised (AU1+2)', floor: 0.03, live: 1, ev: 'some', src: ['fear', 'auto'],
    unit: v => (v * 100).toFixed(0), how: 'Inner and outer brow raise.', res: 'AU1 and AU2 were among the units that separated liars from truth tellers in a high-stakes study.' },
  { k: 'browLower', rlt: 1, rl: 'Courtroom clips: frowning brows in 30% of lies vs 12% of truths.', ch: 'face', name: 'Brows lowered (AU4)', floor: 0.03, live: 1, ev: 'some', src: ['fear'],
    unit: v => (v * 100).toFixed(0), how: 'Brows pulled down and together.', res: 'AU4 is part of the fear, anger and sadness patterns and showed up in that same study.' },
  { k: 'lipPress', ch: 'face', name: 'Lips pressed (AU24/28)', floor: 0.03, live: 1, ev: 'some', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0), how: 'Lips pressed together or sucked in.', res: 'Liars pressed their lips more than truth tellers in the 2003 review; one of the few facial cues it supported.' },
  { k: 'chin', ch: 'face', name: 'Chin raised (AU17)', floor: 0.03, live: 1, ev: 'some', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0), how: 'Chin boss pushed up, lower lip raised.', res: 'Reported as more frequent when lying in the 2003 review.' },
  { k: 'frown', rlt: 1, rl: 'Courtroom clips: lip corners down in 54% of lies vs 87% of truths.', ch: 'face', name: 'Lip corners down (AU15)', floor: 0.03, live: 1, ev: 'some', src: ['fear', 'auto'],
    unit: v => (v * 100).toFixed(0), how: 'Lip corners pulled down.', res: 'AU15 is repeatedly listed among units that differ between truth and deception.' },
  { k: 'smile', rlt: 1, rl: 'Courtroom clips: lip corners up in 34% of lies vs 12% of truths.', ch: 'face', name: 'Smiling (AU12)', floor: 0.04, two: 1, live: 1, ev: 'mixed', src: ['fear', 'porter'],
    unit: v => (v * 100).toFixed(0), how: 'Lip corners pulled up.', res: 'Smiles mask other feelings. Happiness is the easiest emotion to fake.' },
  { k: 'fakeSmile', ch: 'face', name: 'Smile without the eyes', floor: 0.06, live: 1, ev: 'mixed', src: ['porter', 'auto'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Share of smiling time with no cheek raise (AU12 without AU6), the "social" or non-Duchenne smile.', res: 'Used to spot posed smiles. Its link to lying is not established.' },
  { k: 'asym', ch: 'face', name: 'One-sided expression', floor: 0.03, live: 1, ev: 'mixed', src: ['porter'],
    unit: v => (v * 100).toFixed(0), how: 'Left–right difference in smile, dimple and brows. A one-sided lip corner is the contempt sign.', res: 'Deliberate expressions tend to be less symmetric than felt ones.' },
  { k: 'expressive', ch: 'face', name: 'Face movement overall', floor: 0.01, two: 1, live: 1, ev: 'mixed', src: ['porter', 'vrij'],
    unit: v => (v * 1000).toFixed(0), how: 'How much all 52 face measurements move. Low means a blank, held face.', res: 'Liars may hold their face still to avoid giving anything away, or overact. Compared only with the same person.' },
  { k: 'micro', ch: 'face', name: 'Micro-expressions', floor: 2, live: 1, ev: 'mixed', src: ['porter'],
    unit: v => v.toFixed(0) + '/min', how: 'A full emotion pattern that flashes on and off in under half a second.', res: 'Rare: about 2% of expressions, and truthful people showed them too. Brief, inconsistent leakage did occur in every liar at least once.' },
  { k: 'negLeak', ch: 'face', name: 'Hidden negative emotion', floor: 0.03, live: 1, ev: 'some', src: ['porter', 'fear'],
    unit: v => (v * 100).toFixed(0), how: 'Strongest of fear, sadness, anger, disgust or contempt showing on the face, above the person\'s resting face.', res: 'Negative emotions were harder to fake or hide than happiness; fear signs showed in high-stakes liars.' },
  { k: 'head', ch: 'face', name: 'Head movement', floor: 4, two: 1, live: 1, ev: 'mixed', src: ['depaulo'],
    unit: v => v.toFixed(0) + '°/s', how: 'Turning, nodding and tilting speed from the 3D head pose.', res: 'No reliable direction across studies.' },
  { k: 'headAway', rl: 'Courtroom clips: side turns of the head 2% vs 10%, not a clear difference.', ch: 'face', name: 'Head turned away', floor: 2, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => v.toFixed(0) + '°', how: 'Average angle away from the resting head position.', res: 'Like gaze aversion, believed more than supported.' },

  // ---------- Hands
  { k: 'gesture', rlt: 1, rl: 'Courtroom clips: complex hand movements in 48% of lies vs 17% of truths, the opposite of lab findings.', ch: 'hands', name: 'Talking with the hands', floor: 0.06, two: 1, live: 1, ev: 'some', src: ['depaulo', 'vrij'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Share of speaking time with the hands moving, away from the face (illustrators).', res: 'Liars tend to gesture slightly less, likely from thinking harder and controlling themselves.' },
  { k: 'fidget', ch: 'hands', name: 'Fidgeting', floor: 0.08, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => v.toFixed(2), how: 'Average hand speed, in hand-lengths per second.', res: 'A favourite folk cue that reviews do not support.' },
  { k: 'fingers', ch: 'hands', name: 'Finger movement', floor: 0.08, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => v.toFixed(2), how: 'Finger movement relative to the palm: tapping, picking, twisting.', res: 'Some studies found fewer finger movements when lying; others found none.' },
  { k: 'touch', ch: 'hands', name: 'Touching face, neck or hair', floor: 0.05, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Share of time a fingertip is on the face, nose, neck or hair.', res: 'Self-touching is linked to anxiety, not to lying as such.' },
  { k: 'mouth', ch: 'hands', name: 'Covering the mouth', floor: 0.04, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Share of time a fingertip is over the mouth.', res: 'Popular in body-language books; no research support found.' },
  { k: 'rub', ch: 'hands', name: 'Hand rubbing', floor: 0.04, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Both hands close together and moving.', res: 'An anxiety gesture; not tested well as a lie cue.' },
  { k: 'hidden', ch: 'hands', name: 'Hands out of view', floor: 0.1, two: 1, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Share of time no hand is visible.', res: 'Often claimed; not supported.' },

  // ---------- Body
  { k: 'shrug', ch: 'body', name: 'Shoulder shrugs', floor: 2, live: 1, ev: 'mixed', src: ['depaulo'],
    unit: v => v.toFixed(0) + '/min', how: 'Shoulders rising toward the ears and dropping back within 1.5 seconds.', res: 'A sign of uncertainty. Not a reliable lie cue on its own.' },
  { k: 'shift', ch: 'body', name: 'Posture shifts', floor: 2, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => v.toFixed(0) + '/min', how: 'Sudden moves of the upper body.', res: 'No overall link to lying in the 2003 review.' },
  { k: 'still', ch: 'body', name: 'Body movement', floor: 0.02, two: 1, live: 1, ev: 'mixed', src: ['vrij'],
    unit: v => v.toFixed(2), how: 'Upper-body speed in shoulder-widths per second. Low means frozen.', res: 'Liars often move less overall, a sign of effortful self-control.' },
  { k: 'lean', ch: 'body', name: 'Leaning in or back', floor: 0.03, two: 1, live: 1, ev: 'none', src: ['depaulo'],
    unit: v => (v * 100).toFixed(0) + '%', how: 'Shoulder width compared with the resting pose; wider means closer to the camera.', res: 'Not supported as a cue.' },
];

export const CHANNELS = { voice: 'Voice', face: 'Face', hands: 'Hands', body: 'Body' };

// Questions whose true answer is the same for every person.
export const QUESTIONS = [
  ['Is the sun hot?', 'Yes'], ['Do fish live in water?', 'Yes'], ['Does a week have seven days?', 'Yes'],
  ['Is snow cold?', 'Yes'], ['Do birds have feathers?', 'Yes'], ['Is ten bigger than three?', 'Yes'],
  ['Does ice melt when it gets warm?', 'Yes'], ['Is the sea salty?', 'Yes'], ['Do people need to sleep?', 'Yes'],
  ['Do cats bark?', 'No'], ['Is two plus two equal to five?', 'No'], ['Can people breathe underwater without equipment?', 'No'],
  ['Is fire cold?', 'No'], ['Is a triangle round?', 'No'], ['Do humans have three eyes?', 'No'],
  ['Is the moon made of cheese?', 'No'], ['Can a car fly by flapping its doors?', 'No'], ['Is a minute longer than an hour?', 'No'],
];

// Hand-coded behaviour in the Real-life Trial dataset: 61 deceptive and 60 truthful courtroom clips.
// Share of clips showing each behaviour, and a two-sided Fisher exact p-value. Computed for this app.
export const COURT = [
  ['Repeated eye closing', 21, 58, 0.0001], ['Lip corners down', 54, 87, 0.0002], ['Other eye movements', 62, 28, 0.0003],
  ['Complex hand movements', 48, 17, 0.0004], ['Hands moving upward', 5, 27, 0.001], ['Lip corners up', 34, 12, 0.005],
  ['Brows raised', 39, 62, 0.018], ['Brows frowning', 30, 12, 0.024], ['Both hands moving', 44, 25, 0.035],
  ['Head tilted sideways', 3, 13, 0.054], ['Head turned sideways', 2, 10, 0.061], ['Mouth open', 69, 83, 0.088],
  ['Looking at the questioner', 67, 58, 0.35], ['Smiling', 10, 15, 0.42], ['Looking down', 15, 18, 0.63], ['Looking sideways', 15, 18, 0.63], ['Scowling', 20, 23, 0.66],
];
