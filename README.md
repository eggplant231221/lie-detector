# Lie detector

A browser app that tracks the face, hands, body and voice from a webcam (or a recorded video),
learns what one person looks and sounds like when they tell the truth and when they lie on
purpose, and then scores new answers against those two patterns.

Live version (once GitHub Pages is on): https://eggplant231221.github.io/lie-detector/

## How it works

1. **Calibration with known answers.** The app asks 12 questions whose answer is the same for
   everyone ("Is snow cold?"). For each, the screen says whether to tell the truth or lie on
   purpose, so the app knows which answers are true and which are lies.
2. **Personal model.** For each of 41 cues it compares the person's truths with their lies, keeps
   the cues that clearly differed, and scores new answers with a small naive Bayes model.
3. **Honest accuracy check.** Each known answer is left out in turn and predicted from the rest.
   If the model gets about half right, the person's truths and lies looked the same and scores
   on new answers mean nothing; the page says so.

## What it tracks

- **Voice:** pitch, pitch range, jitter, shimmer, harmonics-to-noise ratio, vocal tension
  (high-band energy), loudness, speaking rate (syllables), silent pauses, fillers ("uh", "um"),
  delay before answering, answer length.
- **Face:** 20 FACS action units estimated from MediaPipe's 52 blendshapes, the seven Ekman
  emotion patterns, micro-expressions (emotion flashes under half a second), smiles with and
  without the eyes, asymmetry, overall face movement (a blank, held face counts), blink rate,
  blink length, blinks right after the answer, gaze aversion, eye darting, 3D head pose.
- **Hands:** gesturing while talking, fidgeting, finger movement, touching face, nose, mouth,
  neck or hair, hand rubbing, hands out of view.
- **Body:** shoulder shrugs, posture shifts, overall stillness, leaning in or back.

The page lists the research behind every cue, with sources.

## Run it locally

The camera only works on `localhost` or over HTTPS:

    python3 -m http.server 8000
    # open http://localhost:8000

## Files

- `index.html` page and styles
- `app.js` user interface, calibration flow, chart, overlay
- `sense.js` turns tracker output and audio into per-frame measurements and events
- `model.js` window features, truth/lie model, leave-one-out check
- `research.js` cue definitions, research notes, sources, question bank
- `lib/` MediaPipe Tasks Vision 0.10.35, `models/` face, hand and pose models

## Limits

People catch lies about 54% of the time, and the behavioural cues to lying are weak. No tool,
including a polygraph, reliably detects lies. Practice lies about snow are not high-stakes lies,
and nerves on a hard true question can look like lying. Do not use this to accuse anyone.
