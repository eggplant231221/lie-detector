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

4. **Saved data.** Every known truth and lie is kept in the browser under the person's name, so
   the data grows each session. The page shows how lies differ from truths for each person and
   pooled across everyone, with 95% ranges. Data can be exported and imported as JSON.
5. **Videos and YouTube.** Load a video file, a direct video link or a YouTube link, then pick
   parts: known truth, known lie, or check for lies. Known parts are cut into 5-second pieces to
   learn the person's patterns; parts to check get a score and a 5-second timeline. YouTube is
   read by sharing the tab (Element Capture keeps only the player), in Chrome or Edge.
6. **Camera movement is ignored.** If the background shifts, the camera moved, so those frames are
   left out, and calibration answers with camera movement are replaced. Cues with little research
   support (looking away, fidgeting) need a much bigger difference before the model uses them.

7. **Video library.** Add any number of videos (files or links), label each one truth, lie or
   "judge it". Measurements (not the videos) are saved. A model across people, starting from the
   courtroom-study directions and adjusted by your labelled videos, judges the rest, with a
   5-second timeline per video. Its accuracy is tested by leaving each video, or each named
   person, out in turn.

Also included: an analysis of the hand-coded behaviour in the Real-life Trial dataset
(Pérez-Rosas et al. 2015, 121 courtroom clips), shown on the page and used to weigh cues.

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
- `model.js` window features, per-person truth/lie model, leave-one-out check
- `genmodel.js` model across people for whole videos in the library
- `research.js` cue definitions, research notes, sources, question bank
- `lib/` MediaPipe Tasks Vision 0.10.35, `models/` face, hand and pose models

## Limits

People catch lies about 54% of the time, and the behavioural cues to lying are weak. No tool,
including a polygraph, reliably detects lies. Practice lies about snow are not high-stakes lies,
and nerves on a hard true question can look like lying. Do not use this to accuse anyone.
