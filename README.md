# Lie detector

A browser app that reads stress cues from the voice, face and hands together, either live from a
webcam and microphone or from an uploaded video. It scores each answer against the person's own
calm baseline.

Everything runs on the device. Face and hand tracking use MediaPipe Tasks Vision 0.10.35 (in `lib/`,
with the models in `models/`), and voice analysis uses the Web Audio API.

## Run it

The camera only works on `localhost` or over HTTPS, so serve the folder rather than opening the file:

    python3 -m http.server 8000
    # then open http://localhost:8000

It also works as is on any static host with HTTPS, such as GitHub Pages.

## Use it

1. Press **Use camera and mic**, or **Upload a video**.
2. Press **Record baseline** and answer easy, true questions for 20 seconds.
3. Type a question, press **Start answer**, ask it, then press **Finish answer**.

## Limits

No tool can reliably detect lies, and that includes polygraphs. These cues also rise with nerves,
effort and surprise in people telling the truth. A high score only means the answer looked
different from the baseline.
