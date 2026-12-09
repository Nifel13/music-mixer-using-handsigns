# Hand-sign music mixer, browser version

A port of `mediapipe_tests.py` that runs entirely in the browser:

| Python | Browser |
| --- | --- |
| OpenCV webcam capture + `cv2.imshow` | `getUserMedia` + `<video>` and a `<canvas>` overlay |
| MediaPipe Hands (Python) | MediaPipe Hand Landmarker (`@mediapipe/tasks-vision` 1.3.0) |
| pyo `SfPlayer` (speed, loop) | `<audio>` with `playbackRate` and `preservesPitch = false` |
| pyo `PVAnal → PVTranspose → PVSynth` | `pitch-shifter.worklet.js` (AudioWorklet) |
| pyo `SigTo` volume | `GainNode` |
| `SimpleSpectrumAnalyzer` | `AnalyserNode` (FFT 1024, 20 Hz to 5 kHz, every 4th bin) |

## Gestures (same formulas as the Python loop)

- **Volume** = distance between the two index fingertips.
- **Pitch** = left-hand index-thumb pinch distance × 5.
- **Speed** = 1 + right-hand index-thumb pinch distance.
- **Next track**: left index tip below the left thumb tip.
- **Previous track**: right index tip below the right thumb tip.
- Track changes have a 0.7 s cooldown, like the `time.sleep(0.7)` in Python.

Hands are picked by MediaPipe's Left/Right label, as in the Python code. A "Swap left and right
hands" checkbox flips them if a camera reports them the other way round.

## Running it

The page needs to be served over HTTP (camera access and ES modules do not work from `file://`).
From the repository root:

```sh
python -m http.server 8000
# then open http://localhost:8000/web/
```

The default playlist reads the MP3s from `../audios/`. Visitors can also play their own file.
To embed it in another site, use an iframe with camera permission:

```html
<iframe src="https://<host>/web/" allow="camera; autoplay" width="1000" height="900"></iframe>
```
