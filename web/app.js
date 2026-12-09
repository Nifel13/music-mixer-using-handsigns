// Browser port of mediapipe_tests.py: MediaPipe Hands (JS tasks-vision) + Web Audio instead of
// OpenCV + MediaPipe (Python) + pyo. Same gestures; see gestures.js for the mapping.

import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";
import { extractHands, computeControls, trackStep, pinchCenter } from "./gestures.js";

const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Same files as the Python version's audios/ folder, in alphabetical order.
const AUDIO_DIR = "../audios/";
const DEFAULT_TRACKS = [
  "Back In Black - AC_DC.mp3",
  "party 4 u - Charli xcx.mp3",
  "queen.mp3",
  "thriller.mp3",
  "zNyan Cat! [Official].mp3",
  "zdrugs.mp3",
].map((name) => ({ name, url: AUDIO_DIR + encodeURIComponent(name) }));

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");

const state = {
  playlist: [...DEFAULT_TRACKS],
  track: 0,
  lastTrackChange: -Infinity,
  swap: false,
  volume: 0.5, // SigTo(value=0.5) in the Python version
  pitch: 1,
  speed: 1,
  hands: { left: null, right: null },
  paused: false,
};

let audioCtx, audioEl, shifter, gainNode, analyser, freqData;
let landmarker = null;
let lastVideoTime = -1;

// ---------- audio ----------

async function setupAudio() {
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule(new URL("./pitch-shifter.worklet.js", import.meta.url));

  audioEl = new Audio();
  audioEl.loop = true; // SfPlayer(loop=True)
  audioEl.crossOrigin = "anonymous";
  // SfPlayer's speed resamples, so a faster track also sounds higher. Turn off the browser's
  // pitch correction to match.
  audioEl.preservesPitch = false;
  audioEl.mozPreservesPitch = false;
  audioEl.webkitPreservesPitch = false;

  const source = audioCtx.createMediaElementSource(audioEl);
  shifter = new AudioWorkletNode(audioCtx, "pitch-shifter", { outputChannelCount: [2] });
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024; // Spectrum(size=1024)
  analyser.smoothingTimeConstant = 0.6;
  freqData = new Uint8Array(analyser.frequencyBinCount);
  gainNode = audioCtx.createGain();
  gainNode.gain.value = state.volume;

  source.connect(shifter).connect(analyser).connect(gainNode).connect(audioCtx.destination);
}

function loadTrack(index) {
  const n = state.playlist.length;
  state.track = ((index % n) + n) % n;
  const t = state.playlist[state.track];
  audioEl.src = t.url;
  audioEl.playbackRate = state.speed;
  $("now-playing").textContent = t.name;
  if (!state.paused) audioEl.play().catch((e) => setStatus(`Could not play ${t.name}: ${e.message}`));
}

function applyControls() {
  if (!audioCtx) return;
  const now = audioCtx.currentTime;
  gainNode.gain.setTargetAtTime(state.volume, now, 0.15); // SigTo(time=0.5)
  shifter.parameters.get("pitch").setTargetAtTime(state.pitch, now, 0.07); // SigTo(time=0.2)
  audioEl.playbackRate = state.speed;
}

// ---------- hand tracking ----------

async function setupHands() {
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MP_MODEL, delegate },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5, // min_detection_confidence=0.5
    minTrackingConfidence: 0.5, // min_tracking_confidence=0.5
  });
  try {
    landmarker = await HandLandmarker.createFromOptions(fileset, options("GPU"));
  } catch {
    landmarker = await HandLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
}

/** Everything that happens with one detection result. Exposed on window.mixer for testing. */
function handleResult(result, nowMs = performance.now()) {
  state.hands = extractHands(result, state.swap);
  const controls = computeControls(state.hands);
  if (controls) {
    state.volume = controls.volume;
    state.pitch = controls.pitch;
    state.speed = controls.speed;
    applyControls();
    const step = trackStep(controls, nowMs, state.lastTrackChange);
    if (step !== 0) {
      state.lastTrackChange = nowMs;
      if (audioEl) loadTrack(state.track + step);
      else state.track += step;
    }
  }
  updateMeters();
  return controls;
}

function loop() {
  if (landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    handleResult(landmarker.detectForVideo(video, performance.now()));
  }
  draw();
  requestAnimationFrame(loop);
}

// ---------- drawing (draw_handline + draw_spectrum) ----------

function draw() {
  const w = video.videoWidth || canvas.clientWidth;
  const h = video.videoHeight || canvas.clientHeight;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.clearRect(0, 0, w, h);

  const { left, right } = state.hands;
  if (!left || !right) return;

  drawSpectrum(pinchCenter(left), pinchCenter(right), w, h);
  // Python colours are BGR: (255, 50, 50) is blue for the right hand, (50, 50, 255) red for the left.
  drawLine(right.index, right.thumb, "rgb(50,50,255)", w, h);
  drawLine(left.index, left.thumb, "rgb(255,50,50)", w, h);
}

function drawLine(a, b, color, w, h) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(a.x * w, a.y * h);
  ctx.lineTo(b.x * w, b.y * h);
  ctx.stroke();
}

/** Bars from the left pinch to the right pinch, mirrored up and down, following the slope. */
function drawSpectrum(from, to, w, h) {
  if (!analyser) return;
  analyser.getByteFrequencyData(freqData);

  // Spectrum(low=20, high=5000) then spectrum[::4]
  const binHz = audioCtx.sampleRate / analyser.fftSize;
  const lo = Math.ceil(20 / binHz);
  const hi = Math.floor(5000 / binHz);
  const bars = [];
  for (let k = lo; k <= hi; k += 4) bars.push(freqData[k] / 255);
  const n = bars.length;
  if (n < 2) return;

  const x0 = from.x * w, y0 = from.y * h;
  const x1 = to.x * w, y1 = to.y * h;

  ctx.save();
  ctx.globalAlpha = 0.6; // cv2.addWeighted(alpha=0.6)
  ctx.lineWidth = 2;
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const x = x0 + (x1 - x0) * t;
    const y = y0 + (y1 - y0) * t;
    const half = bars[i] * bars[i] * h * 0.3;
    ctx.strokeStyle = hsvCss(i * 2, 160 / 255, 1); // HSV hue = bar index, as in the Python
    ctx.beginPath();
    ctx.moveTo(x, y - half);
    ctx.lineTo(x, y + half);
    ctx.stroke();
  }
  ctx.restore();
}

function hsvCss(hDeg, s, v) {
  const f = (n) => {
    const k = (n + hDeg / 60) % 6;
    return Math.round(255 * (v - v * s * Math.max(0, Math.min(k, 4 - k, 1))));
  };
  return `rgb(${f(5)},${f(3)},${f(1)})`;
}

// ---------- UI ----------

function setStatus(msg) {
  $("status").textContent = msg;
}

function updateMeters() {
  $("m-volume").value = state.volume;
  $("o-volume").textContent = state.volume.toFixed(2);
  $("m-pitch").value = state.pitch;
  $("o-pitch").textContent = state.pitch.toFixed(2) + "×";
  $("m-speed").value = state.speed;
  $("o-speed").textContent = state.speed.toFixed(2) + "×";
}

function updateHandLabels() {
  document.querySelectorAll("[data-hand]").forEach((el) => {
    const side = el.dataset.hand;
    el.textContent = state.swap ? (side === "left" ? "right" : "left") : side;
  });
}

async function start() {
  const btn = $("start-btn");
  btn.disabled = true;
  try {
    setStatus("Starting audio…");
    if (!audioCtx) await setupAudio();
    await audioCtx.resume();
    loadTrack(state.track);

    setStatus("Asking for your camera…");
    await setupCamera();
    setStatus("Loading the hand-tracking model…");
    await setupHands();
    $("start-panel").classList.add("hidden");
  } catch (err) {
    console.error(err);
    const msg = err?.name === "NotAllowedError"
      ? "Camera access was blocked. The music still plays: use the buttons below, or allow the camera and try again."
      : `Something went wrong: ${err?.message ?? err}. The buttons below still work.`;
    setStatus(msg);
    btn.disabled = false;
    btn.textContent = "Try again";
  }
}

$("start-btn").addEventListener("click", start);
$("prev-btn").addEventListener("click", () => audioEl && loadTrack(state.track - 1));
$("next-btn").addEventListener("click", () => audioEl && loadTrack(state.track + 1));
$("pause-btn").addEventListener("click", () => {
  if (!audioEl) return;
  state.paused = !state.paused;
  state.paused ? audioEl.pause() : audioEl.play();
  $("pause-btn").textContent = state.paused ? "Play" : "Pause";
});
$("swap-hands").addEventListener("change", (e) => {
  state.swap = e.target.checked;
  updateHandLabels();
});
$("file-input").addEventListener("change", (e) => {
  const files = [...e.target.files];
  if (!files.length) return;
  const first = state.playlist.length;
  for (const f of files) state.playlist.push({ name: f.name, url: URL.createObjectURL(f) });
  if (audioEl) loadTrack(first);
  else state.track = first;
});
document.addEventListener("keydown", (e) => {
  if (!audioEl) return;
  if (e.key === "ArrowRight") loadTrack(state.track + 1);
  if (e.key === "ArrowLeft") loadTrack(state.track - 1);
});

updateMeters();
requestAnimationFrame(loop);

window.mixer = { state, handleResult, get audioCtx() { return audioCtx; }, get analyser() { return analyser; } };
