// Gesture mapping, ported 1:1 from mediapipe_tests.py.
// Pure functions only (no DOM, no audio), so the mapping can be checked in isolation.

export const INDEX_TIP = 8; // mp_hands.HandLandmark.INDEX_FINGER_TIP
export const THUMB_TIP = 4; // mp_hands.HandLandmark.THUMB_TIP
export const TRACK_COOLDOWN_MS = 700; // the Python loop did time.sleep(0.7) after a track change

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/**
 * Pick out index and thumb tips per hand from a HandLandmarker result.
 * Like the Python code, it goes by MediaPipe's own "Left"/"Right" label on the raw
 * (un-mirrored) camera frame. `swap` flips the two, in case a camera reports them the other way.
 */
export function extractHands(result, swap = false) {
  const hands = { left: null, right: null };
  const landmarks = result?.landmarks ?? [];
  const handedness = result?.handedness ?? result?.handednesses ?? [];
  landmarks.forEach((lm, i) => {
    const label = handedness[i]?.[0]?.categoryName;
    if (label !== "Left" && label !== "Right") return;
    let side = label === "Left" ? "left" : "right";
    if (swap) side = side === "left" ? "right" : "left";
    hands[side] = { index: lm[INDEX_TIP], thumb: lm[THUMB_TIP] };
  });
  return hands;
}

/**
 * Turn the two hands into mixer controls, same formulas as the Python loop:
 *   volume = distance between the two index fingertips        (vol.value = dist_index)
 *   pitch  = left-hand index-thumb pinch distance * 5           (pitch.transpo = dist_left * 5)
 *   speed  = 1 + right-hand index-thumb pinch distance          (sf.speed = 1 + dist_right)
 *   next   = left index tip below left thumb tip                (left_index.y > left_thumb.y)
 *   prev   = right index tip below right thumb tip              (right_index.y > right_thumb.y)
 * Returns null when both hands are not in view, so the mixer keeps its last values,
 * as the Python version did.
 */
export function computeControls(hands) {
  const { left, right } = hands;
  if (!left || !right) return null;
  return {
    volume: clamp(dist(left.index, right.index), 0, 1.5),
    pitch: clamp(dist(left.index, left.thumb) * 5, 0.25, 4),
    speed: clamp(1 + dist(right.index, right.thumb), 1, 4),
    next: left.index.y > left.thumb.y,
    prev: right.index.y > right.thumb.y,
  };
}

/** Debounces the next/prev gestures the way the Python sleep did. Returns -1, 0 or +1. */
export function trackStep(controls, now, lastChangeAt) {
  if (!controls || now - lastChangeAt < TRACK_COOLDOWN_MS) return 0;
  if (controls.next) return 1; // checked first, like the Python if-order
  if (controls.prev) return -1;
  return 0;
}

/** Midpoint of a hand's pinch, where the spectrum is anchored. */
export function pinchCenter(hand) {
  return { x: (hand.index.x + hand.thumb.x) / 2, y: (hand.index.y + hand.thumb.y) / 2 };
}
