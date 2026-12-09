// Real-time pitch shifter, the Web Audio stand-in for pyo's PVAnal -> PVTranspose -> PVSynth chain.
//
// It is a two-tap granular delay line: two read heads sweep through a short delay buffer at a
// rate set by the pitch ratio, offset by half a window and cross-faded with complementary Hann
// gains so the sum stays at unity. This changes pitch without changing playback speed, which is
// exactly what PVTranspose did in the Python version (speed is handled by the <audio> element).

const WINDOW = 2048; // samples per grain (~46 ms at 44.1 kHz)
const BUFFER = 8192; // ring buffer length, power of two, > WINDOW
const MASK = BUFFER - 1;

class PitchShifterProcessor extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [{ name: "pitch", defaultValue: 1, minValue: 0.25, maxValue: 4, automationRate: "k-rate" }];
  }

  constructor() {
    super();
    this.rings = [];
    this.write = 0;
    this.phase = 0;
    this.wet = 0; // 0 = bypass (ratio ~ 1), 1 = fully shifted; avoids comb filtering at unity
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    const output = outputs[0];
    if (!input || input.length === 0) return true;

    const ratio = parameters.pitch[0];
    const targetWet = Math.abs(ratio - 1) < 0.01 ? 0 : 1;
    const step = (1 - ratio) / WINDOW;
    const frames = input[0].length;

    while (this.rings.length < input.length) this.rings.push(new Float32Array(BUFFER));

    let phase = this.phase;
    let write = this.write;
    let wet = this.wet;

    for (let i = 0; i < frames; i++) {
      wet += (targetWet - wet) * 0.002;
      phase += step;
      phase -= Math.floor(phase); // wrap into [0, 1)
      const phase2 = (phase + 0.5) % 1;
      const d1 = phase * WINDOW;
      const d2 = phase2 * WINDOW;
      const g1 = 0.5 - 0.5 * Math.cos(2 * Math.PI * phase);
      const g2 = 1 - g1;

      for (let c = 0; c < input.length; c++) {
        const ring = this.rings[c];
        const x = input[c][i];
        ring[write] = x;
        const shifted = g1 * readAt(ring, write - d1) + g2 * readAt(ring, write - d2);
        if (output[c]) output[c][i] = wet * shifted + (1 - wet) * x;
      }
      write = (write + 1) & MASK;
    }

    this.phase = phase;
    this.write = write;
    this.wet = wet;
    return true;
  }
}

function readAt(ring, pos) {
  const base = Math.floor(pos);
  const frac = pos - base;
  const a = ring[base & MASK];
  const b = ring[(base + 1) & MASK];
  return a + (b - a) * frac;
}

registerProcessor("pitch-shifter", PitchShifterProcessor);
