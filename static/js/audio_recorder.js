/**
 * audio_recorder.js - Reliable 16 kHz Mono PCM-16 WAV Recorder & Live Waveform Visualizer
 * Ported from Krishna Vamsi's BiFed-S VoiceModule (useAudioRecorder.ts) with:
 *   - Explicit AudioContext.resume() for Chromium/Edge autoplay rules
 *   - Device selection support (e.g., switch between Bluetooth Hands-Free & Realtek mic)
 *   - Strict constraint fallback ({ audio: true }) for Windows mic drivers
 *   - Automatic MediaRecorder + decodeAudioData fallback if ScriptProcessorNode captures 0 samples
 *   - Live peak/RMS diagnostics returned with every recording
 */
class BiFedAudioRecorder {
  constructor(options = {}) {
    this.targetSampleRate = options.targetSampleRate || 16000;
    this.deviceId = options.deviceId || null;
    this.onLevel = options.onLevel || (() => {});
    this.onDuration = options.onDuration || (() => {});
    this.waveformCanvas = options.waveformCanvas || null;

    this.stream = null;
    this.audioCtx = null;
    this.analyser = null;
    this.processor = null;
    this.source = null;
    this.muteGain = null;
    this.mediaRecorder = null;
    this.mrChunks = [];
    this.pcmChunks = [];
    this.isRecording = false;
    this._aborted = false;
    this.startTime = 0;
    this.durationTimer = null;
    this.animFrame = null;
    this._inputSampleRate = 48000;
  }

  static async listInputDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === "audioinput");
    } catch (_) {
      return [];
    }
  }

  async start() {
    if (this.isRecording) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Browser microphone API unavailable. Open via http://127.0.0.1:8000 or https://.");
    }

    // Cancel speech synthesis before opening mic so TTS never leaks into recording
    if (window.speechSynthesis) {
      try { window.speechSynthesis.cancel(); } catch (_) {}
    }

    this.pcmChunks = [];
    this.mrChunks = [];
    this._aborted = false;

    // For biometric anti-spoofing (AASIST) and speaker verification (ECAPA-TDNN),
    // request raw linear audio with echoCancellation, noiseSuppression, and
    // autoGainControl ALL explicitly false to avoid WebRTC spectral distortion
    // that AASIST classifies as synthetic/replay spoof.
    const audioConstraints = {
      channelCount: { ideal: 1 },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    };
    if (this.deviceId) {
      audioConstraints.deviceId = { exact: this.deviceId };
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints, video: false });
    } catch (err) {
      // Retry with minimal constraints for strict Bluetooth/Windows audio drivers
      if (err && (err.name === "OverconstrainedError" || err.name === "TypeError")) {
        const fallback = this.deviceId ? { audio: { deviceId: { ideal: this.deviceId } } } : { audio: true };
        this.stream = await navigator.mediaDevices.getUserMedia({ ...fallback, video: false });
      } else {
        throw err;
      }
    }

    const track = this.stream.getAudioTracks()[0];
    if (this._aborted) {
      this.cleanup();
      return;
    }
    this._trackLabel = track ? track.label : "Unknown Microphone";

    // Start MediaRecorder in parallel as a rock-solid backup encoder
    if (typeof MediaRecorder !== "undefined") {
      try {
        const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : (MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "");
        this.mediaRecorder = mime
          ? new MediaRecorder(this.stream, { mimeType: mime, audioBitsPerSecond: 128000 })
          : new MediaRecorder(this.stream);
        this.mediaRecorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) this.mrChunks.push(ev.data);
        };
        this.mediaRecorder.start(200);
      } catch (_) {
        this.mediaRecorder = null;
      }
    }

    // Web Audio graph for live waveform + direct raw PCM capture
    // Prefer native 16 kHz AudioContext (exact match to Krishna's VoiceModule & AASIST)
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      try {
        this.audioCtx = new AudioCtx({ sampleRate: this.targetSampleRate });
      } catch (_) {
        this.audioCtx = new AudioCtx();
      }
      if (this.audioCtx.state === "suspended") {
        try { await this.audioCtx.resume(); } catch (_) {}
      }
      if (this._aborted) {
        this.cleanup();
        return;
      }
      this._inputSampleRate = this.audioCtx.sampleRate || 48000;

      this.source = this.audioCtx.createMediaStreamSource(this.stream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 1024;
      this.source.connect(this.analyser);

      if (this.audioCtx.createScriptProcessor) {
        this.processor = this.audioCtx.createScriptProcessor(4096, 1, 1);
        this.processor.onaudioprocess = (ev) => {
          if (!this.isRecording) return;
          const ch = ev.inputBuffer.getChannelData(0);
          this.pcmChunks.push(new Float32Array(ch));
        };
        this.source.connect(this.processor);
        this.muteGain = this.audioCtx.createGain();
        this.muteGain.gain.value = 0;
        this.processor.connect(this.muteGain);
        this.muteGain.connect(this.audioCtx.destination);
      }
    }

    this.isRecording = true;
    this.startTime = Date.now();
    this.durationTimer = setInterval(() => {
      this.onDuration((Date.now() - this.startTime) / 1000);
    }, 100);
    this._drawLoop();
  }

  async stop() {
    if (!this.isRecording) return null;
    this.isRecording = false;
    if (this.durationTimer) { clearInterval(this.durationTimer); this.durationTimer = null; }
    if (this.animFrame) { cancelAnimationFrame(this.animFrame); this.animFrame = null; }

    const elapsedSec = Math.max(0.0, (Date.now() - this.startTime) / 1000);
    const trackLabel = this._trackLabel || "Default Mic";

    // Stop MediaRecorder cleanly and wait for final chunk
    const mrBlob = await this._stopMediaRecorder();

    // Primary path: direct PCM chunks from ScriptProcessorNode
    let samples = this._mergeChunks(this.pcmChunks);
    let srcRate = this._inputSampleRate || 48000;
    let sourcePath = "webaudio_pcm";

    // Fallback path: decode MediaRecorder blob if PCM chunks were empty or ultra-short
    if (samples.length < srcRate * 0.25 && mrBlob && mrBlob.size > 0) {
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const decCtx = this.audioCtx && this.audioCtx.state !== "closed" ? this.audioCtx : new AudioCtx();
        const arrBuf = await mrBlob.arrayBuffer();
        const decoded = await decCtx.decodeAudioData(arrBuf.slice(0));
        samples = this._downmixMono(decoded);
        srcRate = decoded.sampleRate;
        sourcePath = "mediarecorder_decoded";
        if (decCtx !== this.audioCtx) {
          try { await decCtx.close(); } catch (_) {}
        }
      } catch (decErr) {
        this.cleanup();
        return {
          blob: mrBlob,
          durationSec: elapsedSec,
          sampleRate: srcRate,
          peak: 0,
          rms: 0,
          trackLabel,
          sourcePath: "mediarecorder_raw",
        };
      }
    }

    // Preserve native sample rate when != 16 kHz so the backend uses anti-aliased
    // scipy.signal.resample_poly instead of aliasing-prone linear resampling in JS
    // (aliasing distortion triggers AASIST false-spoof detections).
    const outRate = srcRate;
    const { peak, rms } = this._measureSignal(samples);
    const wavBlob = this._encodeWavPcm16(samples, outRate);
    const durationSec = samples.length > 0 ? samples.length / outRate : elapsedSec;

    this.cleanup();
    return {
      blob: wavBlob,
      durationSec,
      sampleRate: outRate,
      peak,
      rms,
      trackLabel,
      sourcePath,
    };
  }

  _stopMediaRecorder() {
    return new Promise((resolve) => {
      if (!this.mediaRecorder || this.mediaRecorder.state === "inactive") {
        resolve(this.mrChunks.length ? new Blob(this.mrChunks, { type: "audio/webm" }) : null);
        return;
      }
      const mr = this.mediaRecorder;
      mr.onstop = () => {
        const type = mr.mimeType || "audio/webm";
        resolve(this.mrChunks.length ? new Blob(this.mrChunks, { type }) : null);
      };
      try { mr.stop(); } catch (_) { resolve(null); }
    });
  }

  cleanup() {
    this._aborted = true;
    this.isRecording = false;
    if (this.durationTimer) { clearInterval(this.durationTimer); this.durationTimer = null; }
    if (this.animFrame) { cancelAnimationFrame(this.animFrame); this.animFrame = null; }
    try { if (this.mediaRecorder && this.mediaRecorder.state !== "inactive") this.mediaRecorder.stop(); } catch (_) {}
    try { if (this.processor) { this.processor.disconnect(); this.processor.onaudioprocess = null; } } catch (_) {}
    try { if (this.muteGain) this.muteGain.disconnect(); } catch (_) {}
    try { if (this.source) this.source.disconnect(); } catch (_) {}
    try { if (this.analyser) this.analyser.disconnect(); } catch (_) {}
    try { if (this.audioCtx && this.audioCtx.state !== "closed") this.audioCtx.close(); } catch (_) {}
    if (this.stream) {
      this.stream.getTracks().forEach((t) => { try { t.stop(); } catch (_) {} });
      this.stream = null;
    }
    this.mediaRecorder = null;
    this.processor = null;
    this.muteGain = null;
    this.source = null;
    this.analyser = null;
    this.audioCtx = null;
    this.onLevel(0);
  }

  _drawLoop() {
    if (!this.isRecording || !this.analyser) return;
    const timeData = new Uint8Array(this.analyser.fftSize);
    this.analyser.getByteTimeDomainData(timeData);

    let sumSq = 0;
    for (let i = 0; i < timeData.length; i++) {
      const v = (timeData[i] - 128) / 128;
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / timeData.length);
    this.onLevel(Math.min(1, rms * 5.0));

    if (this.waveformCanvas) {
      const canvas = this.waveformCanvas;
      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#f1f5f9";
      ctx.fillRect(0, 0, w, h);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = rms > 0.01 ? "#0284c7" : "#94a3b8";
      ctx.beginPath();
      const slice = w / timeData.length;
      for (let i = 0; i < timeData.length; i++) {
        const y = (timeData[i] / 255) * h;
        if (i === 0) ctx.moveTo(0, y);
        else ctx.lineTo(i * slice, y);
      }
      ctx.stroke();
    }

    this.animFrame = requestAnimationFrame(() => this._drawLoop());
  }

  _downmixMono(audioBuffer) {
    const nCh = audioBuffer.numberOfChannels;
    const len = audioBuffer.length;
    if (nCh === 1) return new Float32Array(audioBuffer.getChannelData(0));
    const out = new Float32Array(len);
    for (let ch = 0; ch < nCh; ch++) {
      const data = audioBuffer.getChannelData(ch);
      for (let i = 0; i < len; i++) out[i] += data[i] / nCh;
    }
    return out;
  }

  _mergeChunks(chunks) {
    let total = 0;
    for (const c of chunks) total += c.length;
    const out = new Float32Array(total);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    return out;
  }

  _measureSignal(samples) {
    if (!samples.length) return { peak: 0, rms: 0 };
    let peak = 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const a = Math.abs(samples[i]);
      if (a > peak) peak = a;
      sumSq += samples[i] * samples[i];
    }
    return { peak, rms: Math.sqrt(sumSq / samples.length) };
  }

  _resampleLinear(samples, inRate, outRate) {
    if (!samples.length || inRate === outRate) return samples;
    const ratio = inRate / outRate;
    const outLen = Math.round(samples.length / ratio);
    const result = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const orig = i * ratio;
      const i1 = Math.floor(orig);
      const i2 = Math.min(i1 + 1, samples.length - 1);
      const frac = orig - i1;
      result[i] = samples[i1] * (1 - frac) + samples[i2] * frac;
    }
    return result;
  }

  _encodeWavPcm16(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }
}

window.BiFedAudioRecorder = BiFedAudioRecorder;
