class TTSPlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bufferQueue = [];
    this.readOffset = 0;
    this.samplesRemaining = 0;
    this.isPlaying = false;
    this.playbackRate = 1.0;

    // OLA time-stretch parameters
    this.WIN = 1024;
    this.HOP_OUT = this.WIN >> 1;

    this.hann = new Float32Array(this.WIN);
    for (let i = 0; i < this.WIN; i++) {
      this.hann[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / this.WIN));
    }

    // Stretch output buffer: grains overlap-add here, then drain to output
    this.stretchBuf = new Float32Array(8192);
    this.stretchWrite = 0;
    this.stretchRead = 0;

    this.port.onmessage = (event) => {
      if (event.data && typeof event.data === "object") {
        if (event.data.type === "clear") {
          this.bufferQueue = [];
          this.readOffset = 0;
          this.samplesRemaining = 0;
          this.isPlaying = false;
          this.stretchWrite = 0;
          this.stretchRead = 0;
          this.stretchBuf.fill(0);
          return;
        }
        if (event.data.type === "setPlaybackRate") {
          this.playbackRate = Math.max(0.5, Math.min(2.0, event.data.rate));
          return;
        }
      }

      this.bufferQueue.push(event.data);
      this.samplesRemaining += event.data.length;
    };
  }

  peekSample(offset) {
    let pos = offset + this.readOffset;
    for (let i = 0; i < this.bufferQueue.length; i++) {
      const buf = this.bufferQueue[i];
      if (pos < buf.length) {
        return buf[pos] / 32768;
      }
      pos -= buf.length;
    }
    return 0;
  }

  consumeSamples(count) {
    let remaining = count;
    while (remaining > 0 && this.bufferQueue.length > 0) {
      const buf = this.bufferQueue[0];
      const available = buf.length - this.readOffset;
      if (remaining >= available) {
        remaining -= available;
        this.samplesRemaining -= available;
        this.bufferQueue.shift();
        this.readOffset = 0;
      } else {
        this.readOffset += remaining;
        this.samplesRemaining -= remaining;
        remaining = 0;
      }
    }
  }

  stretchAvailable() {
    return this.stretchWrite - this.stretchRead;
  }

  compactStretch() {
    if (this.stretchRead === 0) return;
    // The overlap tail extends WIN-hopOut beyond stretchWrite
    const overlapTail = this.WIN - this.HOP_OUT;
    const end = this.stretchWrite + overlapTail;
    this.stretchBuf.copyWithin(0, this.stretchRead, end);
    const shifted = end - this.stretchRead;
    this.stretchBuf.fill(0, shifted, this.stretchBuf.length);
    this.stretchWrite -= this.stretchRead;
    this.stretchRead = 0;
  }

  fillStretch(needed) {
    const rate = this.playbackRate;
    const WIN = this.WIN;
    const hopOut = this.HOP_OUT;
    const hopIn = Math.max(1, Math.round(hopOut * rate));

    while (this.stretchAvailable() < needed && this.samplesRemaining >= WIN) {
      // Compact if running low on buffer space
      if (this.stretchWrite + WIN >= this.stretchBuf.length) {
        this.compactStretch();
      }
      if (this.stretchWrite + WIN >= this.stretchBuf.length) break;

      // Overlap-add: apply Hann window and accumulate into stretch buffer
      for (let i = 0; i < WIN; i++) {
        this.stretchBuf[this.stretchWrite + i] += this.peekSample(i) * this.hann[i];
      }

      // Only hopOut new samples become "readable"; the tail [hopOut..WIN)
      // stays as pending overlap for the next grain
      this.stretchWrite += hopOut;

      // Advance input read position by hopIn (rate-adjusted)
      this.consumeSamples(hopIn);
    }
  }

  process(inputs, outputs) {
    const outputChannel = outputs[0][0];
    const len = outputChannel.length;

    if (this.samplesRemaining === 0 && this.stretchAvailable() === 0) {
      outputChannel.fill(0);
      if (this.isPlaying) {
        this.isPlaying = false;
        this.port.postMessage({ type: 'ttsPlaybackStopped' });
      }
      return true;
    }

    if (!this.isPlaying) {
      this.isPlaying = true;
      this.port.postMessage({ type: 'ttsPlaybackStarted' });
    }

    // At rate 1.0, pass through directly for zero overhead
    if (this.playbackRate === 1.0) {
      let outIdx = 0;
      // Drain any leftover stretched samples first
      while (outIdx < len && this.stretchAvailable() > 0) {
        outputChannel[outIdx++] = this.stretchBuf[this.stretchRead++];
      }
      while (outIdx < len && this.samplesRemaining > 0) {
        outputChannel[outIdx++] = this.peekSample(0);
        this.consumeSamples(1);
      }
      while (outIdx < len) outputChannel[outIdx++] = 0;
      return true;
    }

    this.fillStretch(len);

    let outIdx = 0;
    while (outIdx < len && this.stretchAvailable() > 0) {
      outputChannel[outIdx++] = this.stretchBuf[this.stretchRead++];
    }
    while (outIdx < len) outputChannel[outIdx++] = 0;

    return true;
  }
}

registerProcessor('tts-playback-processor', TTSPlaybackProcessor);
