(function() {
  // === Enhanced Console Logging ===
  const originalLog = console.log.bind(console);
  console.log = (...args) => {
    const now = new Date();
    const hh = String(now.getHours()).padStart(2, '0');
    const mm = String(now.getMinutes()).padStart(2, '0');
    const ss = String(now.getSeconds()).padStart(2, '0');
    const ms = String(now.getMilliseconds()).padStart(3, '0');
    originalLog(`[${hh}:${mm}:${ss}.${ms}]`, ...args);
  };
})();

// === DOM References ===
const idleContent = document.getElementById('idleContent');
const userContent = document.getElementById('userContent');
const userText = document.getElementById('userText');
const aiContent = document.getElementById('aiContent');
const aiTopic = document.getElementById('aiTopic');
const aiDetail = document.getElementById('aiDetail');
const voiceOrb = document.getElementById('voiceOrb');
const orbIcon = document.getElementById('orbIcon');
const micBtn = document.getElementById('micBtn');
const micIcon = document.getElementById('micIcon');
const micRing1 = document.getElementById('micRing1');
const micRing2 = document.getElementById('micRing2');
const stopBtn = document.getElementById('stopBtn');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const waveform = document.getElementById('waveform');
const timelineBtn = document.getElementById('timelineBtn');
const timelineOverlay = document.getElementById('timelineOverlay');
const timelinePanel = document.getElementById('timelinePanel');
const timelineCloseBtn = document.getElementById('timelineCloseBtn');
const timelineBody = document.getElementById('timelineBody');
const timelineEmpty = document.getElementById('timelineEmpty');
const detailOverlay = document.getElementById('detailOverlay');
const detailModal = document.getElementById('detailModal');
const detailCloseBtn = document.getElementById('detailCloseBtn');
const detailBody = document.getElementById('detailBody');
const copyBtn = document.getElementById('copyBtn');
const clearBtn = document.getElementById('clearBtn');
const toast = document.getElementById('toast');
const screenLayer = document.getElementById('screenLayer');
const meaningValue = document.getElementById('meaningValue');
const actionValue = document.getElementById('actionValue');
const progressValue = document.getElementById('progressValue');
const speedSlider = document.getElementById('speedSlider');

// === State ===
let socket = null;
let audioContext = null;
let mediaStream = null;
let micWorkletNode = null;
let ttsWorkletNode = null;
let isTTSPlaying = false;
let ignoreIncomingTTS = false;
let isConnected = false;
let isSessionEnded = false;

// Track what's being displayed
let displayState = 'idle'; // 'idle' | 'user-speaking' | 'ai-speaking' | 'processing'
let lastUserText = '';
let lastAiFullText = '';

// === WebSocket Reconnection ===
let wsReconnectAttempts = 0;
const WS_MAX_RECONNECT_ATTEMPTS = 5;
const WS_RECONNECT_BASE_DELAY = 1000;  // 1s initial, doubles each attempt
const WS_RECONNECT_MAX_DELAY = 30000;   // 30s max
let wsReconnectTimer = null;
let wsIntentionallyClosed = false;
let heartbeatInterval = null;
const HEARTBEAT_INTERVAL_MS = 15000;    // Ping every 15s
let lastPongTime = 0;
const HEARTBEAT_TIMEOUT_MS = 10000;     // Reconnect if no pong in 10s
let heartbeatTimeoutCheck = null;

// Audio Batching Setup
const BATCH_SAMPLES = 2048;
const HEADER_BYTES = 8;
const FRAME_BYTES = BATCH_SAMPLES * 2;
const MESSAGE_BYTES = HEADER_BYTES + FRAME_BYTES;

const bufferPool = [];
let batchBuffer = null;
let batchView = null;
let batchInt16 = null;
let batchOffset = 0;

function initBatch() {
  if (!batchBuffer) {
    batchBuffer = bufferPool.pop() || new ArrayBuffer(MESSAGE_BYTES);
    batchView = new DataView(batchBuffer);
    batchInt16 = new Int16Array(batchBuffer, HEADER_BYTES);
    batchOffset = 0;
  }
}

function flushBatch() {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    batchBuffer = null;
    batchView = null;
    batchInt16 = null;
    batchOffset = 0;
    return;
  }
  const ts = Date.now() & 0xFFFFFFFF;
  batchView.setUint32(0, ts, false);
  const flags = isTTSPlaying ? 1 : 0;
  batchView.setUint32(4, flags, false);
  socket.send(batchBuffer);
  bufferPool.push(batchBuffer);
  batchBuffer = null;
}

function flushRemainder() {
  if (batchOffset > 0) {
    for (let i = batchOffset; i < BATCH_SAMPLES; i++) {
      batchInt16[i] = 0;
    }
    flushBatch();
  }
}

// === Audio Context ===
function initAudioContext() {
  if (!audioContext) {
    audioContext = new AudioContext();
  }
}

function base64ToInt16Array(b64) {
  const raw = atob(b64);
  const buf = new ArrayBuffer(raw.length);
  const view = new Uint8Array(buf);
  for (let i = 0; i < raw.length; i++) {
    view[i] = raw.charCodeAt(i);
  }
  return new Int16Array(buf);
}

// === Mic Capture ===
async function startRawPcmCapture() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: { ideal: 24000 },
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true
      }
    });
    mediaStream = stream;
    initAudioContext();
    if (audioContext.state === 'suspended') {
      await audioContext.resume();
    }
    await audioContext.audioWorklet.addModule('/static/pcmWorkletProcessor.js');
    micWorkletNode = new AudioWorkletNode(audioContext, 'pcm-worklet-processor');

    micWorkletNode.port.onmessage = ({ data }) => {
      const incoming = new Int16Array(data);
      let read = 0;
      while (read < incoming.length) {
        initBatch();
        const toCopy = Math.min(incoming.length - read, BATCH_SAMPLES - batchOffset);
        batchInt16.set(incoming.subarray(read, read + toCopy), batchOffset);
        batchOffset += toCopy;
        read += toCopy;
        if (batchOffset === BATCH_SAMPLES) {
          flushBatch();
        }
      }
    };

    const source = audioContext.createMediaStreamSource(stream);
    source.connect(micWorkletNode);
    micWorkletNode.connect(audioContext.destination);
    setStatus('connected', 'Listening...');
    waveform.classList.add('active');
  } catch (err) {
    setStatus('', 'Mic access denied');
    console.error(err);
  }
}

// === TTS Playback ===
async function setupTTSPlayback() {
  await audioContext.audioWorklet.addModule('/static/ttsPlaybackProcessor.js');
  ttsWorkletNode = new AudioWorkletNode(audioContext, 'tts-playback-processor');

  ttsWorkletNode.port.onmessage = (event) => {
    const { type } = event.data;
    if (type === 'ttsPlaybackStarted') {
      if (!isTTSPlaying && socket && socket.readyState === WebSocket.OPEN) {
        isTTSPlaying = true;
        setStatus('processing', 'Speaking...');
        setDisplayState('ai-speaking');
        document.body.classList.add('is-speaking');
        waveform.classList.add('active');
        socket.send(JSON.stringify({ type: 'tts_start' }));
      }
    } else if (type === 'ttsPlaybackStopped') {
      if (isTTSPlaying && socket && socket.readyState === WebSocket.OPEN) {
        isTTSPlaying = false;
        document.body.classList.remove('is-speaking');
        if (isConnected) {
          setStatus('connected', 'Listening...');
          setDisplayState('idle');
        }
        waveform.classList.remove('active');
        socket.send(JSON.stringify({ type: 'tts_stop' }));
      }
    }
  };
  ttsWorkletNode.connect(audioContext.destination);
}

// === Cleanup ===
function cleanupAudio() {
  if (micWorkletNode) { micWorkletNode.disconnect(); micWorkletNode = null; }
  if (ttsWorkletNode) { ttsWorkletNode.disconnect(); ttsWorkletNode = null; }
  if (audioContext) { audioContext.close(); audioContext = null; }
  if (mediaStream) { mediaStream.getAudioTracks().forEach(t => t.stop()); mediaStream = null; }
  waveform.classList.remove('active');
}

// === Display State Management ===
function setDisplayState(state) {
  const prev = displayState;
  displayState = state;

  // Hide all content sections first
  idleContent.classList.add('hidden');
  userContent.classList.add('hidden');
  aiContent.classList.add('hidden');

  // Remove body state classes for speaking
  document.body.classList.remove('is-speaking');

  switch (state) {
    case 'idle':
      idleContent.classList.remove('hidden');
      setOrbIcon('mic');
      break;

    case 'user-speaking':
      userContent.classList.remove('hidden');
      setOrbIcon('mic');
      break;

    case 'processing':
      userContent.classList.remove('hidden');
      // Keep showing the last user text while processing
      setOrbIcon('processing');
      break;

    case 'ai-speaking':
      aiContent.classList.remove('hidden');
      document.body.classList.add('is-speaking');
      setOrbIcon('speaker');
      break;
  }
}

function setOrbIcon(type) {
  switch (type) {
    case 'mic':
      orbIcon.innerHTML = `
        <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>
        <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
        <line x1="12" x2="12" y1="19" y2="22"/>
      `;
      break;
    case 'speaker':
      orbIcon.innerHTML = `
        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
        <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
        <path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>
      `;
      break;
    case 'processing':
      orbIcon.innerHTML = `
        <circle cx="12" cy="12" r="0" fill="currentColor" opacity="0.5">
          <animate attributeName="r" values="0;6;0" dur="1.2s" repeatCount="indefinite"/>
          <animate attributeName="opacity" values="0.5;0;0.5" dur="1.2s" repeatCount="indefinite"/>
        </circle>
        <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" opacity="0.3"/>
        <path d="M19 10v2a7 7 0 0 1-14 0v-2" opacity="0.3"/>
      `;
      break;
  }
}

/**
 * Extract a short topic summary from the AI's full response.
 * Takes the first sentence (up to first period/question mark/exclamation),
 * truncated to ~60 characters if needed.
 */
function extractAiSummary(fullText) {
  if (!fullText || !fullText.trim()) return '';

  let text = fullText.trim();

  // Remove any thinking tags that might be present
  text = text.replace(/<think[^>]*>[\s\S]*?<\/think>/gi, '').trim();
  text = text.replace(/<\/?think>/gi, '').trim();
  // Remove emotion tags
  text = text.replace(/<[^>]+>/g, '').trim();
  // Clean up whitespace
  text = text.replace(/\s+/g, ' ').trim();

  if (!text) return '';

  // Try to get the first complete sentence
  const sentenceEnders = /[.!?]\s/;
  const match = text.match(/^[^.!?]*[.!?]/);
  let summary = match ? match[0].trim() : text;

  // Truncate if still too long (keep some words, not cut mid-word)
  const maxLen = 65;
  if (summary.length > maxLen) {
    const truncated = summary.substring(0, maxLen);
    // Find last space to avoid cutting mid-word
    const lastSpace = truncated.lastIndexOf(' ');
    summary = (lastSpace > 0 ? truncated.substring(0, lastSpace) : truncated) + '...';
  }

  return summary;
}

/**
 * Extract a one-line detail from the AI's response (slightly longer context).
 */
function extractAiDetail(fullText) {
  if (!fullText || !fullText.trim()) return '';

  let text = fullText.trim();
  // Remove tags
  text = text.replace(/<think[^>]*>[\s\S]*?<\/think>/gi, '').trim();
  text = text.replace(/<\/?think>/gi, '').trim();
  text = text.replace(/<[^>]+>/g, '').trim();
  text = text.replace(/\s+/g, ' ').trim();

  if (!text) return '';

  // Get text after the first sentence
  const firstSentenceEnd = text.search(/[.!?]\s/);
  if (firstSentenceEnd > -1) {
    const rest = text.substring(firstSentenceEnd + 2).trim();
    if (rest.length > 0) {
      const maxLen = 120;
      if (rest.length > maxLen) {
        const truncated = rest.substring(0, maxLen);
        const lastSpace = truncated.lastIndexOf(' ');
        return (lastSpace > 0 ? truncated.substring(0, lastSpace) : truncated) + '...';
      }
      return rest;
    }
  }

  return '';
}

function escapeHtml(str) {
  return (str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// === Status Management ===
function setStatus(state, text) {
  statusDot.className = 'brand-dot';
  statusText.className = 'status-text';

  if (state === 'recording') {
    statusDot.classList.add('recording');
    statusText.classList.add('recording');
    document.body.classList.add('is-recording');
    micBtn.classList.add('recording');
    micRing1.classList.add('pulse-1');
    micRing2.classList.add('pulse-2');
  } else if (state === 'connected') {
    statusDot.classList.add('connected');
    statusText.classList.add('connected');
    document.body.classList.remove('is-recording');
    micBtn.classList.remove('recording');
    micBtn.classList.add('connected');
    micRing1.classList.remove('pulse-1');
    micRing2.classList.remove('pulse-2');
  } else if (state === 'processing') {
    statusDot.classList.add('processing');
    statusText.classList.add('processing');
    document.body.classList.remove('is-recording');
    micBtn.classList.remove('recording');
    micRing1.classList.remove('pulse-1');
    micRing2.classList.remove('pulse-2');
  } else {
    document.body.classList.remove('is-recording');
    micBtn.classList.remove('recording');
    micBtn.classList.remove('connected');
    micRing1.classList.remove('pulse-1');
    micRing2.classList.remove('pulse-2');
  }

  statusText.textContent = text;
}

function showToast(message) {
  toast.textContent = message;
  toast.classList.add('visible');
  setTimeout(() => toast.classList.remove('visible'), 2500);
}

// === WebSocket Message Handler ===
function handleJSONMessage({ type, content }) {
  if (type === 'partial_user_request') {
    // User is speaking - hide screen layer, show their text in real-time
    screenLayer.classList.remove('visible');
    const text = content?.trim() || '';
    if (text) {
      lastUserText = text;
      userText.textContent = text;
      userText.classList.add('typing');
      setDisplayState('user-speaking');
      document.body.classList.remove('is-speaking');
      // Mark as recording state on the orb
      if (!document.body.classList.contains('is-recording')) {
        setStatus('connected', 'Listening...');
      }
    } else {
      // No text yet, show idle or keep last state
      if (displayState === 'user-speaking') {
        setDisplayState('idle');
      }
    }
    return;
  }

  if (type === 'final_user_request') {
    // User finished speaking - show final text, prepare for AI response
    const text = content?.trim() || '';
    if (text) {
      lastUserText = text;
      userText.textContent = text;
      userText.classList.remove('typing');
      setDisplayState('processing');
      setStatus('processing', 'Thinking...');
    }
    return;
  }

  if (type === 'partial_assistant_answer') {
    // AI is generating text - show a SHORT summary, not the full text
    const text = content?.trim() || '';
    if (text) {
      lastAiFullText = text;
      const summary = extractAiSummary(text);
      const detail = extractAiDetail(text);
      aiTopic.textContent = summary;
      if (detail) {
        aiDetail.textContent = detail;
        aiDetail.classList.remove('hidden');
      } else {
        aiDetail.classList.add('hidden');
      }
      // Switch to AI speaking display (will also be triggered by ttsPlaybackStarted)
      if (displayState !== 'ai-speaking') {
        setDisplayState('ai-speaking');
      }
    }
    return;
  }

  if (type === 'final_assistant_answer') {
    // AI finished - update with final summary
    const text = content?.trim() || '';
    if (text) {
      lastAiFullText = text;
      const summary = extractAiSummary(text);
      const detail = extractAiDetail(text);
      aiTopic.textContent = summary;
      if (detail) {
        aiDetail.textContent = detail;
        aiDetail.classList.remove('hidden');
      } else {
        aiDetail.classList.add('hidden');
      }
    }
    // The display will go back to idle when TTS playback stops
    return;
  }

  if (type === 'tts_chunk') {
    if (ignoreIncomingTTS) return;
    const int16Data = base64ToInt16Array(content);
    if (ttsWorkletNode) {
      ttsWorkletNode.port.postMessage(int16Data);
    }
    return;
  }

  if (type === 'tts_interruption') {
    if (ttsWorkletNode) {
      ttsWorkletNode.port.postMessage({ type: 'clear' });
    }
    isTTSPlaying = false;
    ignoreIncomingTTS = false;
    document.body.classList.remove('is-speaking');
    waveform.classList.remove('active');
    if (isConnected) setDisplayState('idle');
    return;
  }

  if (type === 'stop_tts') {
    if (ttsWorkletNode) {
      ttsWorkletNode.port.postMessage({ type: 'clear' });
    }
    isTTSPlaying = false;
    ignoreIncomingTTS = true;
    document.body.classList.remove('is-speaking');
    waveform.classList.remove('active');
    if (isConnected) setDisplayState('idle');
    console.log('TTS playback stopped (stop_tts)');
    socket.send(JSON.stringify({ type: 'tts_stop' }));
    return;
  }

  if (type === 'no_input_followup') {
    // LifeOS is auto-following up because the user didn't respond
    console.log('No-input follow-up triggered by server');
    setDisplayState('processing');
    setStatus('processing', 'Following up...');
    return;
  }

  if (type === 'screen_layer_update') {
    if (content && typeof content === 'object') {
      if (content.show === true || content.show === 'yes') {
        // Update the card values immediately (but hidden)
        if (content.meaning) meaningValue.textContent = content.meaning;
        if (content.action) actionValue.textContent = content.action;
        if (content.progress) progressValue.textContent = content.progress;
        // Fade in after a delay (default 500ms, can be overridden by server)
        const fadeDelay = content._fade_delay || 500;
        setTimeout(() => {
          screenLayer.classList.add('visible');
        }, fadeDelay);
      } else {
        // Hide context map — LLM decided this exchange isn't relevant
        screenLayer.classList.remove('visible');
      }
    }
    return;
  }

  if (type === 'session_ended') {
    // LifeOS terminated the session — stop listening
    handleSessionEnded();
    return;
  }
}

// === Heartbeat / Keep-Alive ===
function startHeartbeat() {
  stopHeartbeat();
  lastPongTime = Date.now();
  heartbeatInterval = setInterval(() => {
    if (socket && socket.readyState === WebSocket.OPEN) {
      // Check if we missed the last pong
      if (Date.now() - lastPongTime > HEARTBEAT_TIMEOUT_MS + HEARTBEAT_INTERVAL_MS) {
        console.warn('[WS] Heartbeat timeout — no pong received, reconnecting...');
        socket.close();
        return;
      }
      socket.send(JSON.stringify({ type: 'ping' }));
    }
  }, HEARTBEAT_INTERVAL_MS);
}

function stopHeartbeat() {
  if (heartbeatInterval) {
    clearInterval(heartbeatInterval);
    heartbeatInterval = null;
  }
  if (heartbeatTimeoutCheck) {
    clearTimeout(heartbeatTimeoutCheck);
    heartbeatTimeoutCheck = null;
  }
}

function handlePong() {
  lastPongTime = Date.now();
}

// === WebSocket Connection Manager ===
function connectWebSocket() {
  if (socket && socket.readyState === WebSocket.OPEN) {
    setStatus('connected', 'Already connected');
    return;
  }

  wsIntentionallyClosed = false;
  setStatus('', 'Connecting...');
  micBtn.disabled = true;

  const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  socket = new WebSocket(`${wsProto}//${location.host}/ws`);

  socket.onopen = async () => {
    isConnected = true;
    isSessionEnded = false;
    ignoreIncomingTTS = false;
    wsReconnectAttempts = 0; // Reset reconnect counter on successful connection
    document.body.classList.add('is-active');
    setStatus('connected', 'Connected');
    micBtn.disabled = false;
    micBtn.style.display = 'none';
    stopBtn.style.display = 'flex';
    timelineBtn.classList.add('active');
    await startRawPcmCapture();
    await setupTTSPlayback();
    speedSlider.disabled = false;
    startHeartbeat();
    if (pendingSpeed !== null) {
      applySpeedChange(pendingSpeed);
      console.log('Sent pending speed:', pendingSpeed);
      pendingSpeed = null;
    }
    showToast('Voice chat connected');
    console.log('[WS] Connected successfully');
  };

  socket.onmessage = (evt) => {
    if (typeof evt.data === 'string') {
      try {
        const msg = JSON.parse(evt.data);
        // Handle pong from server heartbeat
        if (msg.type === 'pong') {
          handlePong();
          return;
        }
        handleJSONMessage(msg);
      } catch (e) {
        console.error('Error parsing message:', e);
      }
    }
  };

  socket.onclose = (evt) => {
    console.log('[WS] Connection closed. Code:', evt.code, 'Reason:', evt.reason, 'Intentional:', wsIntentionallyClosed);
    isConnected = false;
    stopHeartbeat();
    flushRemainder();
    cleanupAudio();
    speedSlider.disabled = true;
    micBtn.style.display = 'flex';
    stopBtn.style.display = 'none';
    timelineBtn.classList.remove('active');
    micBtn.disabled = false;
    document.body.classList.remove('is-active');
    document.body.classList.remove('is-speaking');
    document.body.classList.remove('is-recording');
    setDisplayState('idle');

    // Auto-reconnect unless intentionally closed or session ended
    if (!wsIntentionallyClosed && !isSessionEnded) {
      scheduleReconnect();
    } else {
      setStatus('', 'Disconnected');
    }
  };

  socket.onerror = (err) => {
    console.error('[WS] Connection error:', err);
    // Don't set status here — onclose will fire after onerror and handle reconnect
  };
}

function scheduleReconnect() {
  if (wsReconnectAttempts >= WS_MAX_RECONNECT_ATTEMPTS) {
    setStatus('', 'Connection lost — tap mic to retry');
    showToast('Could not reconnect — tap mic to try again');
    wsReconnectAttempts = 0;
    return;
  }

  const delay = Math.min(
    WS_RECONNECT_BASE_DELAY * Math.pow(2, wsReconnectAttempts),
    WS_RECONNECT_MAX_DELAY
  );
  wsReconnectAttempts++;

  console.log(`[WS] Reconnecting in ${delay}ms (attempt ${wsReconnectAttempts}/${WS_MAX_RECONNECT_ATTEMPTS})`);
  setStatus('', `Reconnecting in ${(delay / 1000).toFixed(0)}s...`);

  wsReconnectTimer = setTimeout(() => {
    console.log(`[WS] Reconnect attempt ${wsReconnectAttempts}`);
    connectWebSocket();
  }, delay);
}

function disconnectWebSocket() {
  wsIntentionallyClosed = true;
  stopHeartbeat();
  if (wsReconnectTimer) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  wsReconnectAttempts = 0;
  if (socket) {
    flushRemainder();
    socket.close();
  }
}

// === Mic Button (Start) ===
micBtn.addEventListener('click', () => {
  // If reconnecting, cancel the timer and connect immediately
  if (wsReconnectTimer) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
    wsReconnectAttempts = 0;
  }
  connectWebSocket();
});

// === Stop Button ===
stopBtn.addEventListener('click', () => {
  disconnectWebSocket();
  cleanupAudio();
  setStatus('', 'Stopped');
  setDisplayState('idle');
});

// === Clear Button (Full Reset) ===
clearBtn.addEventListener('click', () => {
  lastUserText = '';
  lastAiFullText = '';
  userText.textContent = '';
  aiTopic.textContent = '';
  aiDetail.textContent = '';
  aiDetail.classList.add('hidden');
  if (ttsWorkletNode) {
    ttsWorkletNode.port.postMessage({ type: 'clear' });
  }
  isTTSPlaying = false;
  ignoreIncomingTTS = true;
  document.body.classList.remove('is-speaking');
  document.body.classList.remove('is-recording');
  screenLayer.classList.remove('visible');
  setDisplayState('idle');
  renderTimeline();
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: 'full_reset' }));
    ignoreIncomingTTS = false;
  }
  showToast('LifeOS reset');
});

// === Copy Button ===
copyBtn.addEventListener('click', () => {
  if (!lastUserText && !lastAiFullText) {
    showToast('Nothing to copy');
    return;
  }
  const parts = [];
  if (lastUserText) parts.push(`You: ${lastUserText}`);
  if (lastAiFullText) parts.push(`LifeOS: ${lastAiFullText}`);
  const text = parts.join('\n\n');
  navigator.clipboard.writeText(text)
    .then(() => showToast('Copied to clipboard'))
    .catch(err => {
      console.error('Copy failed:', err);
      showToast('Copy failed');
    });
});


// === Timeline Panel ===
function formatDuration(ms) {
  if (!ms) return '';
  const totalSec = Math.round(ms / 1000);
  if (totalSec < 60) return `${totalSec}s`;
  const min = Math.floor(totalSec / 60);
  const sec = totalSec % 60;
  if (min < 60) return `${min}m ${sec}s`;
  const hr = Math.floor(min / 60);
  const remMin = min % 60;
  return `${hr}h ${remMin}m`;
}

function formatTime(isoStr) {
  if (!isoStr) return '';
  const d = new Date(isoStr);
  if (isNaN(d.getTime())) return '';
  return d.toLocaleString(undefined, {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'
  });
}

function formatTimeOnly(isoStr) {
  if (!isoStr) return '';
  const d = new Date(isoStr);
  if (isNaN(d.getTime())) return '';
  return d.toLocaleString(undefined, {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit'
  });
}

function renderTimeline() {
  timelineBody.innerHTML = '';

  const loadingDiv = document.createElement('div');
  loadingDiv.className = 'timeline-loading';
  loadingDiv.textContent = 'Loading sessions...';
  timelineBody.appendChild(loadingDiv);

  const wsProto = window.location.protocol === 'https:' ? 'https:' : 'http:';
  fetch(`${wsProto}//${location.host}/api/sessions`)
    .then(resp => resp.json())
    .then(data => {
      timelineBody.innerHTML = '';
      const sessions = data.sessions || [];

      if (sessions.length === 0) {
        timelineBody.innerHTML = '<div class="timeline-empty">No session history yet. Start a session to begin.</div>';
        return;
      }

      // Show newest first (API already returns DESC)
      sessions.forEach((session, i) => {
        const card = document.createElement('div');
        card.className = 'session-card';
        card.setAttribute('data-session-id', session.session_id);
        card.setAttribute('role', 'button');
        card.setAttribute('tabindex', '0');
        card.setAttribute('aria-label', `View session details`);

        const isAbandoned = session.status === 'abandoned';
        const isCompleted = session.status === 'completed';
        const statusClass = isAbandoned ? 'abandoned' : '';
        const statusText = isAbandoned ? 'Abandoned' : (isCompleted ? 'Completed' : session.status || 'Session');
        const summaryPreview = session.summary
          ? (session.summary.length > 120 ? session.summary.substring(0, 120) + '...' : session.summary)
          : 'No summary available.';

        card.innerHTML = `
          <div class="session-card-header">
            <span class="session-card-badge ${statusClass}">
              <span class="badge-dot"></span>
              ${statusText}
            </span>
            <span class="session-card-time">${formatTime(session.started_at)}</span>
          </div>
          <div class="session-card-summary">${escapeHtml(summaryPreview)}</div>
          <div class="session-card-footer">
            <span class="session-card-duration">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>
              </svg>
              ${formatDuration(session.duration_ms)}
            </span>
            <span class="session-card-arrow">&rsaquo;</span>
          </div>
        `;

        // Click handler to open detail modal
        card.addEventListener('click', () => openSessionDetail(session.session_id));
        card.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            openSessionDetail(session.session_id);
          }
        });

        timelineBody.appendChild(card);
      });
    })
    .catch(err => {
      console.error('Failed to load sessions:', err);
      timelineBody.innerHTML = '';
      timelineBody.innerHTML = '<div class="timeline-empty">Could not load session history.</div>';
    });
}

function openTimeline() {
  renderTimeline();
  timelineOverlay.classList.add('visible');
  timelinePanel.classList.add('visible');
}

function closeTimeline() {
  timelineOverlay.classList.remove('visible');
  timelinePanel.classList.remove('visible');
}

// === Session Detail Modal ===
function openSessionDetail(sessionId) {
  detailBody.innerHTML = '<div class="detail-loading">Loading session details...</div>';
  detailOverlay.classList.add('visible');
  detailModal.classList.add('visible');

  const wsProto = window.location.protocol === 'https:' ? 'https:' : 'http:';
  fetch(`${wsProto}//${location.host}/api/sessions/${encodeURIComponent(sessionId)}`)
    .then(resp => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return resp.json();
    })
    .then(data => {
      const s = data.session;
      if (!s) {
        detailBody.innerHTML = '<div class="detail-empty">Session not found.</div>';
        return;
      }

      const isAbandoned = s.status === 'abandoned';
      const statusLabel = isAbandoned ? 'Abandoned' : (s.status === 'completed' ? 'Completed' : s.status || 'Unknown');
      const statusColor = isAbandoned ? 'var(--warning)' : 'var(--success)';

      let html = '';

      // Meta grid
      html += '<div class="detail-meta-grid">';
      html += `
        <div class="detail-meta-item">
          <div class="detail-meta-label">Status</div>
          <div class="detail-meta-value" style="color:${statusColor}">${statusLabel}</div>
        </div>
        <div class="detail-meta-item">
          <div class="detail-meta-label">Duration</div>
          <div class="detail-meta-value">${formatDuration(s.duration_ms) || '—'}</div>
        </div>
        <div class="detail-meta-item">
          <div class="detail-meta-label">Started</div>
          <div class="detail-meta-value">${formatTimeOnly(s.started_at) || '—'}</div>
        </div>
        <div class="detail-meta-item">
          <div class="detail-meta-label">Completed</div>
          <div class="detail-meta-value">${formatTimeOnly(s.completed_at) || '—'}</div>
        </div>
      `;

      if (s.session_type && s.session_type !== 'focus') {
        html += `
          <div class="detail-meta-item">
            <div class="detail-meta-label">Type</div>
            <div class="detail-meta-value">${escapeHtml(s.session_type)}</div>
          </div>
        `;
      }

      html += '</div>';

      // Intent transcript (what user said to start the session)
      if (s.intent_transcript) {
        html += `
          <div class="detail-section">
            <div class="detail-section-label">Session Started With</div>
            <div class="detail-transcript-text">"${escapeHtml(s.intent_transcript)}"</div>
          </div>
        `;
      }

      // Summary
      if (s.summary) {
        html += `
          <div class="detail-section">
            <div class="detail-section-label">Summary</div>
            <div class="detail-summary-text">${escapeHtml(s.summary)}</div>
          </div>
        `;
      } else {
        html += `
          <div class="detail-section">
            <div class="detail-section-label">Summary</div>
            <div class="detail-empty">No summary was generated for this session.</div>
          </div>
        `;
      }

      // Completion transcript
      if (s.completion_transcript) {
        html += `
          <div class="detail-section">
            <div class="detail-section-label">Ended With</div>
            <div class="detail-transcript-text">"${escapeHtml(s.completion_transcript)}"</div>
          </div>
        `;
      }

      // Session ID footer
      html += `
        <div style="margin-top:16px;padding-top:12px;border-top:1px solid var(--border-subtle);">
          <span style="font-size:10px;color:var(--text-tertiary);font-family:'JetBrains Mono',monospace;">
            ${escapeHtml(s.session_id)}
          </span>
        </div>
      `;

      detailBody.innerHTML = html;
    })
    .catch(err => {
      console.error('Failed to load session detail:', err);
      detailBody.innerHTML = '<div class="detail-empty">Could not load session details.</div>';
    });
}

function closeSessionDetail() {
  detailOverlay.classList.remove('visible');
  detailModal.classList.remove('visible');
}

timelineBtn.addEventListener('click', openTimeline);
timelineCloseBtn.addEventListener('click', closeTimeline);
timelineOverlay.addEventListener('click', closeTimeline);

detailCloseBtn.addEventListener('click', closeSessionDetail);
detailOverlay.addEventListener('click', (e) => {
  // Don't close detail when clicking the timeline overlay (it's behind the detail modal)
  if (detailModal.classList.contains('visible')) {
    closeSessionDetail();
  }
});

// === Speed Slider ===
let pendingSpeed = null;

speedSlider.disabled = true;

function applySpeedChange(val) {
  const rate = 0.75 + (val / 100) * 0.75;
  if (ttsWorkletNode) {
    ttsWorkletNode.port.postMessage({ type: 'setPlaybackRate', rate });
  }
  console.log('Playback rate:', rate.toFixed(2) + 'x');
}

speedSlider.addEventListener('input', () => {
  const speedValue = parseInt(speedSlider.value);
  applySpeedChange(speedValue);
});

// === Session Ended Handler ===
function handleSessionEnded() {
  isSessionEnded = true;
  screenLayer.classList.remove('visible');
  // Stop TTS playback
  if (ttsWorkletNode) {
    ttsWorkletNode.port.postMessage({ type: 'clear' });
  }
  isTTSPlaying = false;
  ignoreIncomingTTS = true;
  document.body.classList.remove('is-speaking');
  document.body.classList.remove('is-recording');
  document.body.classList.remove('is-active');
  waveform.classList.remove('active');
  // Stop mic capture and close WebSocket (no reconnect)
  disconnectWebSocket();
  cleanupAudio();
  // Show mic button and hide stop button
  micBtn.style.display = 'flex';
  stopBtn.style.display = 'none';
  timelineBtn.classList.remove('active');
  micBtn.disabled = false;
  // Show session ended state
  setDisplayState('idle');
  setStatus('', 'Session ended');
  showToast('Session ended — tap mic to start a new one');
  // Update idle text
  const idleText = document.querySelector('#idleContent .idle-text');
  const idleSubtext = document.querySelector('#idleContent .idle-subtext');
  if (idleText) idleText.textContent = 'Session complete';
  if (idleSubtext) idleSubtext.textContent = 'Tap mic to start a new session.';
}

// === Keyboard Shortcuts ===
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (detailModal.classList.contains('visible')) {
      closeSessionDetail();
    } else if (timelinePanel.classList.contains('visible')) {
      closeTimeline();
    }
  }
});

// === Initial Render ===
setDisplayState('idle');
