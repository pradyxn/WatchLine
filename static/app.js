import { createPoseEngine } from "/static/pose-engine.js";

(() => {
  "use strict";

  const CLASS_LABELS = [
    "SITTING",
    "STANDING",
    "WALKING",
    "USING AN OBJECT",
    "LYING / RESTING",
    "POSSIBLE FALL · REVIEW",
    "UNCLEAR / OTHER",
    "NO PERSON VISIBLE",
  ];

  const DISPLAY_LABELS = {
    SITTING: "Sitting",
    STANDING: "Standing",
    WALKING: "Walking",
    "USING AN OBJECT": "Using an object",
    "LYING / RESTING": "Lying / resting",
    "POSSIBLE FALL · REVIEW": "Possible fall · review",
    "UNCLEAR / OTHER": "Unclear / other",
    "NO PERSON VISIBLE": "No person visible",
  };

  const CLASS_KIND = {
    "POSSIBLE FALL · REVIEW": "fall",
    "UNCLEAR / OTHER": "unclear",
  };

  const STATE_LABELS = {
    MONITORING: "Monitoring",
    FALL_REVIEW: "Fall review",
    VOICE_CHECK_1: "Voice check",
    VOICE_ESCALATION: "Escalating",
    DISPATCHED: "Dispatched",
    RECOVERED: "Recovered",
  };

  const FRAME_INTERVAL_MS = 250; // about 4 samples per second
  const RECONNECT_BASE_MS = 1000;
  const RECONNECT_MAX_MS = 15000;
  const SESSION_STORAGE_KEY = "watchline.session.v1";
  const ACTION_TIMEOUT_MS = 8000;

  // ------------------------------------------------------------------- DOM
  const $ = (id) => document.getElementById(id);

  const videoEl = $("cameraVideo");
  const cameraPaneEl = $("cameraPane");
  const stageEmptyEl = $("stageEmpty");
  const cameraStatusEl = $("cameraStatus");
  const cameraSelectEl = $("cameraSelect");
  const fullFrameToggleEl = $("fullFrameToggle");
  const framingGuideToggleEl = $("framingGuideToggle");
  const framingGuideEl = $("framingGuide");
  const liveBadgeEl = $("liveBadge");
  const cameraChipEl = $("cameraChip");
  const micChipEl = $("micChip");
  const btnFullscreen = $("btnFullscreen");

  const btnStartStop = $("btnStartStop");
  const btnSimFall = $("btnSimFall");
  const btnReset = $("btnReset");
  const voiceCaptionEl = $("voiceCaption");

  const connectionChipEl = $("connectionChip");
  const connectionTextEl = $("connectionText");
  const stateChipEl = $("stateChip");
  const btnPrivacyLocal = $("btnPrivacyLocal");
  const btnPrivacyCloud = $("btnPrivacyCloud");

  const stateBlockEl = $("stateBlock");
  const stateValueEl = $("stateValue");
  const narrativeTextEl = $("narrativeText");
  const metricTimeEl = $("metricTime");
  const metricFramesEl = $("metricFrames");
  const metricCostEl = $("metricCost");
  const barsContainerEl = $("barsContainer");
  const classifierChipEl = $("classifierChip");
  const dominantValueEl = $("dominantValue");
  const postureValueEl = $("postureValue");
  const fallValueEl = $("fallValue");
  const providerValueEl = $("providerValue");
  const footerTextEl = $("footerText");
  const diagnosticsOutputEl = $("diagnosticsOutput");
  const manualResponseEl = $("manualResponse");
  const manualInputEl = $("manualInput");
  const btnManualSend = $("btnManualSend");
  const toastRegionEl = $("toastRegion");

  const cameraFraming = window.WatchLineCameraFraming;

  const SpeechRecognitionCtor =
    window.SpeechRecognition || window.webkitSpeechRecognition || null;
  const SpeechSynthesisUtteranceCtor = window.SpeechSynthesisUtterance || null;
  const speechSynthesisSupported =
    "speechSynthesis" in window && SpeechSynthesisUtteranceCtor !== null;

  const browserName = /Edg\//i.test(navigator.userAgent)
    ? "Edge"
    : /OPR\//i.test(navigator.userAgent)
      ? "Opera"
      : /Chrome\//i.test(navigator.userAgent)
        ? "Chrome"
        : /Firefox\//i.test(navigator.userAgent)
          ? "Firefox"
          : /Safari\//i.test(navigator.userAgent)
            ? "Safari"
            : "Other";

  // ----------------------------------------------------------------- state
  let ws = null;
  let mediaStream = null;
  let activeCameraTrack = null;
  let trackEndedHandler = null;
  let sampleTimer = null;
  let inferenceBusy = false;
  let reconnectTimerId = null;
  let reconnectAttempts = 0;
  let sessionId = "";
  let lastServerSeq = 0;
  let sessionSnapshot = null;
  let resuming = false;
  const pendingActions = new Map();
  let running = false;
  let starting = false;
  let simulationMode = false;
  let privacyMode = "LOCAL_ONLY";
  let escalationState = "MONITORING";
  let alertActive = false;
  let scoresMode = "pending";
  let currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0]));
  let selectedCameraDeviceId = "";
  let poseEngine = null;
  let poseEngineStatus = "idle";
  let lastInferenceErrorAt = 0;
  let serverDiagnostics = null;
  let serverModelReady = null;
  let geminiProfile = { status: "UNKNOWN", model: "", error: null, errorCode: null };
  let inferenceTimes = [];
  let samplesSent = 0;
  let voiceGeneration = 0;
  let activeRecognition = null;
  let listenTimerId = null;
  let tailTimerId = null;
  let captionTimerId = null;
  let voiceHandled = false;
  let lastTranscript = "";

  const voiceDiagnostics = {
    browser: browserName,
    speech_recognition_supported: SpeechRecognitionCtor !== null,
    speech_synthesis_supported: speechSynthesisSupported,
    microphone_permission: "not requested",
    tts_status: "idle",
    stt_status: "idle",
    tts_finished_at_ms: null,
    stt_started_at_ms: null,
    stt_start_delay_ms: null,
    last_transcript: "",
    last_recognition_error: "",
    camera_width: null,
    camera_height: null,
    pose_model_status: "idle",
    pose_delegate: null,
    inference_ms: null,
    inference_fps: null,
    landmark_count: null,
  };

  const barRows = new Map();

  // --------------------------------------------------------------- helpers
  function toast(message, kind = "info") {
    const node = document.createElement("div");
    node.className = "toast";
    node.dataset.kind = kind;
    node.textContent = message;
    toastRegionEl.appendChild(node);
    setTimeout(() => node.remove(), 6000);
  }

  function stridePx() {
    const value = getComputedStyle(document.documentElement).getPropertyValue("--bar-stride");
    const parsed = Number.parseFloat(value);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : 52;
  }

  function setCameraStatus(message, state = "idle") {
    cameraStatusEl.textContent = message;
    cameraStatusEl.dataset.state = state;
  }

  function setNarrative(text, muted = false) {
    narrativeTextEl.textContent = text;
    narrativeTextEl.classList.toggle("is-muted", muted);
  }

  function formatTime(seconds) {
    const s = Math.max(0, Math.floor(Number(seconds) || 0));
    return `${String(s).padStart(3, "0")} s`;
  }

  function formatFrames(frames) {
    return String(Math.max(0, Math.floor(Number(frames) || 0))).padStart(4, "0");
  }

  function formatCost(cost, uncertain) {
    const value = Number(cost) || 0;
    return `${value.toFixed(6)}${uncertain ? " +" : ""}`;
  }

  function wsOpen() {
    return ws !== null && ws.readyState === WebSocket.OPEN;
  }

  function send(payload) {
    if (!wsOpen()) return false;
    ws.send(JSON.stringify(payload));
    return true;
  }

  function createSessionId() {
    const bytes = new Uint8Array(16);
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      window.crypto.getRandomValues(bytes);
    } else {
      for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
    }
    return Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
  }

  function loadStoredSession() {
    try {
      const raw = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed.session_id !== "string") return null;
      return parsed;
    } catch (error) {
      return null;
    }
  }

  function storeSnapshot(snapshot) {
    if (!snapshot || typeof snapshot !== "object") return;
    sessionSnapshot = snapshot;
    try {
      window.sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(snapshot));
    } catch (error) {
      // Storage can be unavailable in private mode; reconnect still works in-page.
    }
  }

  function clearStoredSession() {
    sessionSnapshot = null;
    try {
      window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
    } catch (error) {
      // ignore
    }
  }

  function newActionId() {
    return `a-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  }

  function waitForSocket(timeoutMs = 5000) {
    if (wsOpen()) return Promise.resolve(true);
    if (!ws) connectWebSocket();
    if (!ws) return Promise.resolve(false);
    const socket = ws;
    return new Promise((resolve) => {
      const timer = window.setTimeout(() => {
        cleanup();
        resolve(false);
      }, timeoutMs);
      function cleanup() {
        window.clearTimeout(timer);
        socket.removeEventListener("open", onOpen);
        socket.removeEventListener("close", onClose);
      }
      function onOpen() {
        cleanup();
        resolve(true);
      }
      function onClose() {
        cleanup();
        resolve(false);
      }
      socket.addEventListener("open", onOpen);
      socket.addEventListener("close", onClose);
    });
  }

  async function sendAction(type, extra = {}, { timeoutMs = ACTION_TIMEOUT_MS } = {}) {
    const actionId = newActionId();
    const connected = await waitForSocket();
    if (!connected) return { status: "FAILED", detail: "OFFLINE" };
    return new Promise((resolve) => {
      const timer = window.setTimeout(() => {
        pendingActions.delete(actionId);
        resolve({ status: "FAILED", detail: "TIMEOUT" });
      }, timeoutMs);
      pendingActions.set(actionId, { resolve, timer });
      const sent = send({ type, action_id: actionId, ...extra });
      if (!sent) {
        window.clearTimeout(timer);
        pendingActions.delete(actionId);
        resolve({ status: "FAILED", detail: "OFFLINE" });
      }
    });
  }

  function resolveAction(message) {
    const pending = pendingActions.get(message.action_id);
    if (!pending) return;
    window.clearTimeout(pending.timer);
    pendingActions.delete(message.action_id);
    pending.resolve(message);
  }

  function setButtonBusy(button, busy, label) {
    if (!button) return;
    if (busy) {
      button.dataset.idleLabel = button.textContent;
      button.textContent = label || "Working…";
      button.disabled = true;
      button.setAttribute("aria-busy", "true");
    } else {
      if (button.dataset.idleLabel) button.textContent = button.dataset.idleLabel;
      delete button.dataset.idleLabel;
      button.disabled = false;
      button.setAttribute("aria-busy", "false");
    }
  }

  // ------------------------------------------------------------------ bars
  function initBarRows() {
    CLASS_LABELS.forEach((label, index) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.dataset.classId = label;
      row.dataset.kind = CLASS_KIND[label] || "normal";
      row.setAttribute("role", "listitem");
      row.style.transform = `translateY(${index * stridePx()}px)`;

      const fill = document.createElement("div");
      fill.className = "bar-fill";

      const content = document.createElement("div");
      content.className = "bar-content";

      const rank = document.createElement("span");
      rank.className = "bar-rank";
      rank.textContent = String(index + 1);

      const name = document.createElement("span");
      name.className = "bar-label";
      name.textContent = DISPLAY_LABELS[label];

      const value = document.createElement("span");
      value.className = "bar-value";
      value.textContent = "—";

      content.append(rank, name, value);
      row.append(fill, content);
      barsContainerEl.appendChild(row);
      barRows.set(label, { row, fill, name, value, rank });
    });
    renderBars();
  }

  function renderBars() {
    const pending = scoresMode === "pending";
    const stride = stridePx();
    barsContainerEl.classList.toggle("is-pending", pending);

    const fallScore = Number(currentScores["POSSIBLE FALL · REVIEW"] || 0);
    const alertOverride = !pending && (fallScore >= 45 || alertActive);

    const ranked = pending
      ? [...CLASS_LABELS]
      : [...CLASS_LABELS].sort(
          (a, b) => Number(currentScores[b] || 0) - Number(currentScores[a] || 0)
        );

    ranked.forEach((label, index) => {
      const entry = barRows.get(label);
      if (!entry) return;
      const value = Math.max(0, Math.min(100, Number(currentScores[label] || 0)));

      entry.row.style.transform = `translateY(${index * stride}px)`;
      entry.rank.textContent = String(index + 1);

      if (pending) {
        entry.fill.style.width = "0%";
        entry.value.textContent = "—";
        entry.row.classList.remove("is-leader", "is-alert");
        entry.row.removeAttribute("aria-label");
        return;
      }

      entry.fill.style.width = `${value.toFixed(1)}%`;
      entry.value.textContent = `${value.toFixed(1)}%`;
      entry.row.setAttribute(
        "aria-label",
        `${DISPLAY_LABELS[label]} ${value.toFixed(1)} percent`
      );

      entry.row.classList.toggle("is-leader", index === 0 && !alertOverride);
      entry.row.classList.toggle(
        "is-alert",
        label === "POSSIBLE FALL · REVIEW" && alertOverride
      );
    });

    fallValueEl.textContent = pending ? "—" : `${fallScore.toFixed(1)}%`;
  }

  function applyActivityResult(message) {
    const scores = message.activity_scores;
    if (!scores || typeof scores !== "object") return;

    const next = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0]));
    let total = 0;
    CLASS_LABELS.forEach((label) => {
      const value = Number(scores[label]);
      next[label] = Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : 0;
      total += next[label];
    });
    if (total <= 0) return;

    currentScores = next;
    scoresMode = message.is_simulated ? "simulated" : "live";
    renderBars();

    dominantValueEl.textContent = DISPLAY_LABELS[message.dominant_activity] || "—";
    postureValueEl.textContent = message.posture || "—";

    const status = message.classifier_status || "OK";
    classifierChipEl.textContent =
      status === "WARMING_UP"
        ? "Warming up"
        : status === "NO_PERSON"
          ? "No person"
          : status === "UNCERTAIN"
            ? "Uncertain"
            : status === "INFERENCE_FAILED"
              ? "Inference failed"
              : "Classifying";
    classifierChipEl.dataset.state =
      status === "NO_PERSON" || status === "INFERENCE_FAILED"
        ? "offline"
        : status === "UNCERTAIN"
          ? "review"
          : "online";

    if (message.person_present === false) {
      cameraChipEl.textContent = "No person";
      cameraChipEl.dataset.state = "warn";
    } else if (message.pose_detected) {
      cameraChipEl.textContent = "Person detected";
      cameraChipEl.dataset.state = "ok";
    }
  }

  // ------------------------------------------------------------ diagnostics
  function renderDiagnostics() {
    const vision = (serverDiagnostics && serverDiagnostics.vision) || {};
    const gemini = (serverDiagnostics && serverDiagnostics.gemini) || {};
    const connection = (serverDiagnostics && serverDiagnostics.connection) || {};
    const val = (value) => (value === undefined || value === null ? "n/a" : value);

    diagnosticsOutputEl.textContent = [
      "VISION",
      `BlazePose model preflight: ${val(serverModelReady)} · delegate: ${val(vision.pose_delegate || voiceDiagnostics.pose_delegate)}`,
      `Browser inference: ${val(vision.inference_ms ?? voiceDiagnostics.inference_ms)} ms · ${val(vision.inference_fps ?? voiceDiagnostics.inference_fps)} fps · landmarks: ${val(voiceDiagnostics.landmark_count)}`,
      `Samples sent / in window: ${val(vision.samples_received)} / ${val(vision.samples_in_window)}`,
      `Pose detected / person present: ${val(vision.pose_detected)} / ${val(vision.person_present)}`,
      `Visible core landmarks / pose quality: ${val(vision.visible_core_landmarks)} / ${val(vision.pose_quality)}`,
      `Posture / classifier: ${val(vision.posture)} / ${val(vision.classifier_status)}`,
      `Server classify time: ${val(vision.classify_ms)} ms`,
      "",
      "AI",
      `Privacy mode: ${privacyMode}`,
      `Gemini status / model: ${val(gemini.status || geminiProfile.status)} / ${val(gemini.model || geminiProfile.model)}`,
      `Last success: ${val(gemini.last_success_at)}`,
      `Duration / tokens in-out-thinking: ${val(gemini.duration_ms)} ms / ${val(gemini.input_tokens)}-${val(gemini.output_tokens)}-${val(gemini.thinking_tokens)}`,
      `Error: ${val(gemini.error)}`,
      "",
      "VOICE",
      `Browser / recognition / synthesis: ${browserName} / ${voiceDiagnostics.speech_recognition_supported} / ${voiceDiagnostics.speech_synthesis_supported}`,
      `Microphone / TTS / STT: ${voiceDiagnostics.microphone_permission} / ${voiceDiagnostics.tts_status} / ${voiceDiagnostics.stt_status}`,
      `TTS end to STT start: ${val(voiceDiagnostics.stt_start_delay_ms)} ms`,
      `Last transcript: ${voiceDiagnostics.last_transcript || "none"}`,
      `Recognition error: ${voiceDiagnostics.last_recognition_error || "none"}`,
      "",
      "CONNECTION",
      `WebSocket: ${wsOpen() ? "open" : ws ? "connecting/closed" : "offline"}`,
      `Session active: ${val(connection.active)} · escalation: ${val(connection.escalation_state || escalationState)}`,
      `Camera: ${val(vision.camera_width)} x ${val(vision.camera_height)}`,
    ].join("\n");
  }

  function publishClientDiagnostics() {
    voiceDiagnostics.inference_fps = inferenceTimes.length
      ? Math.round(
          (inferenceTimes.length /
            Math.max(1, (inferenceTimes[inferenceTimes.length - 1] - inferenceTimes[0]) / 1000)) * 10
        ) / 10
      : null;
    send({ type: "client_diagnostics", ...voiceDiagnostics });
    renderDiagnostics();
  }

  // ------------------------------------------------------------------ voice
  function showCaption(text, autoHideMs = null) {
    if (captionTimerId) {
      clearTimeout(captionTimerId);
      captionTimerId = null;
    }
    if (!text) {
      voiceCaptionEl.hidden = true;
      voiceCaptionEl.textContent = "";
      return;
    }
    voiceCaptionEl.textContent = text;
    voiceCaptionEl.hidden = false;
    if (autoHideMs) {
      captionTimerId = setTimeout(() => {
        voiceCaptionEl.hidden = true;
      }, autoHideMs);
    }
  }

  function stopRecognition() {
    if (listenTimerId) {
      clearTimeout(listenTimerId);
      listenTimerId = null;
    }
    if (tailTimerId) {
      clearTimeout(tailTimerId);
      tailTimerId = null;
    }
    if (!activeRecognition) {
      voiceDiagnostics.stt_status = "idle";
      return;
    }
    const recognition = activeRecognition;
    activeRecognition = null;
    recognition.onresult = null;
    recognition.onerror = null;
    recognition.onend = null;
    recognition.onstart = null;
    try {
      recognition.abort();
    } catch (error) {
      voiceDiagnostics.last_recognition_error = `abort failed: ${error.message || error}`;
    }
    voiceDiagnostics.stt_status = "idle";
  }

  function stopAllVoice() {
    voiceGeneration += 1;
    stopRecognition();
    if (speechSynthesisSupported) {
      try {
        window.speechSynthesis.cancel();
      } catch (error) {
        // ignore
      }
    }
    voiceDiagnostics.tts_status = "idle";
    showCaption(null);
    manualResponseEl.hidden = true;
  }

  function speak(text, generation) {
    return new Promise((resolve) => {
      if (!text) {
        resolve();
        return;
      }
      showCaption(text);
      if (!speechSynthesisSupported) {
        voiceDiagnostics.tts_status = "unsupported";
        toast("Speech output is not available in this browser.", "warn");
        resolve();
        return;
      }
      let settled = false;
      const finish = (status) => {
        if (settled) return;
        settled = true;
        if (generation !== voiceGeneration) {
          resolve();
          return;
        }
        voiceDiagnostics.tts_status = status;
        voiceDiagnostics.tts_finished_at_ms = performance.now();
        resolve();
      };
      try {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtteranceCtor(text);
        utterance.rate = 1.0;
        utterance.pitch = 1.0;
        utterance.onend = () => finish("finished");
        utterance.onerror = (event) => finish(`error: ${event.error || "unknown"}`);
        voiceDiagnostics.tts_status = "speaking";
        window.speechSynthesis.speak(utterance);
      } catch (error) {
        finish(`failed: ${error.message || error}`);
      }
      // Safety net: some browsers never fire onend.
      setTimeout(() => finish("timeout"), Math.min(20000, 1200 + text.length * 90));
    });
  }

  function startListening(seconds, generation) {
    stopRecognition();
    voiceHandled = false;
    const durationMs = Math.max(1000, Number(seconds || 8) * 1000);

    listenTimerId = setTimeout(() => {
      listenTimerId = null;
      if (generation !== voiceGeneration) return;
      stopRecognition();
      voiceDiagnostics.stt_status = voiceHandled
        ? "final transcript sent"
        : "timed out without a final transcript";
      send({ type: "voice_timeout" });
    }, durationMs);

    if (!SpeechRecognitionCtor) {
      voiceDiagnostics.stt_status = "unsupported";
      voiceDiagnostics.last_recognition_error = `Speech recognition is unavailable in ${browserName}.`;
      manualResponseEl.hidden = false;
      if (!alertActive) {
        setNarrative(
          `Voice recognition is not available in ${browserName}. Type your answer below, or press Reset.`,
          false
        );
      }
      publishClientDiagnostics();
      return;
    }

    try {
      const recognition = new SpeechRecognitionCtor();
      recognition.lang = "en-US";
      recognition.interimResults = true;
      recognition.continuous = true;

      recognition.onstart = () => {
        if (generation !== voiceGeneration) return;
        const startedAt = performance.now();
        voiceDiagnostics.microphone_permission = "granted";
        voiceDiagnostics.stt_status = "listening";
        voiceDiagnostics.stt_started_at_ms = startedAt;
        voiceDiagnostics.stt_start_delay_ms =
          voiceDiagnostics.tts_finished_at_ms === null
            ? null
            : Math.round(startedAt - voiceDiagnostics.tts_finished_at_ms);
        publishClientDiagnostics();
      };

      recognition.onresult = (event) => {
        if (generation !== voiceGeneration) return;
        for (let index = event.resultIndex; index < event.results.length; index += 1) {
          const result = event.results[index];
          const transcript = (result[0]?.transcript || "").trim();
          if (!transcript) continue;
          showCaption(transcript, 4000);
          if (result.isFinal && !voiceHandled) {
            voiceHandled = true;
            lastTranscript = transcript;
            voiceDiagnostics.last_transcript = transcript;
            voiceDiagnostics.stt_status = "final transcript sent";
            voiceDiagnostics.last_recognition_error = "";
            send({ type: "voice_result", transcript, is_final: true });
            publishClientDiagnostics();
            stopRecognition();
          }
        }
      };

      recognition.onerror = (event) => {
        if (generation !== voiceGeneration) return;
        const error = event.error || "unknown";
        voiceDiagnostics.last_recognition_error = error;
        voiceDiagnostics.stt_status = `error: ${error}`;
        if (error === "not-allowed" || error === "service-not-allowed") {
          voiceDiagnostics.microphone_permission = "denied";
          stopRecognition();
          manualResponseEl.hidden = false;
          if (!alertActive) {
            setNarrative("Microphone access was denied. Type your answer below.", false);
          }
        } else if (error === "no-speech") {
          voiceDiagnostics.stt_status = "no speech detected";
        }
        publishClientDiagnostics();
      };

      recognition.onend = () => {
        if (activeRecognition === recognition) {
          activeRecognition = null;
          if (!voiceHandled && voiceDiagnostics.stt_status === "listening") {
            voiceDiagnostics.stt_status = "recognition ended";
          }
        }
      };

      activeRecognition = recognition;
      voiceDiagnostics.stt_status = "starting";
      recognition.start();
    } catch (error) {
      activeRecognition = null;
      voiceDiagnostics.stt_status = "failed to start";
      voiceDiagnostics.last_recognition_error = String(error.message || error);
      manualResponseEl.hidden = false;
      publishClientDiagnostics();
    }
  }

  async function handleVoicePrompt(text, listenSec) {
    const generation = ++voiceGeneration;
    // Half duplex: stop the microphone before the prompt is spoken.
    stopRecognition();
    voiceDiagnostics.tts_finished_at_ms = null;
    voiceDiagnostics.stt_started_at_ms = null;
    voiceDiagnostics.stt_start_delay_ms = null;

    await speak(text, generation);
    if (generation !== voiceGeneration) return;

    if (listenSec && listenSec > 0) {
      voiceDiagnostics.stt_status = "waiting for audio tail";
      await new Promise((resolve) => {
        tailTimerId = setTimeout(resolve, 300);
      });
      if (generation !== voiceGeneration) return;
      startListening(listenSec, generation);
    } else {
      showCaption(text, 4500);
    }
  }

  // -------------------------------------------------------------------- ws
  function setConnection(state, text) {
    connectionChipEl.dataset.state = state;
    connectionTextEl.textContent = text;
  }

  function connectWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    if (reconnectTimerId) {
      clearTimeout(reconnectTimerId);
      reconnectTimerId = null;
    }
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${protocol}//${window.location.host}/ws`);
    ws = socket;
    setConnection("idle", "Connecting");

    socket.onopen = () => {
      if (ws !== socket) return;
      reconnectAttempts = 0;
      setConnection("online", "Connected");
      publishClientDiagnostics();
      resumeOrStartSession();
    };

    socket.onmessage = (event) => {
      if (ws !== socket) return;
      let message;
      try {
        message = JSON.parse(event.data);
      } catch (error) {
        toast("Received an invalid server message.", "error");
        return;
      }
      handleServerMessage(message);
    };

    socket.onclose = () => {
      if (ws === socket) ws = null;
      setConnection("offline", "Offline");
      if (!running) return;
      scheduleReconnect();
    };

    socket.onerror = () => {
      setConnection("error", "Connection error");
    };
  }

  function resumeOrStartSession() {
    const stored = loadStoredSession();
    if (stored && stored.session_id === sessionId && stored.snapshot) {
      resuming = true;
      setConnection("idle", "Resuming session");
      send({
        type: "session_resume",
        session_id: sessionId,
        last_seq: lastServerSeq,
        snapshot: stored.snapshot,
      });
      return;
    }
    send({ type: "session_start", session_id: sessionId });
  }

  function scheduleReconnect() {
    if (reconnectTimerId) return;
    const delay = Math.min(
      RECONNECT_MAX_MS,
      RECONNECT_BASE_MS * 2 ** reconnectAttempts
    );
    reconnectAttempts += 1;
    setConnection("idle", `Reconnecting in ${Math.max(1, Math.round(delay / 1000))}s`);
    reconnectTimerId = window.setTimeout(() => {
      reconnectTimerId = null;
      if (running) connectWebSocket();
    }, delay);
  }

  function setEscalationState(state) {
    escalationState = STATE_LABELS[state] ? state : "MONITORING";
    alertActive = escalationState !== "MONITORING" && escalationState !== "RECOVERED";
    stateChipEl.textContent = STATE_LABELS[escalationState];
    stateChipEl.dataset.state =
      escalationState === "MONITORING"
        ? "monitoring"
        : escalationState === "FALL_REVIEW"
          ? "review"
          : escalationState === "DISPATCHED"
            ? "dispatched"
            : escalationState === "RECOVERED"
              ? "recovered"
              : "alert";
    stateValueEl.textContent = STATE_LABELS[escalationState];
    stateBlockEl.dataset.state =
      escalationState === "MONITORING"
        ? "monitoring"
        : escalationState === "FALL_REVIEW"
          ? "review"
          : escalationState === "RECOVERED"
            ? "recovered"
            : "alert";
    liveBadgeEl.dataset.state = alertActive ? "alert" : running ? "on" : "off";
    manualResponseEl.hidden = !(
      escalationState === "VOICE_CHECK_1" || escalationState === "VOICE_ESCALATION"
    );
    renderBars();
  }

  function applyPrivacyMode(mode) {
    privacyMode = mode === "CLOUD_ASSISTED" ? "CLOUD_ASSISTED" : "LOCAL_ONLY";
    const cloud = privacyMode === "CLOUD_ASSISTED";
    btnPrivacyLocal.classList.toggle("is-active", !cloud);
    btnPrivacyCloud.classList.toggle("is-active", cloud);
    btnPrivacyLocal.setAttribute("aria-pressed", String(!cloud));
    btnPrivacyCloud.setAttribute("aria-pressed", String(cloud));
    btnPrivacyCloud.dataset.mode = "cloud";

    if (cloud) {
      providerValueEl.textContent = "Cloud assist";
      toast(
        "Cloud assist is on. Only pose landmarks and motion features go to Gemini. Video stays on this device.",
        "warn"
      );
    } else {
      providerValueEl.textContent = "Local only";
    }
    renderDiagnostics();
  }

  async function setPrivacyMode(mode, { notifyServer = true } = {}) {
    const previous = privacyMode;
    applyPrivacyMode(mode);
    if (!notifyServer) return;
    const result = await sendAction("set_privacy_mode", { mode: privacyMode });
    if (result.status !== "SUCCESS") {
      applyPrivacyMode(previous);
      toast("The server did not confirm the privacy mode change.", "error");
    }
  }

  function updateProviderReadout() {
    if (privacyMode === "LOCAL_ONLY") {
      providerValueEl.textContent = "Local only";
      return;
    }
    const status = geminiProfile.status;
    if (status === "SUCCESS") {
      providerValueEl.textContent = `Gemini · ${geminiProfile.model || "configured"}`;
    } else if (status === "IN_FLIGHT") {
      providerValueEl.textContent = "Gemini · analysing";
    } else if (status === "CONFIGURED_NOT_YET_VERIFIED" || status === "IDLE") {
      providerValueEl.textContent = "Gemini · ready";
    } else {
      providerValueEl.textContent = `Cloud idle · ${status.toLowerCase().replace(/_/g, " ")}`;
    }
  }

  function handleServerMessage(message) {
    if (typeof message.seq === "number") {
      if (message.seq <= lastServerSeq) return;
      lastServerSeq = message.seq;
    }
    if (message.snapshot) storeSnapshot(message.snapshot);
    switch (message.type) {
      case "session_resumed": {
        resuming = false;
        if (typeof message.last_seq === "number") {
          lastServerSeq = Math.max(lastServerSeq, message.last_seq);
        }
        if (message.snapshot) {
          storeSnapshot(message.snapshot);
          const scores = message.snapshot.latest_scores;
          if (scores && Object.keys(scores).length) {
            currentScores = Object.fromEntries(
              CLASS_LABELS.map((label) => [label, Number(scores[label]) || 0])
            );
            scoresMode = "live";
            renderBars();
          }
          simulationMode = Boolean(message.snapshot.simulation_mode);
          cameraPaneEl.classList.toggle("is-simulating", simulationMode);
          setEscalationState(message.snapshot.escalation_state || "MONITORING");
        }
        setConnection("online", "Connected");
        toast("Session resumed after reconnect.");
        break;
      }

      case "session_expired": {
        resuming = false;
        clearStoredSession();
        lastServerSeq = 0;
        toast("The previous session expired. Monitoring state was reset.", "warn");
        send({ type: "session_start", session_id: sessionId });
        break;
      }

      case "action_ack": {
        resolveAction(message);
        break;
      }

      case "session_status": {
        if (message.session_id && !sessionId) sessionId = message.session_id;
        serverModelReady = message.model_ready;
        geminiProfile = {
          status: message.gemini_status || geminiProfile.status,
          model: message.gemini_model || geminiProfile.model,
          error: geminiProfile.error,
          errorCode: geminiProfile.errorCode,
        };
        if (message.privacy_mode && message.privacy_mode !== privacyMode) {
          setPrivacyMode(message.privacy_mode, { notifyServer: false });
        }
        simulationMode = Boolean(message.simulation_mode);
        cameraPaneEl.classList.toggle("is-simulating", simulationMode);
        if (message.model_ready === false) {
          setCameraStatus(
            "BlazePose model is not ready on the server. Check /health and the models folder.",
            "error"
          );
        }
        setEscalationState(message.escalation_state || escalationState);
        updateProviderReadout();
        renderDiagnostics();
        break;
      }

      case "telemetry_tick": {
        metricTimeEl.textContent = formatTime(message.elapsed_sec);
        metricFramesEl.textContent = formatFrames(message.frames);
        metricCostEl.textContent = formatCost(message.cost_usd, message.cost_uncertain);
        if (message.footer_text) footerTextEl.textContent = message.footer_text;
        if (message.diagnostics) {
          serverDiagnostics = message.diagnostics;
          if (message.diagnostics.gemini?.status) {
            geminiProfile.status = message.diagnostics.gemini.status;
            geminiProfile.model = message.diagnostics.gemini.model || geminiProfile.model;
            geminiProfile.error = message.diagnostics.gemini.error;
            geminiProfile.errorCode = message.diagnostics.gemini.error_code;
            updateProviderReadout();
          }
          renderDiagnostics();
        }
        break;
      }

      case "activity_result": {
        applyActivityResult(message);
        if (message.is_simulated) {
          simulationMode = true;
          cameraPaneEl.classList.add("is-simulating");
          setNarrative(
            "Simulated fall test. The classifier ran on synthetic landmarks. No real alert will be sent.",
            false
          );
        } else if (scoresMode === "live") {
          const fall = Number(currentScores["POSSIBLE FALL · REVIEW"] || 0);
          const status = message.classifier_status;
          if (status === "NO_PERSON") {
            setNarrative("No person in view. Move into the frame to resume activity tracking.", true);
          } else if (status === "WARMING_UP") {
            setNarrative("Person detected. Collecting pose samples to classify activity.", true);
          } else if (fall >= 45) {
            setNarrative(
              `Possible fall signal at ${fall.toFixed(1)}%. Reviewing the pose history.`,
              false
            );
          } else if (!alertActive) {
            setNarrative(
              `Monitoring. ${DISPLAY_LABELS[message.dominant_activity] || "Activity"} with posture ${message.posture.toLowerCase()}.`,
              true
            );
          }
        }
        break;
      }

      case "vlm_status": {
        if (message.status) {
          geminiProfile.status = message.status;
          geminiProfile.model = message.model || geminiProfile.model;
          geminiProfile.error = message.error || null;
          geminiProfile.errorCode = message.error_code || null;
          updateProviderReadout();
        }
        if (message.in_flight) {
          setNarrative("Analysing pose history with Gemini.", true);
        } else if (message.error) {
          setNarrative(`Gemini analysis failed: ${message.error}`, false);
          toast(`Gemini: ${message.error}`, "warn");
        }
        renderDiagnostics();
        break;
      }

      case "vlm_result": {
        if (message.scores && !message.is_simulated) {
          currentScores = Object.fromEntries(
            CLASS_LABELS.map((label) => [label, Number(message.scores[label]) || 0])
          );
          scoresMode = "live";
          renderBars();
        }
        if (message.narrative && !message.is_simulated) {
          setNarrative(message.narrative, false);
        }
        metricCostEl.textContent = formatCost(message.cost_usd, message.cost_uncertain);
        break;
      }

      case "escalation_update": {
        setEscalationState(message.state || "MONITORING");
        if (message.countdown_sec !== null && message.countdown_sec !== undefined) {
          setNarrative(
            `Escalating in ${message.countdown_sec} seconds unless you answer.`,
            false
          );
        }
        if (message.dispatch_status) {
          footerTextEl.textContent = `Alert delivery: ${message.dispatch_status}`;
          if (message.dispatch_status === "SIMULATION_SUPPRESSED") {
            setNarrative("Simulation complete. No external alert was sent.", false);
            toast("Simulation complete. No alert was sent.", "warn");
          } else if (message.dispatch_status === "NOT_CONFIGURED") {
            setNarrative("No alert destination is configured. Nothing was sent.", false);
            toast("No alert destination is configured.", "warn");
          } else if (message.dispatch_status === "FAILED") {
            setNarrative("Alert delivery failed. Check the server logs.", false);
            toast("Alert delivery failed.", "error");
          } else if (message.dispatch_status === "ACCEPTED_BY_PROVIDER") {
            setNarrative("The alert provider accepted the alert.", false);
          }
        }
        break;
      }

      case "voice_prompt": {
        handleVoicePrompt(message.text, message.listen_sec);
        break;
      }

      case "diagnostic_error": {
        const area = String(message.area || "system").toUpperCase();
        toast(`${area}: ${message.error}`, "error");
        if (message.area === "vision") {
          setCameraStatus(`Frame error: ${message.error}`, "error");
        }
        break;
      }

      default:
        break;
    }
  }

  // ------------------------------------------------------------------ pose
  async function ensurePoseEngine() {
    if (poseEngine && poseEngine.ready) return poseEngine;
    poseEngineStatus = "loading";
    voiceDiagnostics.pose_model_status = "loading";
    publishClientDiagnostics();
    try {
      poseEngine = await createPoseEngine();
      poseEngineStatus = "ready";
      voiceDiagnostics.pose_model_status = "ready";
      voiceDiagnostics.pose_delegate = poseEngine.delegate;
      publishClientDiagnostics();
      return poseEngine;
    } catch (error) {
      poseEngine = null;
      poseEngineStatus = "failed";
      voiceDiagnostics.pose_model_status = "failed";
      publishClientDiagnostics();
      throw new Error(`BlazePose failed to load: ${error.message || error}`);
    }
  }

  function startSampleLoop() {
    stopSampleLoop();
    sampleTimer = setInterval(sampleOnce, FRAME_INTERVAL_MS);
    sampleOnce();
  }

  function stopSampleLoop() {
    if (sampleTimer) {
      clearInterval(sampleTimer);
      sampleTimer = null;
    }
    inferenceTimes = [];
  }

  async function sampleOnce() {
    if (!running || inferenceBusy || !poseEngine || !poseEngine.ready) return;
    if (!wsOpen() || videoEl.readyState < 2 || !videoEl.videoWidth) return;

    inferenceBusy = true;
    try {
      const { landmarks, inferenceMs } = await poseEngine.detect(videoEl, performance.now());
      const now = performance.now();
      inferenceTimes.push(now);
      while (inferenceTimes.length > 24) inferenceTimes.shift();
      if (inferenceTimes.length > 1) {
        const spanSec = Math.max(
          0.001,
          (inferenceTimes[inferenceTimes.length - 1] - inferenceTimes[0]) / 1000
        );
        voiceDiagnostics.inference_fps =
          Math.round((inferenceTimes.length / spanSec) * 10) / 10;
      }

      voiceDiagnostics.inference_ms = Math.round(inferenceMs * 10) / 10;
      voiceDiagnostics.landmark_count = landmarks.length;
      voiceDiagnostics.camera_width = videoEl.videoWidth;
      voiceDiagnostics.camera_height = videoEl.videoHeight;

      send({
        type: "pose_frame",
        landmarks,
        frame_width: videoEl.videoWidth,
        frame_height: videoEl.videoHeight,
        inference_ms: voiceDiagnostics.inference_ms,
        t_client_ms: Date.now(),
      });
      samplesSent += 1;
      if (samplesSent % 10 === 0) publishClientDiagnostics();
    } catch (error) {
      const now = Date.now();
      if (now - lastInferenceErrorAt > 5000) {
        lastInferenceErrorAt = now;
        send({
          type: "inference_error",
          error: `BlazePose inference failed: ${error.message || error}`,
        });
      }
    } finally {
      inferenceBusy = false;
    }
  }

  // ---------------------------------------------------------------- camera
  function applyCameraDisplayMode() {
    cameraPaneEl.classList.toggle("is-cropped", !fullFrameToggleEl.checked);
    framingGuideEl.hidden = !framingGuideToggleEl.checked || !running;
  }

  async function refreshCameraDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) {
      cameraSelectEl.disabled = true;
      return;
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter((device) => device.kind === "videoinput");
      const preferred = selectedCameraDeviceId || cameraSelectEl.value;
      cameraSelectEl.innerHTML = "";
      const defaultOption = document.createElement("option");
      defaultOption.value = "";
      defaultOption.textContent = "Default";
      cameraSelectEl.appendChild(defaultOption);
      cameras.forEach((device, index) => {
        const option = document.createElement("option");
        option.value = device.deviceId;
        option.textContent = device.label || `Camera ${index + 1}`;
        cameraSelectEl.appendChild(option);
      });
      cameraSelectEl.disabled = cameras.length === 0;
      if (preferred && cameras.some((device) => device.deviceId === preferred)) {
        cameraSelectEl.value = preferred;
      } else if (preferred) {
        selectedCameraDeviceId = "";
        cameraSelectEl.value = "";
        if (running) {
          stopMonitoring("The selected camera disconnected.");
        }
      }
    } catch (error) {
      cameraSelectEl.disabled = true;
    }
  }

  function waitForVideoMetadata(video, timeoutMs = 10000) {
    if (video.readyState >= 1 && video.videoWidth > 0) return Promise.resolve();
    return new Promise((resolve, reject) => {
      let timer = null;
      const cleanup = () => {
        video.removeEventListener("loadedmetadata", onLoaded);
        video.removeEventListener("error", onError);
        if (timer) clearTimeout(timer);
      };
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onError = () => {
        cleanup();
        reject(new Error("The browser could not read video metadata from this camera."));
      };
      video.addEventListener("loadedmetadata", onLoaded, { once: true });
      video.addEventListener("error", onError, { once: true });
      timer = setTimeout(() => {
        cleanup();
        reject(new Error("Camera started but did not provide frames."));
      }, timeoutMs);
    });
  }

  function requestCameraStream() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        "Camera access needs localhost or HTTPS in a supported browser (Chrome or Edge)."
      );
    }
    const constraints = {
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
      },
      audio: false,
    };
    if (selectedCameraDeviceId) {
      constraints.video.deviceId = { exact: selectedCameraDeviceId };
    }
    return navigator.mediaDevices.getUserMedia(constraints);
  }

  async function startMonitoring() {
    if (running || starting) return;
    starting = true;
    btnStartStop.setAttribute("aria-busy", "true");
    btnStartStop.disabled = true;
    setCameraStatus("Requesting camera access…", "idle");
    setNarrative("Starting camera and loading BlazePose.", true);

    try {
      mediaStream = await requestCameraStream();
      const videoTracks = mediaStream.getVideoTracks();
      if (!videoTracks.length) {
        throw new Error("The selected device did not provide a video track.");
      }
      activeCameraTrack = videoTracks[0];
      videoEl.srcObject = mediaStream;
      await waitForVideoMetadata(videoEl);
      await videoEl.play();

      running = true;
      cameraPaneEl.classList.add("is-live");
      stageEmptyEl.hidden = true;
      liveBadgeEl.dataset.state = "on";
      framingGuideEl.hidden = !framingGuideToggleEl.checked;

      await ensurePoseEngine();

      cameraChipEl.textContent = "Pose ready";
      cameraChipEl.dataset.state = "ok";
      micChipEl.textContent = SpeechRecognitionCtor ? "Voice ready" : "Voice unsupported";
      micChipEl.dataset.state = SpeechRecognitionCtor ? "ok" : "warn";

      trackEndedHandler = () => {
        if (!running) return;
        stopMonitoring("Camera disconnected or stopped.");
      };
      activeCameraTrack.addEventListener("ended", trackEndedHandler, { once: true });

      btnStartStop.textContent = "Stop monitoring";
      btnStartStop.classList.add("is-active");
      btnStartStop.setAttribute("aria-pressed", "true");
      if (!simulationMode) btnSimFall.disabled = false;

      setCameraStatus("Live. Keep your whole body in view.", "active");
      setNarrative("Camera live. Collecting pose samples to classify activity.", true);
      setEscalationState("MONITORING");

      sessionId = createSessionId();
      clearStoredSession();
      lastServerSeq = 0;
      reconnectAttempts = 0;
      connectWebSocket();
      publishClientDiagnostics();

      startSampleLoop();
      await refreshCameraDevices();

      if (!SpeechRecognitionCtor) {
        toast(
          `${browserName} does not support speech recognition. The typed answer fallback will be used.`,
          "warn"
        );
      }
    } catch (error) {
      if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
        mediaStream = null;
      }
      videoEl.srcObject = null;
      activeCameraTrack = null;
      running = false;
      cameraPaneEl.classList.remove("is-live");
      stageEmptyEl.hidden = false;
      liveBadgeEl.dataset.state = "off";
      const message = cameraFraming?.cameraErrorMessage(error) || String(error.message || error);
      setCameraStatus(message, "error");
      setNarrative(message, false);
      toast(message, "error");
    } finally {
      starting = false;
      btnStartStop.disabled = false;
      btnStartStop.setAttribute("aria-busy", "false");
    }
  }

  function stopMonitoring(reason = null) {
    running = false;
    stopSampleLoop();
    stopAllVoice();
    if (reconnectTimerId) {
      clearTimeout(reconnectTimerId);
      reconnectTimerId = null;
    }
    if (activeCameraTrack && trackEndedHandler) {
      activeCameraTrack.removeEventListener("ended", trackEndedHandler);
    }
    activeCameraTrack = null;
    trackEndedHandler = null;
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    videoEl.srcObject = null;
    cameraPaneEl.classList.remove("is-live");
    stageEmptyEl.hidden = false;
    framingGuideEl.hidden = true;
    liveBadgeEl.dataset.state = "off";
    cameraChipEl.textContent = "Camera off";
    cameraChipEl.dataset.state = "";
    micChipEl.textContent = "Mic idle";
    micChipEl.dataset.state = "";

    btnStartStop.textContent = "Start monitoring";
    btnStartStop.classList.remove("is-active");
    btnStartStop.setAttribute("aria-pressed", "false");

    if (ws) {
      const socket = ws;
      const closeSocket = () => {
        if (ws === socket) ws = null;
        try {
          socket.close();
        } catch (error) {
          // ignore
        }
      };
      sendAction("session_stop", {}, { timeoutMs: 2000 }).finally(closeSocket);
    }
    clearStoredSession();
    setConnection("offline", "Offline");
    setEscalationState("MONITORING");
    setCameraStatus(reason || "Monitoring stopped. Camera released.", reason ? "error" : "idle");
    if (reason) setNarrative(reason, false);
  }

  // --------------------------------------------------------------- controls
  btnStartStop.addEventListener("click", () => {
    if (running) {
      stopMonitoring();
    } else {
      startMonitoring();
    }
  });

  btnSimFall.addEventListener("click", async () => {
    if (!wsOpen()) connectWebSocket();
    setButtonBusy(btnSimFall, true, "Starting…");
    const result = await sendAction("simulate_fall");
    setButtonBusy(btnSimFall, false);
    if (result.status !== "SUCCESS") {
      toast(
        result.detail === "OFFLINE"
          ? "The server is not reachable. Start the app and try again."
          : "The server did not confirm the simulation.",
        "error"
      );
      return;
    }
    simulationMode = true;
    cameraPaneEl.classList.add("is-simulating");
    setNarrative("Simulated fall test running. No real alert will be sent.", false);
    toast("Running a simulated fall through the real classifier.", "warn");
  });

  btnReset.addEventListener("click", async () => {
    stopAllVoice();
    setButtonBusy(btnReset, true, "Resetting…");
    const result = await sendAction("reset");
    setButtonBusy(btnReset, false);
    if (result.status !== "SUCCESS") {
      toast("The server did not confirm the reset. Try again.", "error");
      return;
    }
    clearStoredSession();
    simulationMode = false;
    cameraPaneEl.classList.remove("is-simulating");
    scoresMode = "pending";
    currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0]));
    renderBars();
    metricTimeEl.textContent = "000 s";
    metricFramesEl.textContent = "0000";
    metricCostEl.textContent = "0.000000";
    footerTextEl.textContent = "System reset / 0 ms";
    dominantValueEl.textContent = "—";
    postureValueEl.textContent = "—";
    classifierChipEl.textContent = "Waiting";
    classifierChipEl.dataset.state = "waiting";
    serverDiagnostics = null;
    setEscalationState("MONITORING");
    setNarrative(
      running ? "Camera live. Collecting pose samples." : "Ready. Press Start monitoring.",
      true
    );
    setCameraStatus(running ? "Live. Session reset." : "Session reset. Ready to start.", running ? "active" : "idle");
    toast("Session reset.");
  });

  btnPrivacyLocal.addEventListener("click", () => setPrivacyMode("LOCAL_ONLY"));
  btnPrivacyCloud.addEventListener("click", () => {
    setPrivacyMode("CLOUD_ASSISTED");
    if (geminiProfile.status === "UNCONFIGURED" || geminiProfile.status === "DISABLED") {
      toast(
        "Cloud assist is on, but Gemini is not configured on the server. Local classification continues.",
        "warn"
      );
    }
  });

  fullFrameToggleEl.addEventListener("change", () => {
    applyCameraDisplayMode();
    setCameraStatus(
      fullFrameToggleEl.checked
        ? "Full frame: no crop."
        : "Cropped capture: the preview is cropped to fill the frame.",
      "idle"
    );
  });

  framingGuideToggleEl.addEventListener("change", applyCameraDisplayMode);

  cameraSelectEl.addEventListener("change", async () => {
    selectedCameraDeviceId = cameraSelectEl.value;
    if (running) {
      stopMonitoring();
      await startMonitoring();
    }
  });

  btnFullscreen.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await cameraPaneEl.requestFullscreen();
      }
    } catch (error) {
      toast("Fullscreen is not available in this browser.", "warn");
    }
  });

  function sendManualResponse() {
    const text = manualInputEl.value.trim();
    if (!text) return;
    if (!wsOpen()) {
      toast("The server is not connected.", "error");
      return;
    }
    voiceDiagnostics.last_transcript = text;
    voiceDiagnostics.microphone_permission =
      voiceDiagnostics.microphone_permission === "granted"
        ? "granted"
        : "manual input";
    showCaption(text, 3000);
    send({ type: "manual_response", transcript: text });
    manualInputEl.value = "";
    publishClientDiagnostics();
  }

  btnManualSend.addEventListener("click", sendManualResponse);
  manualInputEl.addEventListener("keydown", (event) => {
    if (event.key === "Enter") sendManualResponse();
  });

  document.querySelectorAll(".diagnostics").forEach((node) => {
    node.addEventListener("toggle", renderDiagnostics);
  });

  if (navigator.mediaDevices?.addEventListener) {
    navigator.mediaDevices.addEventListener("devicechange", refreshCameraDevices);
  }

  window.addEventListener("pagehide", () => {
    stopSampleLoop();
    stopAllVoice();
    if (poseEngine) poseEngine.close();
  });

  window.addEventListener("resize", () => renderBars());

  // ------------------------------------------------------------------- init
  initBarRows();
  setEscalationState("MONITORING");
  setPrivacyMode(privacyMode, { notifyServer: false });
  applyCameraDisplayMode();
  renderDiagnostics();
  setCameraStatus(
    "Camera not started. Allow access to begin. BlazePose runs in this browser.",
    "idle"
  );
  refreshCameraDevices();
})();
