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

  const ROW_STRIDE_PX = 36; // 30px height + 6px vertical gap
  const FRAME_INTERVAL_MS = 250; // 4.0 FPS

  // DOM Elements
  const videoEl = document.getElementById("cameraVideo");
  const canvasEl = document.getElementById("samplerCanvas");
  const ctx = canvasEl.getContext("2d");
  const cameraPaneEl = document.getElementById("cameraPane");
  const cameraStatusEl = document.getElementById("cameraStatus");
  const cameraSelectEl = document.getElementById("cameraSelect");
  const fullFrameToggleEl = document.getElementById("fullFrameToggle");
  const framingGuideToggleEl = document.getElementById("framingGuideToggle");
  const framingGuideEl = document.getElementById("framingGuide");
  const cameraFraming = window.WatchLineCameraFraming;

  const btnStartStop = document.getElementById("btnStartStop");
  const btnSimFall = document.getElementById("btnSimFall");
  const btnReset = document.getElementById("btnReset");
  const voiceCaptionEl = document.getElementById("voiceCaption");

  const narrativeTextEl = document.getElementById("narrativeText");
  const metricTimeEl = document.getElementById("metricTime");
  const metricFramesEl = document.getElementById("metricFrames");
  const metricCostEl = document.getElementById("metricCost");
  const barsContainerEl = document.getElementById("barsContainer");
  const footerTextEl = document.getElementById("footerText");
  const diagnosticsOutputEl = document.getElementById("diagnosticsOutput");

  const SpeechRecognitionCtor =
    window.SpeechRecognition || window.webkitSpeechRecognition || null;
  const SpeechSynthesisUtteranceCtor = window.SpeechSynthesisUtterance || null;
  const speechSynthesisSupported =
    "speechSynthesis" in window && SpeechSynthesisUtteranceCtor !== null;
  const browserName = /OPR\//i.test(navigator.userAgent)
    ? "Opera"
    : /Edg\//i.test(navigator.userAgent)
      ? "Edge"
      : /Chrome\//i.test(navigator.userAgent)
        ? "Chrome"
        : "Other";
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
    outgoing_width: canvasEl.width,
    outgoing_height: canvasEl.height,
    frame_fit_mode: "contain",
    preview_mirrored: true,
  };
  let serverDiagnostics = null;

  function renderDiagnostics() {
    const vision = (serverDiagnostics && serverDiagnostics.vision) || {};
    const gemini = (serverDiagnostics && serverDiagnostics.gemini) || {};
    const val = (value) => (value === undefined || value === null ? "n/a" : value);
    diagnosticsOutputEl.textContent = [
      "VISION",
      `Frames received / decoded: ${val(vision.frames_received)} / ${val(vision.frames_decoded)}`,
      `MediaPipe initialized: ${val(vision.model_initialized)}`,
      `Poses / person present: ${val(vision.poses_detected)} / ${val(vision.person_present)}`,
      `Visible core landmarks: ${val(vision.visible_core_landmarks)}`,
      `Frame: ${val(vision.frame_width)} x ${val(vision.frame_height)}; Stage 1: ${val(vision.stage1_ms)}`,
      "",
      "GEMINI",
      `Status / model: ${val(gemini.status)} / ${val(gemini.model)}`,
      `Last success: ${val(gemini.last_success_at)}`,
      `Duration / tokens in-out-thinking: ${val(gemini.duration_ms)} ms / ${val(gemini.input_tokens)}-${val(gemini.output_tokens)}-${val(gemini.thinking_tokens)}`,
      `Error: ${val(gemini.error)}`,
      "",
      "CAMERA",
      `Source dimensions: ${val(voiceDiagnostics.camera_width)} x ${val(voiceDiagnostics.camera_height)}`,
      `Outgoing dimensions: ${val(voiceDiagnostics.outgoing_width)} x ${val(voiceDiagnostics.outgoing_height)}`,
      `Frame mode: ${val(voiceDiagnostics.frame_fit_mode)}; preview mirrored: ${val(voiceDiagnostics.preview_mirrored)}`,
      "",
      "VOICE",
      `Browser / recognition / synthesis: ${voiceDiagnostics.browser} / ${voiceDiagnostics.speech_recognition_supported} / ${voiceDiagnostics.speech_synthesis_supported}`
      `Microphone / TTS / STT: ${voiceDiagnostics.microphone_permission} / ${voiceDiagnostics.tts_status} / ${voiceDiagnostics.stt_status}`,
      `TTS finish to STT start: ${val(voiceDiagnostics.stt_start_delay_ms)} ms`,
      `Transcript: ${voiceDiagnostics.last_transcript || "none"}`,
      `Recognition error: ${voiceDiagnostics.last_recognition_error || "none"}`,
    ].join("\n");
  }

  function publishClientDiagnostics() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "client_diagnostics", ...voiceDiagnostics }));
    }
    renderDiagnostics();
  }

  // State
  let ws = null;
  let mediaStream = null;
  let sampleTimer = null;
  let running = false;
  let hasNarrative = false;
  let escalationState = "MONITORING";
  let alertActive = false;
  let simulationMode = false;
  let confidenceSource = "unavailable";
  let reconnectTimerId = null;
  let selectedCameraDeviceId = "";
  let activeCameraTrack = null;
  let activeCameraTrackEndedHandler = null;

  let currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));

  // Persistent DOM row map keyed by class_id
  const barRows = new Map();

  function initBarRows() {
    CLASS_LABELS.forEach((label, index) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.dataset.classId = label;
      row.setAttribute("role", "listitem");
      row.style.transform = `translateY(${index * ROW_STRIDE_PX}px)`;

      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.setAttribute("role", "meter");
      fill.setAttribute("aria-label", label);
      fill.setAttribute("aria-valuemin", "0");
      fill.setAttribute("aria-valuemax", "100");

      const text = document.createElement("div");
      text.className = "bar-label";
      text.textContent = `0.0% ${label}`;

      row.appendChild(fill);
      row.appendChild(text);
      barsContainerEl.appendChild(row);
      barRows.set(label, { row, fill, text });
    });
    renderBars(currentScores);
  }

  function renderBars(scores = null) {
    if (scores && typeof scores === "object") {
      currentScores = { ...currentScores, ...scores };
    }
    const scoresAvailable = confidenceSource !== "unavailable";
    const possibleFallScore = Number(currentScores["POSSIBLE FALL · REVIEW"] || 0);
    const fallAlertOverride =
      scoresAvailable &&
      (escalationState !== "MONITORING" || possibleFallScore >= 45.0);

    const ranked = [...CLASS_LABELS].sort(
      (a, b) => Number(currentScores[b] || 0) - Number(currentScores[a] || 0)
    );

    barsContainerEl.classList.toggle("scores-unavailable", !scoresAvailable);
    ranked.forEach((label, rankIndex) => {
      const val = Math.max(0, Math.min(100, Number(currentScores[label] || 0)));
      const entry = barRows.get(label);
      if (!entry) return;

      const { row, fill, text } = entry;
      row.style.transform = `translateY(${rankIndex * ROW_STRIDE_PX}px)`;
      fill.style.width = scoresAvailable ? `${val.toFixed(1)}%` : "0%";
      if (scoresAvailable) {
        fill.setAttribute("aria-valuenow", val.toFixed(1));
        fill.setAttribute("aria-valuetext", `${val.toFixed(1)} percent`);
        text.textContent = `${val.toFixed(1)}% ${label}`;
      } else {
        fill.removeAttribute("aria-valuenow");
        fill.setAttribute("aria-valuetext", "Activity score unavailable until Gemini returns a valid analysis");
        text.textContent = `—% ${label}`;
      }

      row.classList.remove("is-alert", "is-top");
      if (label === "POSSIBLE FALL · REVIEW" && fallAlertOverride) {
        row.classList.add("is-alert");
      } else if (scoresAvailable && rankIndex === 0 && !fallAlertOverride) {
        row.classList.add("is-top");
      }
    });
  }

  function formatTime(seconds) {
    const s = Math.max(0, Math.floor(Number(seconds) || 0));
    return `${String(s).padStart(3, "0")} S`;
  }

  function formatFrames(frames) {
    const f = Math.max(0, Math.floor(Number(frames) || 0));
    return String(f).padStart(4, "0");
  }

  function formatCost(costUsd, uncertain) {
    const c = Number(costUsd) || 0;
    return `${c.toFixed(6)}${uncertain ? " + ?" : ""}`;
  }

  function setCameraStatus(message, state = "idle") {
    cameraStatusEl.textContent = message;
    cameraStatusEl.dataset.state = state;
  }

  function applyCameraDisplayMode() {
    const showFullFrame = fullFrameToggleEl.checked;
    cameraPaneEl.classList.toggle("is-cropped", !showFullFrame);
    framingGuideEl.hidden = !framingGuideToggleEl.checked;
    voiceDiagnostics.frame_fit_mode = showFullFrame ? "contain" : "cover";
    publishClientDiagnostics();
  }

  async function refreshCameraDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      cameraSelectEl.disabled = true;
      cameraSelectEl.innerHTML = '<option value="">Camera selection unavailable</option>';
      return;
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter((device) => device.kind === "videoinput");
      const preferredId = selectedCameraDeviceId || cameraSelectEl.value;
      cameraSelectEl.innerHTML = "";
      const defaultOption = document.createElement("option");
      defaultOption.value = "";
      defaultOption.textContent = "Default camera";
      cameraSelectEl.appendChild(defaultOption);
      cameras.forEach((device, index) => {
        const option = document.createElement("option");
        option.value = device.deviceId;
        option.textContent = device.label || `Camera ${index + 1}`;
        cameraSelectEl.appendChild(option);
      });
      cameraSelectEl.disabled = cameras.length === 0;
      if (preferredId && cameras.some((device) => device.deviceId === preferredId)) {
        cameraSelectEl.value = preferredId;
      } else if (preferredId) {
        selectedCameraDeviceId = "";
        cameraSelectEl.value = "";
        if (running) {
          stopMonitoring();
          setCameraStatus("SELECTED CAMERA DISCONNECTED. CHOOSE AN AVAILABLE CAMERA AND RESTART.", "error");
        }
      }
    } catch (error) {
      cameraSelectEl.disabled = true;
      setCameraStatus("CAMERA LIST UNAVAILABLE. THE DEFAULT CAMERA CAN STILL BE USED.", "error");
    }
  }

  function updateCameraDimensions() {
    const track = activeCameraTrack;
    const trackSettings = track && typeof track.getSettings === "function" ? track.getSettings() : {};
    voiceDiagnostics.camera_width = videoEl.videoWidth || trackSettings.width || null;
    voiceDiagnostics.camera_height = videoEl.videoHeight || trackSettings.height || null;
    voiceDiagnostics.outgoing_width = canvasEl.width;
    voiceDiagnostics.outgoing_height = canvasEl.height;
    voiceDiagnostics.preview_mirrored = true;
    voiceDiagnostics.frame_fit_mode = fullFrameToggleEl.checked ? "contain" : "cover";
    publishClientDiagnostics();
  }

  // Half-Duplex Voice Agent (TTS + STT)
  let activeRecognition = null;
  let listenTimeoutId = null;
  let tailTimerId = null;
  let captionHideTimerId = null;
  let voiceHandled = false;

  function setVoiceDiagnostics(changes) {
    Object.assign(voiceDiagnostics, changes);
    publishClientDiagnostics();
  }

  function showCaption(text, autoHideMs = null) {
    if (captionHideTimerId) {
      clearTimeout(captionHideTimerId);
      captionHideTimerId = null;
    }
    if (!text) {
      voiceCaptionEl.hidden = true;
      voiceCaptionEl.textContent = "";
      return;
    }
    voiceCaptionEl.textContent = text;
    voiceCaptionEl.hidden = false;
    if (autoHideMs) {
      captionHideTimerId = setTimeout(() => {
        voiceCaptionEl.hidden = true;
      }, autoHideMs);
    }
  }

  function stopRecognition() {
    if (!activeRecognition) return;
    try {
      activeRecognition.onresult = null;
      activeRecognition.onerror = null;
      activeRecognition.onend = null;
      activeRecognition.onstart = null;
      activeRecognition.abort();
    } catch (err) {
      setVoiceDiagnostics({
        last_recognition_error: `abort failed: ${String(err.message || err)}`,
      });
    }
    activeRecognition = null;
  }

  function stopListening() {
    if (tailTimerId) {
      clearTimeout(tailTimerId);
      tailTimerId = null;
    }
    if (listenTimeoutId) {
      clearTimeout(listenTimeoutId);
      listenTimeoutId = null;
    }
    stopRecognition();
    setVoiceDiagnostics({ stt_status: "idle" });
  }

  function stopAllVoice() {
    stopListening();
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setVoiceDiagnostics({ tts_status: "idle" });
    showCaption(null);
  }

  function startListening(listenSec) {
    stopListening();
    voiceHandled = false;

    const durationMs = Math.max(1000, Number(listenSec) * 1000);
    listenTimeoutId = setTimeout(() => {
      listenTimeoutId = null;
      stopRecognition();
      setVoiceDiagnostics({
        stt_status: voiceHandled ? "final transcript sent; server response pending" : "timed out without final transcript",
      });
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "voice_timeout" }));
      }
    }, durationMs);

    if (!SpeechRecognitionCtor) {
      setVoiceDiagnostics({
        stt_status: "unsupported",
        last_recognition_error: `SpeechRecognition is unavailable in ${browserName}; use Chrome or Edge.`,
      });
      showCaption(`SPEECH RECOGNITION IS UNAVAILABLE IN ${browserName.toUpperCase()}. USE CHROME OR EDGE.`);
      return;
    }

    if (voiceDiagnostics.microphone_permission !== "granted") {
      setVoiceDiagnostics({
        stt_status: "microphone unavailable",
        last_recognition_error: "Microphone access was not granted.",
      });
      return;
    }

    try {
      const rec = new SpeechRecognitionCtor();
      rec.lang = "en-US";
      rec.interimResults = true;
      rec.continuous = true;

      rec.onresult = (event) => {
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const result = event.results[i];
          const transcript = (result[0]?.transcript || "").trim();
          if (!transcript) continue;
          showCaption(transcript);
          if (result.isFinal && !voiceHandled && ws && ws.readyState === WebSocket.OPEN) {
            voiceHandled = true;
            setVoiceDiagnostics({
              stt_status: "final transcript sent",
              last_transcript: transcript,
              last_recognition_error: "",
            });
            ws.send(
              JSON.stringify({
                type: "voice_result",
                transcript,
                is_final: true,
              })
            );
            stopRecognition();
          }
        }
      };

      rec.onerror = (event) => {
        const error = event.error || "unknown";
        const permissionError = error === "not-allowed" || error === "service-not-allowed";
        setVoiceDiagnostics({
          stt_status: `error: ${error}`,
          last_recognition_error: error,
        });
        if (permissionError) {
          if (listenTimeoutId) {
            clearTimeout(listenTimeoutId);
            listenTimeoutId = null;
          }
          stopRecognition();
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "voice_timeout" }));
          }
          showCaption("MICROPHONE ACCESS WAS DENIED. CHECK BROWSER PERMISSIONS.");
        }
      };

      rec.onstart = () => {
        const sttStartedAt = performance.now();
        setVoiceDiagnostics({
          stt_status: "listening",
          stt_started_at_ms: sttStartedAt,
          stt_start_delay_ms:
            voiceDiagnostics.tts_finished_at_ms === null
              ? null
              : Math.round(sttStartedAt - voiceDiagnostics.tts_finished_at_ms),
        });
      };
      rec.onend = () => {
        if (activeRecognition === rec) {
          activeRecognition = null;
          if (!voiceHandled) {
            setVoiceDiagnostics({
              stt_status: "recognition ended before a final transcript",
              last_recognition_error: "Speech recognition ended unexpectedly.",
            });
          }
        }
      };

      activeRecognition = rec;
      rec.start();
      setVoiceDiagnostics({ stt_status: "starting" });
    } catch (err) {
      activeRecognition = null;
      setVoiceDiagnostics({
        stt_status: "failed to start",
        last_recognition_error: String(err.message || err),
      });
      showCaption(`SPEECH RECOGNITION FAILED: ${String(err.message || err).toUpperCase()}`);
    }
  }

  function speakAndMaybeListen(speakText, listenSec) {
    // Half-duplex rule: abort STT before TTS speaks
    stopListening();
    setVoiceDiagnostics({
      tts_finished_at_ms: null,
      stt_started_at_ms: null,
      stt_start_delay_ms: null,
    });

    if (!speakText) {
      if (listenSec && listenSec > 0) {
        startListening(listenSec);
      }
      return;
    }

    showCaption(speakText, listenSec ? null : 4500);

    const onSpeechFinished = (status = "finished") => {
      setVoiceDiagnostics({
        tts_status: status,
        tts_finished_at_ms: performance.now(),
      });
      if (listenSec && listenSec > 0) {
        setVoiceDiagnostics({ stt_status: "waiting for 300 ms audio tail" });
        tailTimerId = setTimeout(() => {
          startListening(listenSec);
        }, 300); // 300ms acoustic tail delay
      }
    };

    if (speechSynthesisSupported) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtteranceCtor(speakText);
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      let settled = false;
      const finishOnce = () => {
        if (settled) return;
        settled = true;
        onSpeechFinished("finished");
      };
      utterance.onend = finishOnce;
      utterance.onerror = (event) => {
        if (settled) return;
        settled = true;
        onSpeechFinished(`error: ${event.error || "unknown"}`);
      };
      setVoiceDiagnostics({ tts_status: "speaking" });
      try {
        window.speechSynthesis.speak(utterance);
      } catch (err) {
        onSpeechFinished(`failed: ${String(err.message || err)}`);
      }
    } else {
      setVoiceDiagnostics({
        tts_status: "unsupported",
        last_recognition_error: "Speech synthesis is unavailable in this browser.",
      });
      showCaption("SPEECH OUTPUT IS UNAVAILABLE IN THIS BROWSER.");
      onSpeechFinished("unsupported");
    }
  }

  // WebSocket Connection
  function connectWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    if (reconnectTimerId) {
      clearTimeout(reconnectTimerId);
      reconnectTimerId = null;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws = socket;

    socket.onopen = () => {
      if (ws !== socket) return;
      publishClientDiagnostics();
      // Simulation suppression is session-scoped on the server. Re-assert it
      // after reconnect before any new camera frames can be analysed.
      if (simulationMode) {
        socket.send(JSON.stringify({ type: "simulate_fall" }));
      }
    };

    socket.onmessage = (event) => {
      if (ws !== socket) return;
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (err) {
        setVoiceDiagnostics({
          last_recognition_error: `Invalid server message: ${String(err.message || err)}`,
        });
        return;
      }

      if (msg.type === "runtime_status") {
        const status = msg.gemini_status || "UNKNOWN";
        if (status === "UNCONFIGURED" || status === "DISABLED") {
          confidenceSource = "unavailable";
          currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));
          renderBars();
          narrativeTextEl.textContent =
            `LOCAL POSE MONITORING ACTIVE. GEMINI ${status}. ACTIVITY CATEGORIES NEED A VALID GEMINI API KEY.`;
          narrativeTextEl.classList.remove("is-muted");
        } else {
          narrativeTextEl.textContent = "CAMERA CONNECTED. WAITING FOR THE FIRST ACTIVITY ANALYSIS.";
          narrativeTextEl.classList.add("is-muted");
        }
        if (msg.model_initialized === false) {
          setCameraStatus("MEDIAPIPE MODEL IS NOT INITIALIZED. CHECK SERVER /HEALTH AND MODEL FILE.", "error");
        }
      } else if (msg.type === "telemetry_tick") {
        metricTimeEl.textContent = formatTime(msg.elapsed_sec);
        metricFramesEl.textContent = formatFrames(msg.frames);
        metricCostEl.textContent = formatCost(msg.cost_usd, msg.cost_uncertain);
        if (msg.footer_text) footerTextEl.textContent = msg.footer_text;
        if (msg.diagnostics) {
          serverDiagnostics = msg.diagnostics;
          if (
            running &&
            !hasNarrative &&
            !alertActive &&
            ["DISABLED", "UNCONFIGURED"].includes(serverDiagnostics.gemini?.status)
          ) {
            narrativeTextEl.textContent =
              "LOCAL POSE MONITORING ACTIVE. GEMINI ANALYSIS IS NOT CONFIGURED.";
            narrativeTextEl.classList.remove("is-muted");
          }
          renderDiagnostics();
        }
      } else if (msg.type === "vlm_status") {
        if (msg.status) {
          serverDiagnostics = serverDiagnostics || {};
          serverDiagnostics.gemini = {
            ...(serverDiagnostics.gemini || {}),
            status: msg.status,
            model: msg.model,
            error: msg.error || null,
            last_success_at: msg.last_success_at || null,
            duration_ms: msg.duration_ms || null,
          };
          renderDiagnostics();
        }
        if (msg.in_flight) {
          narrativeTextEl.textContent = "REVIEWING TEMPORAL FRAME WINDOW...";
          narrativeTextEl.classList.add("is-muted");
        } else if (msg.error) {
          narrativeTextEl.textContent = `GEMINI ERROR: ${msg.error}`;
          narrativeTextEl.classList.remove("is-muted");
        }
      } else if (msg.type === "vlm_result") {
        hasNarrative = true;
        if (msg.is_simulated || msg.classification_source === "SIMULATED") {
          simulationMode = true;
          confidenceSource = "simulation";
          narrativeTextEl.textContent = `SIMULATED EVENT · ${msg.narrative || "FALL TEST"} · NO REAL ALERTS WILL BE SENT`;
          setCameraStatus("SIMULATION MODE ACTIVE · RESET BEFORE LIVE MONITORING. NO WEBHOOK OR SMS WILL BE SENT.", "error");
          if (msg.scores) renderBars(msg.scores);
        } else if (msg.classification_source === "LOCAL_POSE_ONLY") {
          confidenceSource = "unavailable";
          currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));
          renderBars();
          narrativeTextEl.textContent =
            `${msg.narrative || "LOCAL POSE ONLY"} · ACTIVITY PERCENTAGES UNAVAILABLE. SET GEMINI_API_KEY IN THE SERVER ENVIRONMENT.`;
        } else {
          confidenceSource = msg.scores ? "gemini" : "unavailable";
          narrativeTextEl.textContent = msg.narrative || "NO SUMMARY AVAILABLE.";
          if (msg.scores) renderBars(msg.scores);
        }
        narrativeTextEl.classList.remove("is-muted");
        metricCostEl.textContent = formatCost(msg.cost_usd, msg.cost_uncertain);
        if (msg.footer_text) footerTextEl.textContent = msg.footer_text;
      } else if (msg.type === "diagnostic_error") {
        const area = String(msg.area || "SYSTEM").toUpperCase();
        narrativeTextEl.textContent = `${area} ERROR: ${msg.error}`;
        narrativeTextEl.classList.remove("is-muted");
        if (msg.area === "vision") setCameraStatus(`FRAME ERROR: ${msg.error}`, "error");
      } else if (msg.type === "escalation_update") {
        escalationState = msg.state || "MONITORING";
        alertActive = Boolean(msg.alert_active);
        renderBars(currentScores);

        if (msg.dispatch_status) {
          footerTextEl.textContent = `ALERT DELIVERY: ${msg.dispatch_status}`;
          if (msg.dispatch_status === "SIMULATION_SUPPRESSED") {
            setCameraStatus("SIMULATION COMPLETE · NO EXTERNAL ALERT WAS SENT.", "error");
          } else if (msg.dispatch_status === "NOT_CONFIGURED") {
            setCameraStatus("NO ALERT DESTINATION CONFIGURED · NOTHING WAS SENT.", "error");
          } else if (msg.dispatch_status === "FAILED") {
            setCameraStatus("ALERT DELIVERY FAILED · CHECK SERVER LOGS AND PROVIDER SETTINGS.", "error");
          } else if (msg.dispatch_status === "ACCEPTED_BY_PROVIDER") {
            setCameraStatus("PROVIDER ACCEPTED THE ALERT. CHECK THE PROVIDER FOR FINAL DELIVERY STATUS.", "active");
          }
        }
        if (msg.speak_text) {
          speakAndMaybeListen(msg.speak_text, msg.listen_sec);
        } else if (escalationState === "MONITORING" && !alertActive) {
          stopAllVoice();
        }
      }
    };

    socket.onclose = () => {
      if (ws === socket) ws = null;
      // A replaced socket may close after a camera switch; do not spawn a
      // duplicate reconnect while its replacement is already connecting/open.
      if (!running || ws !== null) return;
      setCameraStatus("WEBSOCKET DISCONNECTED · RECONNECTING…", "error");
      if (reconnectTimerId) clearTimeout(reconnectTimerId);
      reconnectTimerId = setTimeout(() => {
        reconnectTimerId = null;
        if (running) connectWebSocket();
      }, 1000);
    };

    socket.onerror = () => {
      if (ws !== socket) return;
      narrativeTextEl.textContent = "WEBSOCKET CONNECTION ERROR. CHECK SERVER STATUS.";
      narrativeTextEl.classList.remove("is-muted");
    };
  }

  function captureAndSendFrame() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) return;

    try {
      const frameInfo = fullFrameToggleEl.checked
        ? cameraFraming.drawContainedFrame(ctx, videoEl, canvasEl)
        : cameraFraming.drawCoverFrame(ctx, videoEl, canvasEl);
      voiceDiagnostics.camera_width = frameInfo.sourceWidth;
      voiceDiagnostics.camera_height = frameInfo.sourceHeight;
      voiceDiagnostics.outgoing_width = frameInfo.outputWidth;
      voiceDiagnostics.outgoing_height = frameInfo.outputHeight;
      voiceDiagnostics.frame_fit_mode = fullFrameToggleEl.checked ? "contain" : "cover";
      voiceDiagnostics.preview_mirrored = true;

      const dataUrl = canvasEl.toDataURL("image/jpeg", 0.75);
      const jpegB64 = dataUrl.split(",", 2)[1];
      if (!jpegB64) throw new Error("Could not encode a camera frame.");
      ws.send(
        JSON.stringify({
          type: "frame",
          jpeg_b64: jpegB64,
          client_ts: Date.now() / 1000,
        })
      );
      renderDiagnostics();
    } catch (error) {
      setCameraStatus(`FRAME CAPTURE FAILED: ${String(error.message || error)}`, "error");
      narrativeTextEl.textContent = "CAMERA FRAME CAPTURE FAILED. CHECK THE SELECTED CAMERA AND RESTART.";
      narrativeTextEl.classList.remove("is-muted");
      console.error("WatchLine frame capture failed:", error);
    }
  }

  function waitForVideoMetadata(video, timeoutMs = 10000) {
    if (video.readyState >= 1 && video.videoWidth > 0 && video.videoHeight > 0) {
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      let timer;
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
        reject(new Error("Camera started but did not provide video frames. Check the camera connection."));
      }, timeoutMs);
    });
  }

  async function requestCameraStream() {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      throw new Error("Camera access is unavailable. Open WatchLine on localhost or HTTPS in a supported browser.");
    }

    const videoConstraints = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    };
    if (selectedCameraDeviceId) {
      videoConstraints.deviceId = { exact: selectedCameraDeviceId };
    }

    try {
      return await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: true,
      });
    } catch (audioError) {
      // Keep camera monitoring available when microphone permission is denied.
      // SpeechRecognition will then report whether voice input is actually usable.
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });
        voiceDiagnostics.microphone_permission =
          `unavailable: ${audioError.name || "audio permission or device"}`;
        return stream;
      } catch (videoError) {
        throw videoError;
      }
    }
  }

  async function startMonitoring() {
    if (running) return;
    if (simulationMode) {
      setCameraStatus("SIMULATION MODE IS ACTIVE. PRESS RESET BEFORE STARTING LIVE MONITORING.", "error");
      return;
    }

    setCameraStatus("REQUESTING CAMERA ACCESS…");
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

      const settings = activeCameraTrack.getSettings ? activeCameraTrack.getSettings() : {};
      voiceDiagnostics.microphone_permission =
        mediaStream.getAudioTracks().length > 0
          ? "granted"
          : (voiceDiagnostics.microphone_permission.startsWith("unavailable")
              ? voiceDiagnostics.microphone_permission
              : "no audio track");
      voiceDiagnostics.camera_width = videoEl.videoWidth || settings.width || null;
      voiceDiagnostics.camera_height = videoEl.videoHeight || settings.height || null;
      updateCameraDimensions();

      if (activeCameraTrackEndedHandler) {
        activeCameraTrack.removeEventListener("ended", activeCameraTrackEndedHandler);
      }
      activeCameraTrackEndedHandler = () => {
        if (!running) return;
        stopMonitoring();
        setCameraStatus("CAMERA DISCONNECTED OR STOPPED. RECONNECT IT AND PRESS START.", "error");
      };
      activeCameraTrack.addEventListener("ended", activeCameraTrackEndedHandler, { once: true });

      running = true;
      btnStartStop.textContent = "STOP";
      btnStartStop.classList.add("is-active");
      btnStartStop.setAttribute("aria-pressed", "true");
      narrativeTextEl.textContent = "LOCAL CAMERA CONNECTED. WAITING FOR ACTIVITY ANALYSIS...";
      narrativeTextEl.classList.add("is-muted");
      setCameraStatus(
        `LIVE CAMERA ${voiceDiagnostics.camera_width}×${voiceDiagnostics.camera_height} · ${fullFrameToggleEl.checked ? "FULL FRAME" : "CROPPED"} · KEEP YOUR WHOLE BODY IN VIEW. MOVE THE CAMERA FARTHER BACK OR USE A WIDER-ANGLE CAMERA IF NEEDED.`,
        "active"
      );

      await refreshCameraDevices();
      if (!running) return;
      publishClientDiagnostics();
      if (!SpeechRecognitionCtor) {
        showCaption(`SPEECH RECOGNITION IS UNAVAILABLE IN ${browserName.toUpperCase()}. CAMERA ANALYSIS CAN STILL RUN.`);
      } else if (voiceDiagnostics.microphone_permission !== "granted") {
        showCaption("MICROPHONE ACCESS IS UNAVAILABLE. CAMERA ANALYSIS WILL RUN WITHOUT VOICE RESPONSES.");
      }

      connectWebSocket();
      if (sampleTimer) clearInterval(sampleTimer);
      sampleTimer = setInterval(captureAndSendFrame, FRAME_INTERVAL_MS);
      captureAndSendFrame();
    } catch (error) {
      if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
        mediaStream = null;
      }
      videoEl.srcObject = null;
      activeCameraTrack = null;
      voiceDiagnostics.microphone_permission =
        error && (error.name === "NotAllowedError" || error.name === "PermissionDeniedError")
          ? "denied"
          : voiceDiagnostics.microphone_permission;
      const message = cameraFraming.cameraErrorMessage(error);
      setCameraStatus(message, "error");
      narrativeTextEl.textContent = message.toUpperCase();
      narrativeTextEl.classList.remove("is-muted");
      publishClientDiagnostics();
      console.error("WatchLine camera startup failed:", error);
      return;
    }
  }

  function stopMonitoring() {
    running = false;
    btnStartStop.textContent = "START";
    btnStartStop.classList.remove("is-active");
    btnStartStop.setAttribute("aria-pressed", "false");

    if (sampleTimer) {
      clearInterval(sampleTimer);
      sampleTimer = null;
    }
    if (reconnectTimerId) {
      clearTimeout(reconnectTimerId);
      reconnectTimerId = null;
    }
    if (activeCameraTrack && activeCameraTrackEndedHandler) {
      activeCameraTrack.removeEventListener("ended", activeCameraTrackEndedHandler);
    }
    activeCameraTrackEndedHandler = null;
    activeCameraTrack = null;
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    videoEl.srcObject = null;
    stopAllVoice();
    if (ws) {
      const socket = ws;
      ws = null;
      socket.close();
    }
    if (!simulationMode) setCameraStatus("MONITORING STOPPED · CAMERA RELEASED");
  }

  btnStartStop.addEventListener("click", () => {
    if (running) {
      stopMonitoring();
    } else {
      startMonitoring();
    }
  });

  btnSimFall.addEventListener("click", () => {
    simulationMode = true;
    setCameraStatus("SIMULATION MODE · NO EXTERNAL WEBHOOK OR SMS WILL BE SENT. PRESS RESET TO EXIT.", "error");
    if (running) {
      narrativeTextEl.textContent = "SIMULATED FALL TEST REQUESTED. LIVE CAMERA SAMPLING CONTINUES; ALERT DELIVERY IS SUPPRESSED.";
      narrativeTextEl.classList.remove("is-muted");
    } else {
      narrativeTextEl.textContent = "SIMULATED FALL TEST · NO CAMERA OR EXTERNAL ALERT IS REQUIRED.";
      narrativeTextEl.classList.remove("is-muted");
    }
    connectWebSocket();
    const sendSim = () => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "simulate_fall" }));
      }
    };
    if (ws && ws.readyState === WebSocket.OPEN) {
      sendSim();
    } else if (ws && ws.readyState === WebSocket.CONNECTING) {
      ws.addEventListener("open", sendSim, { once: true });
    } else {
      setCameraStatus("SIMULATION COULD NOT CONNECT TO THE SERVER. CHECK THAT WATCHLINE IS RUNNING.", "error");
    }
  });

  btnReset.addEventListener("click", () => {
    stopAllVoice();
    simulationMode = false;
    hasNarrative = false;
    confidenceSource = "unavailable";
    escalationState = "MONITORING";
    alertActive = false;
    narrativeTextEl.textContent = running ? "LOCAL CAMERA CONNECTED. WAITING FOR ACTIVITY ANALYSIS..." : "AWAITING CAMERA STREAM...";
    narrativeTextEl.classList.add("is-muted");
    metricTimeEl.textContent = "000 S";
    metricFramesEl.textContent = "0000";
    metricCostEl.textContent = "$0.000000";
    footerTextEl.textContent = "SYSTEM RESET / 0 MS";
    serverDiagnostics = null;

    const resetScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));
    renderBars(resetScores);
    setCameraStatus(running ? "LIVE MONITORING · SESSION RESET" : "SESSION RESET · READY TO START", running ? "active" : "idle");

    const sendReset = () => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "reset" }));
        publishClientDiagnostics();
      }
    };
    if (ws && ws.readyState === WebSocket.OPEN) {
      sendReset();
    } else {
      connectWebSocket();
      if (ws && ws.readyState === WebSocket.CONNECTING) {
        ws.addEventListener("open", sendReset, { once: true });
      }
    }
  });

  fullFrameToggleEl.addEventListener("change", () => {
    applyCameraDisplayMode();
    setCameraStatus(
      fullFrameToggleEl.checked
        ? "FULL FRAME: NO CROP. USE GUIDE AND MOVE THE CAMERA FARTHER BACK IF YOUR BODY DOES NOT FIT."
        : "CROPPED CAPTURE: CAMERA INPUT IS CENTER-CROPPED TO THE 16:9 PROCESSING FRAME.",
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

  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener("devicechange", () => {
      refreshCameraDevices();
    });
  }
  applyCameraDisplayMode();
  refreshCameraDevices();
  window.addEventListener("pagehide", stopMonitoring, { once: true });
  setCameraStatus(
    "CAMERA NOT STARTED · ALLOW ACCESS TO BEGIN. KEEP HEAD, HANDS AND FEET VISIBLE; MOVE CAMERA BACK OR USE WIDER ANGLE IF NEEDED."
  );

  initBarRows();
  renderDiagnostics();
})();
