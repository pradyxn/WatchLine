import {
  drawContainedFrame,
  cameraErrorMessage,
  cameraPreviewState,
} from "./camera-framing.mjs";
import {
  isValidActivityScores,
  rankActivityScores,
} from "./activity-scores.mjs";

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

  const btnStartStop = document.getElementById("btnStartStop");
  const btnSimFall = document.getElementById("btnSimFall");
  const btnReset = document.getElementById("btnReset");
  const voiceCaptionEl = document.getElementById("voiceCaption");
  const cameraPaneEl = document.getElementById("cameraPane");
  const cameraSelectEl = document.getElementById("cameraSelect");
  const fullFrameToggleEl = document.getElementById("fullFrameToggle");
  const mirrorPreviewToggleEl = document.getElementById("mirrorPreviewToggle");
  const modeStatusEl = document.getElementById("modeStatus");
  const voiceResponseControlsEl = document.getElementById("voiceResponseControls");
  const voiceResponseStatusEl = document.getElementById("voiceResponseStatus");
  const btnVoiceOkay = document.getElementById("btnVoiceOkay");
  const btnVoiceHelp = document.getElementById("btnVoiceHelp");
  const btnVoiceDispatch = document.getElementById("btnVoiceDispatch");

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
  const browserSpeechRecognitionUsable = SpeechRecognitionCtor !== null && browserName !== "Opera";

  const voiceDiagnostics = {
    browser: browserName,
    speech_recognition_supported: browserSpeechRecognitionUsable,
    speech_synthesis_supported: speechSynthesisSupported,
    microphone_permission: "not requested",
    tts_status: "idle",
    stt_status: "idle",
    tts_finished_at_ms: null,
    stt_started_at_ms: null,
    stt_start_delay_ms: null,
    last_transcript: "",
    last_recognition_error: "",
  };
  let serverDiagnostics = null;
  const cameraDiagnostics = {
    camera_width: 0,
    camera_height: 0,
    outgoing_width: canvasEl.width,
    outgoing_height: canvasEl.height,
    content_width: 0,
    content_height: 0,
    preview_framing: "full frame",
    preview_mirrored: true,
    selected_camera_label: "default camera",
  };
  let activeCameraId = "";
  let reconnectTimerId = null;
  let voiceGeneration = 0;
  let isSimulatedMode = false;
  let voiceSessionActive = false;
  let microphonePermissionGranted = false;
  let listenDeadlineAt = 0;
  let pendingServerCommands = [];
  let pendingActionTimers = new Map();
  let nextActionSequence = 0;

  function renderDiagnostics() {
    const vision = (serverDiagnostics && serverDiagnostics.vision) || {};
    const gemini = (serverDiagnostics && serverDiagnostics.gemini) || {};
    const val = (value) => (value === undefined || value === null ? "n/a" : value);
    diagnosticsOutputEl.textContent = [
      "CAMERA",
      `Camera source: ${val(cameraDiagnostics.camera_width)} x ${val(cameraDiagnostics.camera_height)}`,
      `Outgoing frame: ${val(cameraDiagnostics.outgoing_width)} x ${val(cameraDiagnostics.outgoing_height)}`,
      `Frame content: ${val(cameraDiagnostics.content_width)} x ${val(cameraDiagnostics.content_height)}`,
      `Preview: ${cameraDiagnostics.preview_framing}; mirrored: ${cameraDiagnostics.preview_mirrored}; device: ${cameraDiagnostics.selected_camera_label}`,
      "",
      "VISION",
      `Frames received / decoded: ${val(vision.frames_received)} / ${val(vision.frames_decoded)}`,
      `MediaPipe initialized: ${val(vision.model_initialized)}`,
      `Poses / person present: ${val(vision.poses_detected)} / ${val(vision.person_present)}`,
      `Visible core landmarks: ${val(vision.visible_core_landmarks)}`,
      `Frame: ${val(vision.frame_width)} x ${val(vision.frame_height)}; Stage 1: ${val(vision.stage1_ms)}`,
      "",
      "AI PROVIDERS",
      `Status / provider / model: ${val(gemini.status)} / ${val(gemini.provider)} / ${val(gemini.model)}`,
      `Configured providers: ${Array.isArray(gemini.available_providers) ? gemini.available_providers.join(", ") : "none"}`,
      `Last success: ${val(gemini.last_success_at)}`,
      `Duration / tokens in-out: ${val(gemini.duration_ms)} ms / ${val(gemini.input_tokens)}-${val(gemini.output_tokens)}`,
      `Error: ${val(gemini.error)}`,
      "",
      "VOICE",
      `Browser / recognition / synthesis: ${voiceDiagnostics.browser} / ${voiceDiagnostics.speech_recognition_supported} / ${voiceDiagnostics.speech_synthesis_supported}`,
      `Microphone / TTS / STT: ${voiceDiagnostics.microphone_permission} / ${voiceDiagnostics.tts_status} / ${voiceDiagnostics.stt_status}`,
      `TTS finish to STT start: ${val(voiceDiagnostics.stt_start_delay_ms)} ms`,
      `Transcript: ${voiceDiagnostics.last_transcript || "none"}`,
      `Recognition error: ${voiceDiagnostics.last_recognition_error || "none"}`,
    ].join("\n");
  }

  function publishClientDiagnostics() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "client_diagnostics", ...voiceDiagnostics, ...cameraDiagnostics }));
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

  let currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));
  let hasScoreResult = false;
  let scoreSource = "unavailable";

  // Persistent DOM row map keyed by class_id
  const barRows = new Map();

  function initBarRows() {
    CLASS_LABELS.forEach((label, index) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.dataset.classId = label;
      row.setAttribute("role", "meter");
      row.setAttribute("aria-label", label);
      row.setAttribute("aria-valuemin", "0");
      row.setAttribute("aria-valuemax", "100");
      row.setAttribute("aria-valuetext", "Activity score unavailable until a valid vision analysis is returned");
      row.style.transform = `translateY(${index * ROW_STRIDE_PX}px)`;

      const fill = document.createElement("div");
      fill.className = "bar-fill";

      const text = document.createElement("div");
      text.className = "bar-label";
      text.textContent = `—% ${label}`;

      row.appendChild(fill);
      row.appendChild(text);
      barsContainerEl.appendChild(row);
      barRows.set(label, { row, fill, text });
    });
    renderBars();
  }

  function renderBars(scores = null, source = "gemini") {
    if (scores !== null) {
      if (isValidActivityScores(scores, CLASS_LABELS)) {
        currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, scores[label]]));
        hasScoreResult = true;
        scoreSource = source;
      } else {
        currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));
        hasScoreResult = false;
        scoreSource = "unavailable";
      }
    }

    const possibleFallScore = Number(currentScores["POSSIBLE FALL · REVIEW"] || 0);
    const fallAlertOverride =
      hasScoreResult &&
      (escalationState !== "MONITORING" || possibleFallScore >= 45.0);

    const ranked = hasScoreResult
      ? rankActivityScores(currentScores, CLASS_LABELS)
      : [...CLASS_LABELS];

    barsContainerEl.classList.toggle("scores-unavailable", !hasScoreResult);
    barsContainerEl.dataset.scoreSource = scoreSource;
    barsContainerEl.setAttribute(
      "aria-label",
      hasScoreResult
        ? `Activity confidence percentages from ${scoreSource} analysis`
        : "Activity percentages unavailable until a valid vision analysis is received"
    );

    ranked.forEach((label, rankIndex) => {
      const val = Math.max(0, Math.min(100, Number(currentScores[label] || 0)));
      const entry = barRows.get(label);
      if (!entry) return;

      const { row, fill, text } = entry;
      row.style.transform = `translateY(${rankIndex * ROW_STRIDE_PX}px)`;
      fill.style.width = hasScoreResult ? `${val.toFixed(1)}%` : "0%";

      if (hasScoreResult) {
        text.textContent = `${val.toFixed(1)}% ${label}`;
        row.setAttribute("aria-valuenow", val.toFixed(1));
        row.setAttribute("aria-valuetext", `${val.toFixed(1)} percent`);
      } else {
        text.textContent = `—% ${label}`;
        row.removeAttribute("aria-valuenow");
        row.setAttribute(
          "aria-valuetext",
          "Activity score unavailable until a valid analysis is returned"
        );
      }

      row.classList.remove("is-alert", "is-top");
      if (hasScoreResult && label === "POSSIBLE FALL · REVIEW" && fallAlertOverride) {
        row.classList.add("is-alert");
      } else if (hasScoreResult && rankIndex === 0 && !fallAlertOverride) {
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
    return `$${c.toFixed(6)}${uncertain ? " + ?" : ""}`;
  }

  // Half-Duplex Voice Agent (TTS + STT)
  let activeRecognition = null;
  let whisperRecorder = null;
  let whisperStream = null;
  let whisperChunks = [];
  let whisperFallbackAttempted = false;
  let whisperDeadlineExtended = false;
  let whisperStopTimer = null;
  let listenAttemptId = 0;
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

  function stopWhisperCapture() {
    if (whisperStopTimer) {
      clearTimeout(whisperStopTimer);
      whisperStopTimer = null;
    }
    const recorder = whisperRecorder;
    whisperRecorder = null;
    if (recorder && recorder.state !== "inactive") {
      try { recorder.stop(); } catch (error) { /* already stopped */ }
    }
    if (whisperStream) {
      whisperStream.getTracks().forEach((track) => track.stop());
      whisperStream = null;
    }
    whisperChunks = [];
  }

  async function startWhisperFallback(attemptId) {
    if (
      attemptId !== listenAttemptId ||
      !voiceSessionActive ||
      voiceHandled ||
      whisperFallbackAttempted ||
      (whisperRecorder && whisperRecorder.state !== "inactive")
    ) return;
    whisperFallbackAttempted = true;
    if (listenTimeoutId && !whisperDeadlineExtended) {
      listenDeadlineAt = Math.max(listenDeadlineAt, Date.now()) + 6000;
      whisperDeadlineExtended = true;
      scheduleVoiceTimeout();
    }
    if (!window.MediaRecorder || !navigator.mediaDevices?.getUserMedia) {
      voiceResponseControlsEl.hidden = false;
      voiceResponseStatusEl.textContent = "VOICE RECOGNITION UNAVAILABLE. USE THE RESPONSE BUTTONS.";
      return;
    }
    try {
      setVoiceDiagnostics({ stt_status: "starting Whisper fallback" });
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      });
      if (attemptId !== listenAttemptId || !voiceSessionActive || voiceHandled) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      whisperStream = stream;
      whisperChunks = [];
      const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg"].find(
        (type) => MediaRecorder.isTypeSupported(type)
      );
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      whisperRecorder = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size) whisperChunks.push(event.data);
      };
      recorder.onerror = () => {
        setVoiceDiagnostics({ stt_status: "Whisper audio capture failed" });
        stopWhisperCapture();
      };
      recorder.onstop = async () => {
        const blob = new Blob(whisperChunks, { type: recorder.mimeType || "audio/webm" });
        if (whisperStream) whisperStream.getTracks().forEach((track) => track.stop());
        whisperStream = null;
        whisperRecorder = null;
        whisperChunks = [];
        if (attemptId !== listenAttemptId || voiceHandled || !voiceSessionActive || !blob.size) return;
        try {
          const form = new FormData();
          form.append("file", blob, "voice-checkin.webm");
          setVoiceDiagnostics({ stt_status: "transcribing voice response" });
          const response = await fetch("/api/transcribe", { method: "POST", body: form });
          const payload = await response.json();
          if (!response.ok) throw new Error(payload.detail || ("HTTP " + response.status));
          const transcript = String(payload.transcript || "").trim();
          if (transcript && attemptId === listenAttemptId && !voiceHandled) {
            showCaption(transcript);
            submitVoiceIntent(transcript, `${String(payload.provider || "WHISPER").toUpperCase()} WHISPER`);
          } else {
            setVoiceDiagnostics({ stt_status: "Whisper returned no transcript" });
            voiceResponseControlsEl.hidden = false;
            voiceResponseStatusEl.textContent = "I COULD NOT HEAR A CLEAR RESPONSE. USE THE BUTTONS BELOW.";
          }
        } catch (error) {
          setVoiceDiagnostics({
            stt_status: "Whisper fallback unavailable",
            last_recognition_error: String(error.message || error),
          });
          voiceResponseControlsEl.hidden = false;
          voiceResponseStatusEl.textContent = "VOICE TRANSCRIPTION UNAVAILABLE. USE THE RESPONSE BUTTONS.";
        }
      };
      recorder.start();
      setVoiceDiagnostics({ stt_status: "recording short voice response for Whisper" });
      const remaining = Math.max(1000, listenDeadlineAt - Date.now() - 700);
      whisperStopTimer = setTimeout(() => {
        whisperStopTimer = null;
        if (recorder.state !== "inactive") recorder.stop();
      }, Math.min(4000, remaining));
    } catch (error) {
      const name = error && error.name ? error.name : "WhisperCaptureError";
      setVoiceDiagnostics({ stt_status: "Whisper microphone capture failed", last_recognition_error: name });
      voiceResponseControlsEl.hidden = false;
      voiceResponseStatusEl.textContent = "MICROPHONE CAPTURE FAILED. USE THE RESPONSE BUTTONS.";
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
    listenAttemptId += 1;
    listenDeadlineAt = 0;
    if (tailTimerId) {
      clearTimeout(tailTimerId);
      tailTimerId = null;
    }
    if (listenTimeoutId) {
      clearTimeout(listenTimeoutId);
      listenTimeoutId = null;
    }
    stopRecognition();
    stopWhisperCapture();
    setVoiceDiagnostics({ stt_status: "idle" });
  }

  function stopAllVoice() {
    voiceGeneration += 1;
    voiceSessionActive = false;
    voiceResponseControlsEl.hidden = true;
    stopListening();
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setVoiceDiagnostics({ tts_status: "idle" });
    showCaption(null);
  }

  function scheduleVoiceTimeout() {
    if (listenTimeoutId) clearTimeout(listenTimeoutId);
    listenTimeoutId = setTimeout(() => {
      listenTimeoutId = null;
      if (!voiceHandled && !whisperFallbackAttempted && voiceSessionActive) {
        listenDeadlineAt = Date.now() + 10000;
        whisperDeadlineExtended = true;
        scheduleVoiceTimeout();
        startWhisperFallback(listenAttemptId);
        return;
      }
      const transcriptAlreadyHandled = voiceHandled;
      voiceHandled = true;
      stopRecognition();
      stopWhisperCapture();
      setVoiceDiagnostics({
        stt_status: transcriptAlreadyHandled
          ? "final transcript sent; server response pending"
          : "timed out without final transcript",
      });
      if (voiceSessionActive) sendServerCommand("voice_timeout");
    }, Math.max(0, listenDeadlineAt - Date.now()));
  }

  function startListening(listenSec, existingDeadlineAt = null) {
    stopListening();
    const attemptId = listenAttemptId;
    voiceHandled = false;
    whisperFallbackAttempted = false;
    whisperDeadlineExtended = false;
    if (!voiceSessionActive || !ws || ws.readyState !== WebSocket.OPEN) {
      setVoiceDiagnostics({ stt_status: "voice session is not connected" });
      return;
    }

    const durationMs = Math.max(1000, Number(listenSec) * 1000);
    listenDeadlineAt = existingDeadlineAt || Date.now() + durationMs;
    scheduleVoiceTimeout();

    if (!browserSpeechRecognitionUsable) {
      setVoiceDiagnostics({
        stt_status: "unsupported",
        last_recognition_error: `SpeechRecognition is unavailable in ${browserName}; use the response buttons or Chrome/Edge.`,
      });
      voiceResponseControlsEl.hidden = false;
      voiceResponseStatusEl.textContent =
        "BROWSER SPEECH RECOGNITION UNAVAILABLE OR UNRELIABLE. TRYING WHISPER; USE BUTTONS IF TRANSCRIPTION FAILS.";
      showCaption("BROWSER SPEECH RECOGNITION UNAVAILABLE OR UNRELIABLE. TRYING WHISPER.");
      startWhisperFallback(attemptId);
      return;
    }

    const startRecognition = () => {
      if (
        attemptId !== listenAttemptId ||
        !voiceSessionActive ||
        !ws ||
        ws.readyState !== WebSocket.OPEN ||
        voiceHandled ||
        Date.now() >= listenDeadlineAt
      ) {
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
            if (result.isFinal && !voiceHandled) {
              submitVoiceIntent(transcript, "speech recognition");
            }
          }
        };

        rec.onerror = (event) => {
          const error = event.error || "unknown";
          const permissionError =
            error === "not-allowed" || error === "service-not-allowed";
          setVoiceDiagnostics({
            stt_status: `error: ${error}`,
            microphone_permission: permissionError
              ? "denied"
              : voiceDiagnostics.microphone_permission,
            last_recognition_error: error,
          });
          if (permissionError) {
            voiceResponseControlsEl.hidden = false;
            voiceResponseStatusEl.textContent =
              "MICROPHONE ACCESS WAS DENIED. ALLOW MICROPHONE PERMISSION OR USE THE RESPONSE BUTTONS.";
            showCaption("MICROPHONE ACCESS WAS DENIED. USE THE RESPONSE BUTTONS BELOW.");
          } else {
            stopRecognition();
            startWhisperFallback(attemptId);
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
          voiceResponseStatusEl.textContent = "LISTENING · SAY I'M OKAY OR TELL WATCHLINE YOU NEED HELP.";
        };

        rec.onend = () => {
          if (activeRecognition !== rec) return;
          activeRecognition = null;
          if (
            voiceHandled ||
            !voiceSessionActive ||
            !listenTimeoutId ||
            ["not-allowed", "service-not-allowed"].includes(
              voiceDiagnostics.last_recognition_error
            )
          ) return;

          const remainingMs = listenDeadlineAt - Date.now();
          if (remainingMs <= 0) return;
          setVoiceDiagnostics({
            stt_status: "browser recognition ended without a final transcript; switching to Whisper",
            last_recognition_error: "No final browser transcript was received.",
          });
          startWhisperFallback(attemptId);
        };

        activeRecognition = rec;
        rec.start();
        setVoiceDiagnostics({ stt_status: "starting" });
      } catch (error) {
        activeRecognition = null;
        setVoiceDiagnostics({
          stt_status: "failed to start",
          last_recognition_error: String(error.message || error),
        });
        voiceResponseControlsEl.hidden = false;
        voiceResponseStatusEl.textContent = "BROWSER SPEECH INPUT FAILED. TRYING WHISPER.";
        showCaption("SPEECH RECOGNITION FAILED: " + String(error.message || error).toUpperCase());
        startWhisperFallback(attemptId);
      }
    };

    const requestMicrophoneAndStart = async () => {
      try {
        if (!microphonePermissionGranted && navigator.mediaDevices?.getUserMedia) {
          const audioStream = await navigator.mediaDevices.getUserMedia({
            audio: {
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
            },
            video: false,
          });
          audioStream.getTracks().forEach((track) => track.stop());
          microphonePermissionGranted = true;
          setVoiceDiagnostics({ microphone_permission: "granted" });
        }
        if (attemptId !== listenAttemptId) return;
        startRecognition();
      } catch (error) {
        if (attemptId !== listenAttemptId) return;
        const name = error && error.name ? error.name : "MicrophoneError";
        const denied = name === "NotAllowedError" || name === "PermissionDeniedError";
        setVoiceDiagnostics({
          stt_status: denied ? "microphone permission denied" : "microphone unavailable",
          microphone_permission: denied ? "denied" : "unavailable",
          last_recognition_error: name,
        });
        voiceResponseControlsEl.hidden = false;
        voiceResponseStatusEl.textContent = denied
          ? "MICROPHONE ACCESS WAS DENIED. ALLOW IT IN BROWSER SITE SETTINGS OR USE THE RESPONSE BUTTONS."
          : "MICROPHONE IS UNAVAILABLE. CHECK THE DEVICE OR USE THE RESPONSE BUTTONS.";
        showCaption(voiceResponseStatusEl.textContent);
        // Keep the response window open. The manual controls remain usable.
      }
    };

    requestMicrophoneAndStart();
  }

  function speakAndMaybeListen(speakText, listenSec) {
    // Half-duplex rule: abort STT before TTS speaks.
    stopListening();
    const generation = ++voiceGeneration;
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
      if (generation !== voiceGeneration) return;
      setVoiceDiagnostics({
        tts_status: status,
        tts_finished_at_ms: performance.now(),
      });
      if (listenSec && listenSec > 0) {
        setVoiceDiagnostics({ stt_status: "waiting for 300 ms audio tail" });
        tailTimerId = setTimeout(() => {
          if (generation === voiceGeneration && voiceSessionActive) startListening(listenSec);
          tailTimerId = null;
        }, 300); // Required 300 ms acoustic tail delay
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
      onSpeechFinished();
    }
  }

  function flushPendingServerCommands(socket = ws) {
    if (!socket || socket !== ws || socket.readyState !== WebSocket.OPEN) return;

    while (pendingServerCommands.length > 0) {
      const command = pendingServerCommands.shift();
      try {
        socket.send(JSON.stringify(command));
      } catch (error) {
        pendingServerCommands.unshift(command);
        setVoiceDiagnostics({
          last_recognition_error: `Could not send ${command.type}: ${String(error.message || error)}`,
        });
        return;
      }

      const requestId = command.request_id;
      if (requestId) {
        const timeoutId = setTimeout(() => {
          pendingActionTimers.delete(requestId);
          const message = `SERVER DID NOT ACKNOWLEDGE ${String(command.type).replaceAll("_", " ").toUpperCase()}.`;
          voiceResponseStatusEl.textContent = message;
          if (command.type === "simulate_fall" || command.type === "reset") {
            modeStatusEl.textContent = "ACTION NOT CONFIRMED";
          }
          showCaption(message);
        }, 10000);
        pendingActionTimers.set(requestId, timeoutId);
      }
    }
  }

  function sendServerCommand(type, payload = {}) {
    const requestId = `wl-${Date.now()}-${++nextActionSequence}`;
    pendingServerCommands.push({
      type,
      ...payload,
      request_id: requestId,
    });

    if (!ws || ws.readyState === WebSocket.CLOSED || ws.readyState === WebSocket.CLOSING) {
      ws = null;
      connectWebSocket();
    }
    flushPendingServerCommands();
    return requestId;
  }

  function submitVoiceIntent(transcript, source = "manual response") {
    if (!voiceSessionActive || !ws || ws.readyState !== WebSocket.OPEN) {
      voiceResponseStatusEl.textContent = "VOICE SESSION IS NOT CONNECTED. WAIT FOR THE PROMPT AND TRY AGAIN.";
      return;
    }
    voiceHandled = true;
    if (listenTimeoutId) {
      clearTimeout(listenTimeoutId);
      listenTimeoutId = null;
    }
    if (tailTimerId) {
      clearTimeout(tailTimerId);
      tailTimerId = null;
    }
    stopRecognition();
    stopWhisperCapture();
    setVoiceDiagnostics({
      stt_status: `${source} sent`,
      last_transcript: transcript,
      last_recognition_error: "",
    });
    voiceResponseStatusEl.textContent = "SENDING RESPONSE TO WATCHLINE…";
    sendServerCommand("voice_result", { transcript, is_final: true });
  }

  // WebSocket Connection
  function connectWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws = socket;

    socket.onopen = () => {
      publishClientDiagnostics();
      flushPendingServerCommands(socket);
    };

    socket.onmessage = (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (err) {
        setVoiceDiagnostics({
          last_recognition_error: `Invalid server message: ${String(err.message || err)}`,
        });
        return;
      }

      if (msg.type === "action_ack") {
        const timerId = msg.request_id ? pendingActionTimers.get(msg.request_id) : null;
        if (timerId) {
          clearTimeout(timerId);
          pendingActionTimers.delete(msg.request_id);
        }
        if (!msg.ok) {
          const message = msg.error || `SERVER REJECTED ${String(msg.action || "ACTION").toUpperCase()}.`;
          modeStatusEl.textContent = "ACTION FAILED";
          voiceResponseStatusEl.textContent = message;
          showCaption(message);
        } else if (msg.action === "simulate_fall") {
          modeStatusEl.textContent = "SIMULATION · NO EXTERNAL ALERTS";
          voiceResponseStatusEl.textContent = "SIMULATED FALL RECEIVED. RESPOND BY SPEAKING OR USING THE RESPONSE BUTTONS.";
        } else if (msg.action === "reset") {
          voiceSessionActive = false;
          voiceResponseControlsEl.hidden = true;
          modeStatusEl.textContent = running ? "LIVE CAMERA · LOCAL VISION" : "LOCAL · IDLE";
          voiceResponseStatusEl.textContent = "READY";
        } else if (msg.action === "voice_result") {
          if (msg.result === "UNRECOGNIZED") {
            voiceResponseStatusEl.textContent = "I DID NOT RECOGNISE THAT RESPONSE. SAY I'M OKAY OR I NEED HELP.";
            showCaption("PLEASE SAY I'M OKAY, I'M NOT OKAY, OR CALL EMERGENCY SERVICES.");
          } else if (msg.result === "HELP_CONFIRMATION" || msg.result === "HELP_CONFIRMATION_REQUIRED") {
            voiceResponseStatusEl.textContent = "HELP REQUEST RECEIVED. CONFIRM WHETHER TO ALERT FAMILY OR EMERGENCY SERVICES.";
          } else if (msg.result === "DIRECT_DISPATCH") {
            voiceResponseStatusEl.textContent = msg.simulated
              ? "SIMULATED DISPATCH ONLY · NO EXTERNAL ALERT SENT."
              : "EMERGENCY ACTION REQUESTED. CHECK DELIVERY STATUS.";
          } else if (msg.result === "AFFIRMATIVE") {
            voiceResponseControlsEl.hidden = true;
            voiceResponseStatusEl.textContent = "RESPONSE RECEIVED · MONITORING RESUMED.";
          }
        } else if (msg.action === "voice_timeout") {
          voiceResponseStatusEl.textContent = "NO RESPONSE RECEIVED · WATCHLINE UPDATED THE ESCALATION STATE.";
        }
      } else if (msg.type === "telemetry_tick") {
        metricTimeEl.textContent = formatTime(msg.elapsed_sec);
        metricFramesEl.textContent = formatFrames(msg.frames);
        metricCostEl.textContent = formatCost(msg.cost_usd, msg.cost_uncertain);
        if (msg.footer_text) {
          footerTextEl.textContent = msg.footer_text;
        }
        if (msg.diagnostics) {
          serverDiagnostics = msg.diagnostics;
          if (
            running &&
            !hasNarrative &&
            !alertActive &&
            ["DISABLED", "UNCONFIGURED", "NO_FREE_PROVIDER_CONFIGURED"].includes(serverDiagnostics.gemini?.status)
          ) {
            if (scoreSource !== "pose heuristic") {
              hasScoreResult = false;
              scoreSource = "unavailable";
              renderBars();
            }
            narrativeTextEl.textContent =
              "POSE HEURISTIC ACTIVE. NO FREE VISION PROVIDER IS CONFIGURED; LIVE POSE SCORES REMAIN AVAILABLE.";
            narrativeTextEl.classList.remove("is-muted");
          }
          renderDiagnostics();
        }
      } else if (msg.type === "activity_result") {
        if (msg.activity_scores && !isSimulatedMode) {
          renderBars(msg.activity_scores, "pose heuristic");
        }
        if (msg.diagnostics) {
          serverDiagnostics = serverDiagnostics || {};
          serverDiagnostics.vision = {
            ...(serverDiagnostics.vision || {}),
            ...msg.diagnostics,
            person_present: msg.person_present === true,
            pose_detected: msg.pose_detected === true,
            dominant_activity: msg.dominant_activity || "UNCLEAR / OTHER",
            classifier_status: msg.classifier_status || "UNAVAILABLE",
            classification_source: "POSE_HEURISTIC",
          };
          renderDiagnostics();
        }
        if (!alertActive && !hasNarrative) {
          if (msg.classifier_status === "PARTIAL_POSE") {
            narrativeTextEl.textContent =
              "PERSON DETECTED · FULL BODY NOT VISIBLE. MOVE THE CAMERA BACK TO INCLUDE HIPS, KNEES AND FEET.";
          } else if (msg.classifier_status === "NO_PERSON") {
            narrativeTextEl.textContent = "NO PERSON VISIBLE · WAITING FOR A CLEAR POSE.";
          } else if (msg.dominant_activity === "UNCLEAR / OTHER") {
            narrativeTextEl.textContent =
              "PERSON DETECTED · ACTIVITY UNCLEAR. KEEP THE FULL BODY INSIDE THE CAMERA FRAME.";
          } else {
            narrativeTextEl.textContent = `POSE HEURISTIC · ${msg.dominant_activity || "UNCLEAR / OTHER"}`;
          }
          narrativeTextEl.classList.remove("is-muted");
        }
      } else if (msg.type === "vlm_status") {
        if (msg.status) {
          serverDiagnostics = serverDiagnostics || {};
          serverDiagnostics.gemini = {
            ...(serverDiagnostics.gemini || {}),
            status: msg.status,
            model: msg.model,
            provider: msg.provider || null,
            available_providers: msg.available_providers || [],
            error: msg.error || null,
            last_success_at: msg.last_success_at || null,
            duration_ms: msg.duration_ms || null,
          };
          renderDiagnostics();
        }
        if (msg.in_flight && (!hasNarrative || alertActive)) {
          narrativeTextEl.textContent = "REVIEWING FOOTAGE...";
          narrativeTextEl.classList.add("is-muted");
        } else if (!msg.in_flight && msg.error) {
          narrativeTextEl.textContent = `AI PROVIDER ERROR: ${msg.error}`;
          narrativeTextEl.classList.remove("is-muted");
        } else if (!msg.in_flight && !hasNarrative && running) {
          narrativeTextEl.textContent = "ANALYSIS IDLE. WAITING FOR A VALID REVIEW.";
          narrativeTextEl.classList.remove("is-muted");
        }
      } else if (msg.type === "vlm_result") {
        hasNarrative = true;
        const isSimulation =
          msg.is_simulated === true ||
          msg.classification_source === "SIMULATED" ||
          String(msg.narrative || "").startsWith("SIMULATED FALL EVENT");
        if (isSimulation) {
          isSimulatedMode = true;
          modeStatusEl.textContent = "SIMULATION · NO EXTERNAL ALERTS";
        }
        narrativeTextEl.textContent = msg.narrative || "NO SUMMARY AVAILABLE.";
        narrativeTextEl.classList.remove("is-muted");
        metricCostEl.textContent = formatCost(msg.cost_usd, msg.cost_uncertain);
        if (msg.footer_text) {
          footerTextEl.textContent = msg.footer_text;
        }
        if (msg.scores && isSimulation) {
          renderBars(msg.scores, "simulation");
        } else if (msg.scores && !hasScoreResult) {
          renderBars(msg.scores, String(msg.provider || "AI").toLowerCase());
        }
      } else if (msg.type === "diagnostic_error") {
        narrativeTextEl.textContent = `${String(msg.area || "SYSTEM").toUpperCase()} ERROR: ${msg.error}`;
        narrativeTextEl.classList.remove("is-muted");
      } else if (msg.type === "escalation_update") {
        if (msg.simulated) {
          isSimulatedMode = true;
          modeStatusEl.textContent = "SIMULATION · NO EXTERNAL ALERTS";
        } else if (msg.dispatch_status) {
          modeStatusEl.textContent = `ALERT: ${String(msg.dispatch_status).replaceAll("_", " ")}`;
        }
        escalationState = msg.state || "MONITORING";
        alertActive = Boolean(msg.alert_active);
        voiceSessionActive =
          alertActive &&
          [ "VOICE_CHECK_1", "VOICE_ESCALATION" ].includes(escalationState);
        voiceResponseControlsEl.hidden = !voiceSessionActive;
        if (voiceSessionActive) {
          voiceResponseStatusEl.textContent = browserSpeechRecognitionUsable
            ? "LISTENING WILL START AFTER THE PROMPT. YOU CAN ALSO USE THESE RESPONSE BUTTONS."
            : "SPEECH RECOGNITION IS UNAVAILABLE. USE A RESPONSE BUTTON BELOW.";
        }
        renderBars();

        if (msg.speak_text) {
          speakAndMaybeListen(msg.speak_text, msg.listen_sec);
        } else if (escalationState === "MONITORING" && !alertActive) {
          stopAllVoice();
        }
      }
    };

    socket.onclose = () => {
      if (ws === socket) ws = null;
      setVoiceDiagnostics({ stt_status: running ? voiceDiagnostics.stt_status : "idle" });
      if (running && !reconnectTimerId) {
        reconnectTimerId = setTimeout(() => {
          reconnectTimerId = null;
          if (running) connectWebSocket();
        }, 1000);
      }
    };

    socket.onerror = () => {
      narrativeTextEl.textContent = "WEBSOCKET CONNECTION ERROR. CHECK SERVER STATUS.";
      narrativeTextEl.classList.remove("is-muted");
    };
  }

  function captureAndSendFrame() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) return;

    try {
      const frameInfo = drawContainedFrame(ctx, videoEl, canvasEl);
      const changed =
        cameraDiagnostics.camera_width !== frameInfo.source_width ||
        cameraDiagnostics.camera_height !== frameInfo.source_height ||
        cameraDiagnostics.content_width !== frameInfo.content_width ||
        cameraDiagnostics.content_height !== frameInfo.content_height;
      Object.assign(cameraDiagnostics, {
        camera_width: frameInfo.source_width,
        camera_height: frameInfo.source_height,
        outgoing_width: frameInfo.output_width,
        outgoing_height: frameInfo.output_height,
        content_width: frameInfo.content_width,
        content_height: frameInfo.content_height,
      });
      if (changed) publishClientDiagnostics();

      const dataUrl = canvasEl.toDataURL("image/jpeg", 0.75);
      const jpegB64 = dataUrl.split(",", 2)[1];
      ws.send(
        JSON.stringify({
          type: "frame",
          jpeg_b64: jpegB64,
          client_ts: Date.now() / 1000,
        })
      );
    } catch (err) {
      showCameraError(`Frame capture failed: ${String(err.message || err)}`);
    }
  }

  function showCameraError(message) {
    narrativeTextEl.textContent = message.toUpperCase();
    narrativeTextEl.classList.remove("is-muted");
    modeStatusEl.textContent = "CAMERA ERROR";
    cameraDiagnostics.selected_camera_label = message;
    publishClientDiagnostics();
  }

  function cameraConstraints(deviceId = activeCameraId) {
    const video = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30 },
    };
    if (deviceId) video.deviceId = { exact: deviceId };
    return { video, audio: false };
  }

  async function refreshCameraList(preferredId = activeCameraId) {
    if (!navigator.mediaDevices?.enumerateDevices) {
      cameraSelectEl.disabled = true;
      cameraDiagnostics.selected_camera_label = "camera selection unavailable";
      return;
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter((device) => device.kind === "videoinput");
      const currentTrack = mediaStream?.getVideoTracks?.()[0];
      const currentId = currentTrack?.getSettings?.().deviceId || "";
      const selectedId = preferredId || currentId;
      const options = [new Option("Default camera", "")];
      cameras.forEach((device, index) => {
        options.push(new Option(device.label || `Camera ${index + 1}`, device.deviceId));
      });
      cameraSelectEl.replaceChildren(...options);
      cameraSelectEl.disabled = cameras.length < 2;
      if (selectedId && cameras.some((device) => device.deviceId === selectedId)) {
        cameraSelectEl.value = selectedId;
        activeCameraId = selectedId;
      } else {
        cameraSelectEl.value = "";
        if (!preferredId) activeCameraId = "";
      }
      if (currentTrack) {
        cameraDiagnostics.selected_camera_label = currentTrack.label || cameraSelectEl.selectedOptions[0]?.textContent || "camera";
      } else {
        cameraDiagnostics.selected_camera_label = cameraSelectEl.selectedOptions[0]?.textContent || "default camera";
      }
      renderDiagnostics();
    } catch (error) {
      cameraSelectEl.disabled = true;
      cameraDiagnostics.selected_camera_label = "camera list unavailable";
      renderDiagnostics();
    }
  }

  function syncCameraOptions() {
    const showFullFrame = fullFrameToggleEl.checked;
    const preview = cameraPreviewState(
      showFullFrame,
      mirrorPreviewToggleEl.checked
    );
    cameraPaneEl.classList.toggle(
      "is-full-frame",
      preview.framingClass === "is-full-frame"
    );
    cameraPaneEl.classList.toggle(
      "is-cropped",
      preview.framingClass === "is-cropped"
    );
    cameraPaneEl.classList.toggle(
      "is-mirrored",
      preview.mirrorClass === "is-mirrored"
    );
    cameraPaneEl.classList.toggle(
      "is-unmirrored",
      preview.mirrorClass === "is-unmirrored"
    );
    cameraDiagnostics.preview_framing = showFullFrame
      ? "full frame"
      : "fill preview (edges may be cropped)";
    cameraDiagnostics.preview_mirrored = mirrorPreviewToggleEl.checked;
    publishClientDiagnostics();
  }

  async function startMonitoring() {
    if (running) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      showCameraError("Camera access is unavailable in this browser or page context. Open WatchLine through localhost in a supported browser.");
      return;
    }

    let newStream = null;
    try {
      newStream = await navigator.mediaDevices.getUserMedia(cameraConstraints());
      const track = newStream.getVideoTracks()[0];
      if (!track) throw new Error("The selected device did not provide a video track.");
      videoEl.srcObject = newStream;
      await videoEl.play();
      mediaStream = newStream;
      track.addEventListener("ended", () => {
        if (mediaStream === newStream && running) {
          showCameraError("Camera disconnected. Reconnect it, select an available camera, and press START.");
          stopMonitoring();
          modeStatusEl.textContent = "CAMERA DISCONNECTED";
        }
      });
    } catch (error) {
      if (newStream) newStream.getTracks().forEach((track) => track.stop());
      videoEl.srcObject = null;
      mediaStream = null;
      showCameraError(cameraErrorMessage(error));
      voiceDiagnostics.microphone_permission = "not requested; browser manages speech permission";
      publishClientDiagnostics();
      return;
    }

    running = true;
    btnStartStop.textContent = "STOP";
    btnStartStop.setAttribute("aria-pressed", "true");
    btnStartStop.classList.add("is-active");
    narrativeTextEl.textContent = "LOCAL CAMERA MONITORING ACTIVE. KEEP YOUR FULL BODY IN FRAME.";
    narrativeTextEl.classList.remove("is-muted");
    modeStatusEl.textContent = "LIVE CAMERA · LOCAL VISION";
    voiceDiagnostics.microphone_permission = "browser-managed; requested when voice recognition starts";
    syncCameraOptions();
    await refreshCameraList(mediaStream.getVideoTracks()[0].getSettings().deviceId || activeCameraId);
    const trackSettings = mediaStream.getVideoTracks()[0].getSettings();
    cameraDiagnostics.camera_width = videoEl.videoWidth || trackSettings.width || 0;
    cameraDiagnostics.camera_height = videoEl.videoHeight || trackSettings.height || 0;
    cameraDiagnostics.outgoing_width = canvasEl.width;
    cameraDiagnostics.outgoing_height = canvasEl.height;
    publishClientDiagnostics();

    if (!SpeechRecognitionCtor) {
      showCaption(`SPEECH RECOGNITION IS NOT USED IN ${browserName.toUpperCase()}. WHISPER FALLBACK WILL BE ATTEMPTED.`);
    }

    connectWebSocket();
    if (sampleTimer) clearInterval(sampleTimer);
    sampleTimer = setInterval(captureAndSendFrame, FRAME_INTERVAL_MS);
  }

  async function switchCamera(deviceId) {
    activeCameraId = deviceId || "";
    if (!running) {
      cameraDiagnostics.selected_camera_label = cameraSelectEl.selectedOptions[0]?.textContent || "default camera";
      renderDiagnostics();
      return;
    }

    let replacementStream = null;
    const previousStream = mediaStream;
    try {
      replacementStream = await navigator.mediaDevices.getUserMedia(cameraConstraints(activeCameraId));
      const replacementTrack = replacementStream.getVideoTracks()[0];
      if (!replacementTrack) throw new Error("The selected device did not provide a video track.");
      videoEl.srcObject = replacementStream;
      await videoEl.play();
      mediaStream = replacementStream;
      previousStream?.getTracks().forEach((track) => track.stop());
      replacementTrack.addEventListener("ended", () => {
        if (mediaStream === replacementStream && running) {
          showCameraError("Camera disconnected. Reconnect it, choose another camera, and press START.");
          stopMonitoring();
        }
      });
      await refreshCameraList(replacementTrack.getSettings().deviceId || activeCameraId);
      const settings = replacementTrack.getSettings();
      cameraDiagnostics.camera_width = videoEl.videoWidth || settings.width || 0;
      cameraDiagnostics.camera_height = videoEl.videoHeight || settings.height || 0;
      publishClientDiagnostics();
      narrativeTextEl.textContent = "CAMERA CHANGED. FULL-FRAME CAPTURE CONTINUES.";
      narrativeTextEl.classList.remove("is-muted");
    } catch (error) {
      replacementStream?.getTracks().forEach((track) => track.stop());
      videoEl.srcObject = previousStream;
      mediaStream = previousStream;
      const previousId = previousStream?.getVideoTracks?.()[0]?.getSettings?.().deviceId || "";
      activeCameraId = previousId;
      cameraSelectEl.value = previousId;
      showCameraError(cameraErrorMessage(error));
    }
  }

  function stopMonitoring() {
    running = false;
    btnStartStop.textContent = "START";
    btnStartStop.setAttribute("aria-pressed", "false");
    btnStartStop.classList.remove("is-active");

    if (sampleTimer) {
      clearInterval(sampleTimer);
      sampleTimer = null;
    }
    if (reconnectTimerId) {
      clearTimeout(reconnectTimerId);
      reconnectTimerId = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    videoEl.srcObject = null;
    stopAllVoice();
    const socket = ws;
    ws = null;
    if (socket && socket.readyState < WebSocket.CLOSING) socket.close();
    modeStatusEl.textContent = "LOCAL · IDLE";
    cameraDiagnostics.camera_width = 0;
    cameraDiagnostics.camera_height = 0;
    cameraDiagnostics.content_width = 0;
    cameraDiagnostics.content_height = 0;
    publishClientDiagnostics();
  }

  btnStartStop.addEventListener("click", () => {
    if (running) {
      stopMonitoring();
    } else {
      startMonitoring();
    }
  });

  cameraSelectEl.addEventListener("change", () => {
    switchCamera(cameraSelectEl.value);
  });
  fullFrameToggleEl.addEventListener("change", syncCameraOptions);
  mirrorPreviewToggleEl.addEventListener("change", syncCameraOptions);

  if (navigator.mediaDevices?.addEventListener) {
    navigator.mediaDevices.addEventListener("devicechange", () => {
      refreshCameraList(activeCameraId);
    });
  }

  btnVoiceOkay.addEventListener("click", () => submitVoiceIntent("I'm okay"));
  btnVoiceHelp.addEventListener("click", () => submitVoiceIntent("I'm not okay"));
  btnVoiceDispatch.addEventListener("click", () => submitVoiceIntent("Call emergency services"));

  btnSimFall.addEventListener("click", () => {
    isSimulatedMode = true;
    modeStatusEl.textContent = "SIMULATION REQUESTED…";
    voiceResponseStatusEl.textContent = "CONNECTING TO WATCHLINE SERVER…";
    sendServerCommand("simulate_fall");
  });

  btnReset.addEventListener("click", () => {
    stopAllVoice();
    hasNarrative = false;
    isSimulatedMode = false;
    voiceSessionActive = false;
    voiceResponseControlsEl.hidden = true;
    modeStatusEl.textContent = "RESET REQUESTED…";
    escalationState = "MONITORING";
    alertActive = false;
    narrativeTextEl.textContent = running ? "RESETTING MONITORING SESSION…" : "RESETTING SESSION…";
    narrativeTextEl.classList.add("is-muted");
    metricTimeEl.textContent = "000 S";
    metricFramesEl.textContent = "0000";
    metricCostEl.textContent = "$0.000000";
    footerTextEl.textContent = "RESET REQUESTED / WAITING FOR SERVER";

    currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));
    hasScoreResult = false;
    scoreSource = "unavailable";
    renderBars();
    sendServerCommand("reset");
  });

  initBarRows();
  syncCameraOptions();
  renderDiagnostics();
  refreshCameraList();
})();
