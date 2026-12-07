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

  let currentScores = Object.fromEntries(CLASS_LABELS.map((label) => [label, 0.0]));

  // Persistent DOM row map keyed by class_id
  const barRows = new Map();

  function initBarRows() {
    CLASS_LABELS.forEach((label, index) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.dataset.classId = label;
      row.style.transform = `translateY(${index * ROW_STRIDE_PX}px)`;

      const fill = document.createElement("div");
      fill.className = "bar-fill";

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

  function renderBars(scores) {
    currentScores = { ...currentScores, ...scores };
    const possibleFallScore = Number(currentScores["POSSIBLE FALL · REVIEW"] || 0);
    const fallAlertOverride = escalationState !== "MONITORING" || possibleFallScore >= 45.0;

    const ranked = [...CLASS_LABELS].sort(
      (a, b) => Number(currentScores[b] || 0) - Number(currentScores[a] || 0)
    );

    ranked.forEach((label, rankIndex) => {
      const val = Math.max(0, Math.min(100, Number(currentScores[label] || 0)));
      const entry = barRows.get(label);
      if (!entry) return;

      const { row, fill, text } = entry;
      const y = rankIndex * ROW_STRIDE_PX;
      row.style.transform = `translateY(${y}px)`;
      fill.style.width = `${val.toFixed(1)}%`;
      text.textContent = `${val.toFixed(1)}% ${label}`;

      row.classList.remove("is-alert", "is-top");
      if (label === "POSSIBLE FALL · REVIEW" && fallAlertOverride) {
        row.classList.add("is-alert");
      } else if (rankIndex === 0 && !fallAlertOverride) {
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
      onSpeechFinished();
    }
  }

  // WebSocket Connection
  function connectWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${window.location.host}/ws`);

    ws.onopen = () => {
      publishClientDiagnostics();
    };

    ws.onmessage = (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (err) {
        setVoiceDiagnostics({
          last_recognition_error: `Invalid server message: ${String(err.message || err)}`,
        });
        return;
      }

      if (msg.type === "telemetry_tick") {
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
            serverDiagnostics.gemini?.status === "DISABLED"
          ) {
            narrativeTextEl.textContent =
              "LOCAL VISION MONITORING ACTIVE. GEMINI ANALYSIS DISABLED.";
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
        if (msg.in_flight && (!hasNarrative || alertActive)) {
          narrativeTextEl.textContent = "REVIEWING FOOTAGE...";
          narrativeTextEl.classList.add("is-muted");
        } else if (!msg.in_flight && msg.error) {
          narrativeTextEl.textContent = `GEMINI ERROR: ${msg.error}`;
          narrativeTextEl.classList.remove("is-muted");
        } else if (!msg.in_flight && !hasNarrative && running) {
          narrativeTextEl.textContent = "ANALYSIS IDLE. WAITING FOR A VALID REVIEW.";
          narrativeTextEl.classList.remove("is-muted");
        }
      } else if (msg.type === "vlm_result") {
        hasNarrative = true;
        narrativeTextEl.textContent = msg.narrative || "NO SUMMARY AVAILABLE.";
        narrativeTextEl.classList.remove("is-muted");
        metricCostEl.textContent = formatCost(msg.cost_usd, msg.cost_uncertain);
        if (msg.footer_text) {
          footerTextEl.textContent = msg.footer_text;
        }
        if (msg.scores) {
          renderBars(msg.scores);
        }
      } else if (msg.type === "diagnostic_error") {
        narrativeTextEl.textContent = `${String(msg.area || "SYSTEM").toUpperCase()} ERROR: ${msg.error}`;
        narrativeTextEl.classList.remove("is-muted");
      } else if (msg.type === "escalation_update") {
        escalationState = msg.state || "MONITORING";
        alertActive = Boolean(msg.alert_active);
        renderBars(currentScores);

        if (msg.speak_text) {
          speakAndMaybeListen(msg.speak_text, msg.listen_sec);
        } else if (escalationState === "MONITORING" && !alertActive) {
          stopAllVoice();
        }
      }
    };

    ws.onclose = () => {
      setVoiceDiagnostics({ stt_status: running ? voiceDiagnostics.stt_status : "idle" });
      if (running) {
        setTimeout(connectWebSocket, 1000);
      }
    };

    ws.onerror = () => {
      narrativeTextEl.textContent = "WEBSOCKET CONNECTION ERROR. CHECK SERVER STATUS.";
      narrativeTextEl.classList.remove("is-muted");
    };
  }

  function captureAndSendFrame() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (videoEl.readyState < 2) return;

    ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
    const dataUrl = canvasEl.toDataURL("image/jpeg", 0.75);
    const jpegB64 = dataUrl.split(",", 2)[1];
    ws.send(
      JSON.stringify({
        type: "frame",
        jpeg_b64: jpegB64,
        client_ts: Date.now() / 1000,
      })
    );
  }

  async function startMonitoring() {
    if (running) return;
    try {
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720, frameRate: 30 },
          audio: true,
        });
        voiceDiagnostics.microphone_permission =
          mediaStream.getAudioTracks().length > 0 ? "granted" : "no audio track";
      } catch (audioErr) {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720, frameRate: 30 },
          audio: false,
        });
        voiceDiagnostics.microphone_permission = `denied: ${audioErr.name || "audio unavailable"}`;
      }
      videoEl.srcObject = mediaStream;
      await videoEl.play();
    } catch (err) {
      narrativeTextEl.textContent = `CAMERA ACCESS ERROR: ${String(err.message || err).toUpperCase()}`;
      narrativeTextEl.classList.remove("is-muted");
      voiceDiagnostics.microphone_permission =
        voiceDiagnostics.microphone_permission === "not requested"
          ? "camera access failed"
          : voiceDiagnostics.microphone_permission;
      publishClientDiagnostics();
      return;
    }

    running = true;
    btnStartStop.textContent = "STOP";
    btnStartStop.classList.add("is-active");
    narrativeTextEl.textContent = "REVIEWING FOOTAGE...";
    narrativeTextEl.classList.add("is-muted");

    publishClientDiagnostics();
    if (!SpeechRecognitionCtor) {
      showCaption(`SPEECH RECOGNITION IS UNAVAILABLE IN ${browserName.toUpperCase()}. USE CHROME OR EDGE.`);
    } else if (voiceDiagnostics.microphone_permission !== "granted") {
      showCaption("MICROPHONE ACCESS IS UNAVAILABLE. VOICE RESPONSES CANNOT BE RECOGNIZED.");
    }

    connectWebSocket();
    sampleTimer = setInterval(captureAndSendFrame, FRAME_INTERVAL_MS);
  }

  function stopMonitoring() {
    running = false;
    btnStartStop.textContent = "START";
    btnStartStop.classList.remove("is-active");

    if (sampleTimer) {
      clearInterval(sampleTimer);
      sampleTimer = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    videoEl.srcObject = null;
    stopAllVoice();
    if (ws) {
      ws.close();
      ws = null;
    }
  }

  btnStartStop.addEventListener("click", () => {
    if (running) {
      stopMonitoring();
    } else {
      startMonitoring();
    }
  });

  btnSimFall.addEventListener("click", () => {
    connectWebSocket();
    const sendSim = () => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "simulate_fall" }));
      }
    };
    if (ws && ws.readyState === WebSocket.OPEN) {
      sendSim();
    } else if (ws) {
      ws.addEventListener("open", sendSim, { once: true });
    }
  });

  btnReset.addEventListener("click", () => {
    stopAllVoice();
    hasNarrative = false;
    escalationState = "MONITORING";
    alertActive = false;
    narrativeTextEl.textContent = running ? "REVIEWING FOOTAGE..." : "AWAITING CAMERA STREAM...";
    narrativeTextEl.classList.add("is-muted");
    metricTimeEl.textContent = "000 S";
    metricFramesEl.textContent = "0000";
    metricCostEl.textContent = "$0.000000";
    footerTextEl.textContent = "SYSTEM RESET / 0 MS";

    const resetScores = Object.fromEntries(CLASS_LABELS.map((l) => [l, 0.0]));
    renderBars(resetScores);

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "reset" }));
    }
  });

  initBarRows();
  renderDiagnostics();
})();
