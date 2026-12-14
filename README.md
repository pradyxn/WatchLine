# WatchLine — Fall Detection & Activity Monitor

WatchLine is an **assistive prototype**, not a certified medical device or emergency-response service. It cannot guarantee that every fall will be detected. Do not use it instead of supervision, medical care, or a monitored alarm system.

## How it works

| Stage | Runs where | What happens |
| --- | --- | --- |
| Camera | Browser | `getUserMedia` shows the preview. Video stays in the browser. |
| Stage 1 — BlazePose | Browser (MediaPipe Tasks Vision, WebAssembly) | BlazePose extracts 33 pose landmarks at about 4 FPS. GPU is used when available, with CPU fallback. |
| Temporal activity classifier | Server (Python) | A 20-second rolling window of landmark samples produces eight heuristic confidence values, a posture, a dominant activity and a classifier status. |
| Stage 2 — cloud analysis (optional) | Server → free-tier provider | Only landmark telemetry and derived motion features are sent. No images are sent. Providers are tried in order: Groq → Cloudflare Workers AI → Gemini. |
| Stage 3 — escalation | Server + browser voice | Fall review, voice check, escalation countdown, optional alert delivery. |
| Transport | WebSocket | `pose_frame` goes up, `activity_result` and the other events come down. |

The backend never accepts raw camera frames. A `frame` message is rejected with a `privacy` diagnostic error.

The eight activity classes are SITTING, STANDING, WALKING, USING AN OBJECT, LYING / RESTING, POSSIBLE FALL · REVIEW, UNCLEAR / OTHER and NO PERSON VISIBLE. Their scores are **heuristic confidences from landmark geometry**, not calibrated probabilities. When no person is detected, NO PERSON VISIBLE is 100%. When a person is detected, it is 0%.

## Privacy modes

**LOCAL_ONLY (default).** BlazePose, motion analysis and activity classification stay on the machine. Nothing is sent to a cloud service. Gemini is not called even when a key is configured.

**CLOUD_ASSISTED.** The app sends the same structured landmark samples to the first available free-tier provider and uses its response as a second opinion. Video is still never sent. Switch modes with the buttons in the top bar; the choice is shown in the diagnostics panel. A provider flag such as `GROQ_FREE_TIER_ONLY` is an operator confirmation, not a guarantee that the vendor will not bill. Keep every provider account on its free plan.

Network traffic that always exists:

- The page loads fonts from Google Fonts. Without network access the browser falls back to local fonts.
- MediaPipe WebAssembly and the pose model are served by this app (`/static/vendor/`, `/models/`), not by a CDN.
- Browser speech recognition may send audio to the browser vendor's speech service. Speech is not processed locally by WatchLine. Chrome and Edge are the supported browsers; other browsers get a typed-answer fallback.
- In CLOUD_ASSISTED mode, landmark JSON goes to one free-tier provider (Groq, Cloudflare Workers AI, or Gemini).

## Windows setup (PowerShell)

Use Python 3.11 or 3.12.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` locally. Do not commit it and do not paste keys into logs, screenshots or chat.

Start the server:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://localhost:8000> in Chrome or Edge.

## Linux / macOS setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

On a **headless Linux host** the GUI OpenCV wheel that MediaPipe depends on fails with `libGL.so.1: cannot open shared object file`. Run:

```bash
bash scripts/install-headless-linux.sh
```

Then start the server:

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `PRIVACY_MODE` | `LOCAL_ONLY` | Starting privacy mode. |
| `AI_PROVIDER_ORDER` | `groq,cloudflare,gemini` | Free-tier provider order. |
| `GROQ_API_KEY` | empty | Optional Groq key. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model id. |
| `GROQ_FREE_TIER_ONLY` | `false` | Operator confirmation that the Groq account is on the free plan. |
| `CLOUDFLARE_ACCOUNT_ID` | empty | Optional Cloudflare account id. |
| `CLOUDFLARE_API_TOKEN` | empty | Optional Cloudflare API token. |
| `CLOUDFLARE_MODEL` | `@cf/google/gemma-4-26b-a4b-it` | Workers AI model id. |
| `CLOUDFLARE_FREE_TIER_ONLY` | `false` | Operator confirmation that Workers Free is active. |
| `GEMINI_ENABLED` | `false` | Allows cloud landmark analysis. |
| `GEMINI_FREE_TIER_ONLY` | `true` | Operator confirmation that the Gemini project is on the free tier. |
| `SESSION_SNAPSHOT_MAX_AGE_SEC` | `600` | Oldest browser-held snapshot accepted on reconnect. |
| `GEMINI_API_KEY` | empty | Required for cloud analysis. A blank or example value is treated as UNCONFIGURED. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model id. |
| `GEMINI_INPUT_COST_PER_1M` | `0.75` | Cost estimate input rate. Set both rates to 0 for a free-tier project. |
| `GEMINI_OUTPUT_COST_PER_1M` | `3.75` | Cost estimate output rate. |
| `GEMINI_TIMEOUT_SEC` | `30` | Per-request timeout. |
| `GEMINI_MAX_RETRIES` | `1` | Retries for transient errors only (rate limit, 503, timeout). |
| `ALERT_WEBHOOK_URL` | empty | Optional POST target for the escalation payload. |
| `TWILIO_*` | empty | Optional SMS delivery. All five values are needed. |

`gemini-3.8-flash` supports structured output and text input. Check the official Gemini API model list before changing the id. WatchLine never switches to another paid model on its own.

`/health` reports `model_ready`, `gemini_status`, `privacy_mode`, `alert_delivery_configured`, `vision_runtime: browser_blazepose` and `raw_frames_accepted: false`.

## Controls

- **Start monitoring** — asks for camera access, loads BlazePose, opens the WebSocket and starts sampling at about 4 FPS. It will not start twice.
- **Stop monitoring** — stops sampling, cancels speech, releases the camera and closes the session.
- **Simulate fall** — builds a synthetic standing → collapse → lying landmark sequence, runs the real classifier on it, and drives the real escalation state machine. The result is labelled `is_simulated` and external delivery is always suppressed until Reset.
- **Reset** — clears the landmark window, scores, timers, cost and escalation state.
- **Local only / Cloud assist** — switches privacy mode.
- **Full frame / Guide / Camera / Fullscreen** — display and device controls.
- **Typed answer** — appears during a voice check when speech recognition is unavailable or the microphone was denied.

### Escalation thresholds

MONITORING → FALL_REVIEW when the fall score is 45–74.9. → VOICE_CHECK_1 when it is 75 or higher, or when two consecutive readings are 45 or higher. FALL_REVIEW confirms once after one second. VOICE_CHECK_1 speaks "Are you okay?" and listens for eight seconds. No answer escalates when the fall score is 45 or higher or lying/resting is 50 or higher. VOICE_ESCALATION has a server-side 15-second countdown; a family request only targets the family contact, never emergency services. DISPATCHED sends through the configured webhook or Twilio. RECOVERED needs standing + walking + sitting at 65 or higher and a fall score below 20.

## WebSocket protocol

Client → server: `session_start`, `session_resume`, `session_stop`, `pose_frame`, `inference_error`, `voice_result`, `manual_response`, `voice_timeout`, `simulate_fall`, `reset`, `set_privacy_mode`, `client_diagnostics`.

Server → client: `session_status`, `session_resumed`, `session_expired`, `action_ack`, `telemetry_tick`, `activity_result`, `vlm_status`, `vlm_result`, `escalation_update`, `voice_prompt`, `diagnostic_error`.

Every server message carries a monotonic `seq`. The browser drops messages at or below the last sequence it saw. `simulate_fall`, `reset`, `session_stop` and `set_privacy_mode` accept an `action_id` and answer with `action_ack` (`SUCCESS` or `FAILED`). A repeated `action_id` is acknowledged again but not executed twice.

### Session resume

Vercel can end a WebSocket when the function reaches its 300-second limit. The browser keeps a stable session id and the last validated snapshot (escalation state, countdown remaining, scores, counters, privacy mode) in `sessionStorage`. On reconnect it sends `session_resume` with that snapshot. The server validates every field, restores the state, re-arms the remaining countdown, and continues the sequence above the last one the browser saw. A stale or malformed snapshot gets `session_expired` and a fresh session.

Limits: the server keeps no durable session store. A dispatch that was in flight is not repeated after a reconnect; it is reported as `INTERRUPTED_BY_RECONNECT`. Closing the browser or clearing site storage ends the session, and monitoring stops. This is not a substitute for a monitored alarm service.

## Tests

```powershell
python -m compileall -q backend tests
python -m unittest discover -s tests -v
node --check static/camera-framing.js
node --test tests/test_camera_framing.js
node --test tests/test_frontend_contract.js
```

The Node syntax check for the ES modules needs a `.mjs` copy:

```powershell
Copy-Item static/app.js app.mjs
node --check app.mjs
Remove-Item app.mjs
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Camera not started" and no prompt | Open the page from `http://localhost:8000` or HTTPS. Check the browser camera permission for the site. |
| BlazePose failed to load | Check `/health` for `model_ready`. Confirm `models/pose_landmarker_lite.task` exists. Check the browser console for WebAssembly errors. |
| Bars stay on "—" | No pose samples yet. Press Start monitoring and stand inside the frame. |
| "No person visible" while you are visible | The body must fill enough of the frame. Move back or widen the view, and use the Guide outline. |
| Voice check does not listen | Use Chrome or Edge and allow the microphone. Otherwise type the answer in the box that appears. |
| `libGL.so.1` on Linux | Run `bash scripts/install-headless-linux.sh`. |
| Gemini shows UNCONFIGURED | `GEMINI_ENABLED=true` and a real `GEMINI_API_KEY` are both required, and the mode must be Cloud assist. |

## Limitations

- Activity labels from landmarks alone are approximate. USING AN OBJECT is a weak signal and stays below 10% because pose has no object evidence.
- A fall is inferred from a rapid hip descent that ends horizontal. A slow, controlled lowering is not treated as a fall.
- Emergency delivery needs a configured provider and explicit authorization. Tests and simulations never send real alerts.
- Cloud provider model ids and free-tier limits can change. WatchLine reports a provider as configured, not verified, until a real request succeeds.
- Session resume depends on the browser-held snapshot. It cannot survive a cleared browser storage or a lost client.
