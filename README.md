# WatchLine — Local Fall Detection & Activity Monitoring Prototype

WatchLine is an **assistive prototype**, not a certified medical device or emergency-response service. It cannot guarantee that every fall will be detected. Do not use it as a substitute for supervision, medical care, or a dedicated monitored alarm system.

## What it does

- **Stage 1 — local pose gate:** MediaPipe Tasks PoseLandmarker processes incoming frames, tracks posture/movement signals, and keeps a rolling 60-frame in-memory buffer.
- **Stage 2 — optional temporal activity analysis:** When Gemini is enabled with a valid API key, WatchLine samples eight frames from the rolling window and requests structured activity scores for the eight dashboard categories.
- **Stage 3 — voice/escalation state machine:** Browser speech synthesis and recognition run half-duplex. A configured webhook and/or Twilio SMS destination can receive an alert after the escalation flow.
- **Live telemetry:** elapsed time, processed frame count, estimated Gemini cost, pose diagnostics, analysis status, and eight persistent, score-ranked activity rows.

When Gemini is disabled or not configured, WatchLine continues local pose detection and reports only **person visible / no person visible**. It does not pretend that MediaPipe pose landmarks alone can reliably identify object use or all activity categories.

## Camera framing

1. Open WatchLine in a recent Chrome or Edge browser on http://localhost:8000 or HTTPS.
2. Choose a camera from **CAMERA** after granting permission. Some browsers hide device names until permission is granted.
3. Leave **FULL FRAME** enabled to show the entire source image and prepare outgoing frames without cropping or stretching. Frames are contained in a 640×360 processing canvas with black letterboxing when needed.
4. The optional cropped mode uses a centered 16:9 crop for the outgoing processing frame and cover mode for the preview.
5. Turn **GUIDE** on to display the framing outline. Keep your head, hands, and feet in view. If your full body does not fit, move the camera farther away, raise/reposition it, or use a wider-angle camera. Software cannot change the camera's physical field of view.

The preview is mirrored for a natural selfie view; the outgoing frame is not mirrored. Mirroring is only a display transform.

Camera frames are sampled at 4 FPS and encoded to 640×360 JPEGs. They are processed in memory and are not written to a video archive. When Gemini is configured and enabled, the selected temporal image frames are sent to Google's Gemini API for analysis. If a webhook is configured, an alert payload can include the latest JPEG snapshot.

## Windows setup

Use Python 3.11, which is the version exercised by the repository CI workflow.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
~~~

Edit .env locally. Do not commit it or paste API keys into issues, logs, screenshots, or chat messages.

- Set GEMINI_ENABLED=true and replace the example GEMINI_API_KEY value with a valid key if you want cloud activity classification.
- A blank or example placeholder key is treated as **UNCONFIGURED** and is never used for a request.
- Set GEMINI_ENABLED=false for local-only pose monitoring.
- Webhook and Twilio values are optional. Without a configured provider, WatchLine reports NOT_CONFIGURED; it does not claim an alert was delivered.
- Cost telemetry uses the published Gemini 3.8 Flash paid Standard rates of USD 0.75 per 1M input tokens and USD 3.75 per 1M output tokens through December 31, 2026. Thinking tokens are included in output cost when the API supplies their usage count; otherwise the estimate is marked uncertain. Set both rates to 0 for a free-tier project. Google's published rate changes on January 1, 2027, so update the local values then.

Start the local server:

~~~powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
~~~

Open http://localhost:8000. Use **START** to begin camera monitoring, **SIMULATE FALL** to exercise the voice/escalation UI, and **RESET** to end the simulation and return to normal monitoring. A simulated event is explicitly labelled and external webhook/SMS delivery is always suppressed until reset.

## Deploy to Vercel

The repository includes a Vercel FastAPI entrypoint in `pyproject.toml` and a custom install script that replaces MediaPipe's GUI-enabled OpenCV dependency with the contrib/headless wheel. This is required because the Vercel Linux function runtime does not provide `libGL.so.1`.

The Vercel project must use Python 3.12 or later, Fluid Compute, and the install command in `vercel.json`. The app uses ASGI WebSockets; Vercel supports WebSocket connections on Fluid Compute, but each connection is bound to one function instance and is subject to the function's maximum duration. Clients reconnect automatically; session state is per connection.

**Activity percentages require a Gemini API key.** Add `GEMINI_API_KEY` as an encrypted Vercel environment variable for Production and Preview, and set `GEMINI_ENABLED=true`. Do this in Vercel Project Settings → Environment Variables; never place the key in Git, a browser variable, screenshots, or chat. Without that variable, local MediaPipe pose detection still runs, but the eight activity percentages correctly display as unavailable rather than invented values. A successful Gemini response is required before the dashboard displays model percentages.

After adding or changing the key, redeploy so the serverless function receives the new environment. Check `/health` for `gemini_status` and the dashboard diagnostics for the last successful analysis. `CONFIGURED_NOT_YET_VERIFIED` means the key is present but has not yet passed a live API request.

## Runtime status

- /health distinguishes MediaPipe model preflight, Gemini disabled/unconfigured/configured-but-not-yet-verified, and configured alert destinations.
- A valid-looking key is not proof of account access. Gemini is only marked SUCCESS after a successful API response.
- Webhook/Twilio submission status is reported separately as ACCEPTED_BY_PROVIDER, PARTIAL_ACCEPTANCE, FAILED, NOT_CONFIGURED, or SIMULATION_SUPPRESSED. Provider acceptance is not proof that a person received or read an SMS.
- The dashboard's eight rows are persistent DOM elements; they reorder by score when a new result arrives.

## Checks

~~~powershell
python -m compileall -q backend tests
python -m unittest discover -s tests -v
node --check static/camera-framing.js
node --check static/app.js
node --test tests/test_camera_framing.js
~~~

The GitHub Actions workflow runs these checks, including FastAPI HTTP/WebSocket integration tests and MediaPipe model initialization. Browser camera/microphone permissions and external provider access remain device/account-specific and must be checked on the machine where WatchLine runs.
