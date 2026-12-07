# WatchLine — Assistive Fall Detection & Activity Monitoring Prototype

WatchLine is a **local assistive prototype**, not a certified medical device or emergency-response system. It can miss falls and can produce false alerts. Do not rely on it as the sole way to request help.

The application combines a local MediaPipe Tasks PoseLandmarker motion gate, optional Gemini 3.8 Flash temporal image analysis with structured output, and a browser-based half-duplex voice/escalation flow. Camera frames are processed locally by default. Frames are only sent to Google when Gemini is deliberately enabled with a valid API key; alert snapshots are sent to external destinations only when those destinations are configured and a user or timeout escalation path reaches dispatch.

## Requirements

- Python 3.12
- On Linux, install dependencies using `uv pip install --system -r requirements.txt --override vercel-overrides.txt` so MediaPipe uses headless OpenCV (the Windows PowerShell commands below continue to use the standard desktop OpenCV wheel).
- Node.js 20+ (only needed for the standalone camera-framing tests)
- Chrome or Edge recommended for camera and Web Speech API support
- Camera permission; microphone permission is requested by browser speech recognition when voice interaction begins

## Setup on Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` only when you intentionally want to enable optional integrations. Gemini is disabled by default for local development. Set `GEMINI_ENABLED=true` and provide a real `GEMINI_API_KEY`; example/placeholder key values are rejected. Webhook and Twilio destinations are optional. Never commit `.env`.

The eight dashboard percentages are Gemini's eight-class model scores, not direct MediaPipe probabilities. Before the first valid Gemini result, the rows show `—%` (unavailable), not fake zero-confidence values. After a successful structured Gemini response, the eight scores are validated to sum to 100%, ranked, and displayed. Simulation scores are clearly labelled as simulated.

For the Vercel deployment, `GEMINI_ENABLED=true` is already set in Production and Preview. Add a valid `GEMINI_API_KEY` as an **encrypted** Vercel environment variable for both targets under Project Settings → Environment Variables, then redeploy. Do not put the key in Git, a browser variable, screenshots, or chat. Until the key exists, /health reports `UNCONFIGURED` and real activity percentages remain unavailable. A configured key is not considered verified until a real Gemini request succeeds.

## Run locally

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 6000000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The server binds to loopback by default and does not expose the dashboard to the LAN.

Click **START** and allow camera access. The default preview and outgoing frames show the full source image; aspect ratio is preserved and unused canvas space is letterboxed. Keep head and feet inside the framing guide, move the camera farther back, raise it to roughly waist/chest height, or use a wider-angle camera if needed. Software cannot change the lens field of view. Use the camera selector if multiple cameras are available.

The outgoing sampling rate remains 4 frames per second at 640×360. The 8 activity rows remain visible in the dashboard. **SIMULATE FALL** exercises the voice/escalation UI and is explicitly isolated from webhook/Twilio delivery.

## Verification

```powershell
python -m compileall -q backend tests
python -m unittest discover -s tests -v
node --check static/app.js
node --test tests/test_camera_framing.mjs
```

CI additionally validates HTTP routes, a WebSocket exchange/disconnect, and MediaPipe model initialization. No live Gemini request or external alert is part of automated verification.

## Deploy to Vercel

The repository root includes `app.py`, which exports the FastAPI ASGI application for Vercel, and `.python-version`, which pins Python 3.12. `vercel.json` sets the function maximum duration to 300 seconds. Enable Fluid Compute for the project because the monitoring endpoint uses a WebSocket. Vercel closes each WebSocket when its function reaches the maximum duration; the browser reconnects automatically, creating a fresh monitoring session, so in-memory session counters and timers restart after reconnection.

Configure optional integrations as Vercel environment variables rather than committing credentials. Gemini remains disabled unless `GEMINI_ENABLED=true` and a real `GEMINI_API_KEY` are deliberately configured. Webhook and Twilio settings are also optional.

## Privacy and safety

- Video is not persisted to disk and no analytics upload is configured.
- Optional Gemini analysis sends sampled frames to Google; keep it disabled unless this is understood and configured deliberately.
- Webhook/Twilio delivery is opt-in and can fail. The dashboard reports provider acceptance rather than claiming delivery to a recipient.
- Use simulation to test the interface. Simulation never calls external alert providers.
- The model outputs activity estimates, not calibrated medical probabilities. Validate on representative data before any real-world use.
