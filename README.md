# WatchLine — Assistive Fall Detection & Activity Monitoring Prototype

WatchLine is a **local assistive prototype**, not a certified medical device or emergency-response system. It can miss falls and can produce false alerts. Do not rely on it as the sole way to request help.

The current application sends camera JPEG frames over its WebSocket to the FastAPI backend, where MediaPipe PoseLandmarker and a conservative pose/motion heuristic produce real-time activity scores. Optional cloud vision (Groq Qwen Vision → Cloudflare Workers AI → Gemini) can analyse sampled frames when configured. This is not yet browser-only on-device vision: the backend receives camera frames even when cloud vision is disabled. A strict no-frame-upload mode remains an outstanding privacy migration. Provider failover is sequential, rate-limited, and uses three temporally spaced frames for providers with a three-image limit. Paid OpenAI API inference is intentionally not configured. Alert snapshots are sent to external destinations only when those destinations are configured and a user or timeout escalation path reaches dispatch.

## Requirements

- Python 3.12
- On Linux, install dependencies using `uv pip install --system -r requirements.txt --override vercel-overrides.txt` so MediaPipe uses headless OpenCV (the Windows PowerShell commands below continue to use the standard desktop OpenCV wheel).
- Node.js 20+ (only needed for the standalone camera-framing tests)
- Chrome or Edge recommended for camera, Web Speech API, and MediaRecorder fallback support
- Camera permission; microphone permission is requested when voice interaction begins. Browser speech recognition is primary in Chrome and Edge. Opera's inconsistent Web Speech recognition is bypassed; WatchLine uses the short-recording Whisper fallback instead. Cloudflare Workers AI Whisper is tried first when `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `CLOUDFLARE_FREE_TIER_ONLY=true` are configured; Groq Whisper is an optional secondary provider when its own free-tier flag and key are configured.

## Setup on Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` only when you intentionally enable optional integrations. To use Groq as the primary vision provider, create a free Groq account and set `GROQ_API_KEY` plus `GROQ_FREE_TIER_ONLY=true`. To add Cloudflare as the second provider, use a Cloudflare Workers **Free** account, set `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `CLOUDFLARE_FREE_TIER_ONLY=true`. Keep `GEMINI_FREE_TIER_ONLY=true`; Gemini is the final fallback and requires `GEMINI_ENABLED=true` plus a real `GEMINI_API_KEY`. Set `AI_PROVIDER_ORDER=groq,cloudflare,gemini`. Do not upgrade Groq to Developer or Cloudflare Workers to Paid: those plans can bill usage. The boolean `*_FREE_TIER_ONLY` flags are explicit operator confirmations, not billing-enforcement APIs. Cloudflare Workers AI's Free plan includes 10,000 Neurons per day; the Whisper large-v3-turbo model uses 46.63 Neurons per audio minute. On the Workers Free plan, requests beyond the daily allocation fail; on Workers Paid, usage beyond the allocation is billable. Keep the account on Workers Free and do not add a paid plan if zero spend is required. The environment flag alone cannot prevent charges on a paid account. The dashboard therefore marks provider cost as uncertain (`+ ?`) rather than claiming a verified zero-cost request. OpenAI API inference is excluded to maintain the no-spend requirement. Webhook and Twilio destinations are optional and can incur charges if configured. Never commit `.env`.

The eight dashboard rows now update from a conservative pose/motion heuristic on each processed frame, even when no cloud vision provider is configured. These are heuristic confidence scores, not calibrated medical probabilities. A detected person with an incomplete upper-body crop is shown as `UNCLEAR / OTHER` rather than `NO PERSON VISIBLE`; object use is not inferred from pose alone. A rapid descent plus torso rotation is required for `POSSIBLE FALL · REVIEW`; a stable horizontal pose alone is treated as `LYING / RESTING`. Optional provider results enrich the narrative, while the deterministic pose heuristic drives the local fall state machine. Simulation scores remain explicitly labelled.

For Vercel, configure provider credentials as encrypted environment variables for the intended deployment targets, then redeploy. Set the `*_FREE_TIER_ONLY` confirmation flags only after checking each provider account remains on its free plan. Do not put keys in Git, browser variables, screenshots, or chat. `/health` lists only providers whose keys and free-tier confirmation flags are present. A configured provider is not considered verified until a real request succeeds.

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
- Optional vision analysis sends sampled camera frames to the selected third-party provider (Groq, Cloudflare, or Google); enable only providers whose data-use terms you accept. Free-tier use does not mean the provider does not receive the images.
- Webhook/Twilio delivery is opt-in and can fail. The dashboard reports provider acceptance rather than claiming delivery to a recipient.
- Use simulation to test the interface. Simulation never calls external alert providers.
- The model outputs activity estimates, not calibrated medical probabilities. Validate on representative data before any real-world use.
