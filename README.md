# Real-Time Hybrid AI Fall Detection & Activity Monitoring System

Production-grade vertical split-screen telemetry dashboard combining a local **MediaPipe `PoseLandmarker`** Stage 1 motion/pose gate, a **Gemini 2.5 Flash** Stage 2 temporal VLM analyzer with Pydantic Structured Outputs, and a **half-duplex Web Speech API** Stage 3 escalation agent.

## Quick Setup & Run (3 Steps)

1. **Install dependencies (Python 3.11+):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY (plus optional ALERT_WEBHOOK_URL / Twilio credentials)
   ```

3. **Start the server and open the dashboard:**
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000` in Chrome or Edge (recommended for Web Speech API `SpeechRecognition` + `speechSynthesis`), click **START**, and allow camera/microphone access. Use **SIMULATE FALL** to test the Stage 3 voice escalation flow at any time.
