"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "..");
const html = fs.readFileSync(path.join(ROOT, "static", "index.html"), "utf8");
const app = fs.readFileSync(path.join(ROOT, "static", "app.js"), "utf8");
const engine = fs.readFileSync(path.join(ROOT, "static", "pose-engine.js"), "utf8");
const styles = fs.readFileSync(path.join(ROOT, "static", "styles.css"), "utf8");

const htmlIds = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]));

test("every element id that app.js queries exists in index.html", () => {
  const referenced = [...app.matchAll(/\$\("([^"]+)"\)/g)].map((match) => match[1]);
  const missing = [...new Set(referenced)].filter((id) => !htmlIds.has(id));
  assert.deepEqual(missing, []);
});

test("frontend never captures or uploads camera frames", () => {
  assert.equal(/toDataURL/.test(app), false, "app.js must not encode camera frames");
  assert.equal(/getImageData/.test(app), false, "app.js must not read pixels");
  assert.match(app, /type: "pose_frame"/);
});

test("pose engine uses the bundled MediaPipe runtime and model", () => {
  assert.match(engine, /\/static\/vendor\/vision_bundle\.mjs/);
  assert.match(engine, /\/static\/vendor\/wasm/);
  assert.match(engine, /\/models\/pose_landmarker_lite\.task/);
  assert.match(engine, /"GPU"/);
  assert.match(engine, /"CPU"/);
});

test("index.html loads the pose engine as a module and keeps camera-framing", () => {
  assert.match(html, /<script type="module" src="\/static\/app\.js"><\/script>/);
  assert.match(html, /<script src="\/static\/camera-framing\.js"><\/script>/);
  assert.match(html, /\/static\/styles\.css/);
});

test("all interactive controls from the brief are present", () => {
  for (const id of [
    "btnStartStop",
    "btnSimFall",
    "btnReset",
    "btnPrivacyLocal",
    "btnPrivacyCloud",
    "btnFullscreen",
    "btnManualSend",
    "fullFrameToggle",
    "framingGuideToggle",
    "cameraSelect",
    "manualInput",
    "diagnosticsPanel",
    "toastRegion",
  ]) {
    assert.ok(htmlIds.has(id), `missing control: ${id}`);
  }
});

test("app.js wires a listener for every required button", () => {
  for (const id of [
    "btnStartStop",
    "btnSimFall",
    "btnReset",
    "btnPrivacyLocal",
    "btnPrivacyCloud",
    "btnFullscreen",
    "btnManualSend",
  ]) {
    const pattern = new RegExp(`${id}\\.addEventListener\\("click"`);
    assert.match(app, pattern, `missing click handler for ${id}`);
  }
});

test("reconnect uses a stable session id, backoff, and a resume handshake", () => {
  assert.match(app, /SESSION_STORAGE_KEY/);
  assert.match(app, /type: "session_resume"/);
  assert.match(app, /type: "session_start", session_id: sessionId/);
  assert.match(app, /RECONNECT_BASE_MS \* 2 \*\* reconnectAttempts/);
  assert.match(app, /session_expired/);
});

test("actions wait for a server acknowledgement", () => {
  assert.match(app, /case "action_ack"/);
  assert.match(app, /sendAction\("simulate_fall"\)/);
  assert.match(app, /sendAction\("reset"\)/);
  assert.match(app, /sendAction\("set_privacy_mode"/);
  assert.match(app, /status !== "SUCCESS"/);
});

test("styles define the design tokens and respect reduced motion", () => {
  for (const token of ["--teal:", "--amber:", "--crimson:", "--bar-stride", "--mono:", "--sans:"]) {
    assert.ok(styles.includes(token), `missing token ${token}`);
  }
  assert.match(styles, /prefers-reduced-motion: reduce/);
  assert.match(styles, /focus-visible/);
});
