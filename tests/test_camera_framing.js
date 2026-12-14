"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { fitRect, drawContainedFrame, drawCoverFrame, cameraErrorMessage } = require("../static/camera-framing.js");

test("landscape 16:9 frame fills the 640x360 processing target", () => {
  assert.deepEqual(fitRect(1920, 1080, 640, 360), { x: 0, y: 0, width: 640, height: 360 });
});

test("portrait frame is letterboxed instead of cropped or stretched", () => {
  const rect = fitRect(1080, 1478, 640, 360);
  assert.equal(rect.height, 360);
  assert.equal(rect.x, Math.floor((640 - rect.width) / 2));
  assert.equal(rect.y, 0);
  assert.ok(Math.abs(rect.width / rect.height - 1080 / 1478) < 0.01);
});

test("4:3 frame is letterboxed horizontally without distortion", () => {
  assert.deepEqual(fitRect(640, 480, 640, 360), { x: 80, y: 0, width: 480, height: 360 });
});

test("drawContainedFrame clears the canvas and uses the contained source rectangle", () => {
  const calls = [];
  const context = {
    fillStyle: "",
    fillRect: (...args) => calls.push(["fill", ...args]),
    drawImage: (...args) => calls.push(["draw", ...args]),
  };
  const video = { videoWidth: 1080, videoHeight: 1478 };
  const canvas = { width: 640, height: 360 };
  const result = drawContainedFrame(context, video, canvas);
  assert.equal(calls[0][0], "fill");
  assert.deepEqual(calls[1].slice(-4), [188, 0, 263, 360]);
  assert.deepEqual(
    [result.sourceWidth, result.sourceHeight, result.outputWidth, result.outputHeight],
    [1080, 1478, 640, 360]
  );
});

test("cover mode crops the source symmetrically and fills the target", () => {
  const calls = [];
  const context = { drawImage: (...args) => calls.push(args) };
  const video = { videoWidth: 1080, videoHeight: 1478 };
  const canvas = { width: 640, height: 360 };
  const result = drawCoverFrame(context, video, canvas);
  assert.equal(result.cropRect.width, 1080);
  assert.equal(result.cropRect.height, 607.5);
  assert.equal(result.cropRect.x, 0);
  assert.equal(result.cropRect.y, (1478 - 607.5) / 2);
  assert.ok(Math.abs(result.cropRect.width / result.cropRect.height - 16 / 9) < 0.001);
  assert.deepEqual(calls[0].slice(-4), [0, 0, 640, 360]);
});

test("invalid dimensions are rejected", () => {
  assert.throws(() => fitRect(0, 720, 640, 360), /positive finite/);
});

test("camera permission, missing-device, and busy-device errors are actionable", () => {
  assert.match(cameraErrorMessage({ name: "NotAllowedError" }), /Allow camera access/);
  assert.match(cameraErrorMessage({ name: "NotFoundError" }), /No camera was found/);
  assert.match(cameraErrorMessage({ name: "NotReadableError" }), /busy or unavailable/);
});
