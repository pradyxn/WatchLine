import test from "node:test";
import assert from "node:assert/strict";
import { containedFrameRect, drawContainedFrame } from "../static/camera-framing.mjs";

test("16:9 source fills the 640x360 target without scaling distortion", () => {
  assert.deepEqual(containedFrameRect(1920, 1080), {
    x: 0, y: 0, width: 640, height: 360,
  });
});

test("4:3 source is letterboxed horizontally, not cropped or stretched", () => {
  assert.deepEqual(containedFrameRect(640, 480), {
    x: 80, y: 0, width: 480, height: 360,
  });
});

test("portrait source remains fully visible inside the processing canvas", () => {
  assert.deepEqual(containedFrameRect(480, 640), {
    x: 185, y: 0, width: 270, height: 360,
  });
});

test("invalid and missing dimensions are rejected", () => {
  assert.throws(() => containedFrameRect(0, 720), /positive numbers/);
  assert.throws(() => containedFrameRect(NaN, 720), /positive numbers/);
});

test("canvas fill and draw use the contained rectangle and report dimensions", () => {
  const calls = [];
  const context = {
    fillStyle: "",
    fillRect: (...args) => calls.push(["fillRect", ...args]),
    drawImage: (...args) => calls.push(["drawImage", ...args]),
  };
  const source = { videoWidth: 640, videoHeight: 480 };
  const canvas = { width: 640, height: 360 };

  const diagnostics = drawContainedFrame(context, source, canvas);

  assert.deepEqual(calls, [
    ["fillRect", 0, 0, 640, 360],
    ["drawImage", source, 80, 0, 480, 360],
  ]);
  assert.deepEqual(diagnostics, {
    source_width: 640,
    source_height: 480,
    output_width: 640,
    output_height: 360,
    content_x: 80,
    content_y: 0,
    content_width: 480,
    content_height: 360,
  });
});
