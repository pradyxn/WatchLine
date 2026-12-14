// On-device BlazePose inference. The MediaPipe runtime and model are served
// by the app itself, so no third-party CDN is contacted at runtime.

const VISION_MODULE_URL = "/static/vendor/vision_bundle.mjs";
const WASM_ROOT = "/static/vendor/wasm";
const MODEL_URL = "/models/pose_landmarker_lite.task";

function toPoint(point) {
  return {
    x: Number(point.x) || 0,
    y: Number(point.y) || 0,
    z: Number(point.z) || 0,
    visibility: Number(point.visibility) || 0,
    presence: Number(point.presence ?? point.visibility) || 0,
  };
}

export async function createPoseEngine() {
  const vision = await import(VISION_MODULE_URL);
  const fileset = await vision.FilesetResolver.forVisionTasks(WASM_ROOT);

  const buildOptions = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  let delegate = "GPU";
  let landmarker = null;
  try {
    landmarker = await vision.PoseLandmarker.createFromOptions(
      fileset,
      buildOptions("GPU")
    );
  } catch (gpuError) {
    delegate = "CPU";
    landmarker = await vision.PoseLandmarker.createFromOptions(
      fileset,
      buildOptions("CPU")
    );
  }

  let lastTimestamp = 0;
  let closed = false;

  return {
    delegate,
    get ready() {
      return landmarker !== null && !closed;
    },
    async detect(video, timestampMs) {
      if (!landmarker || closed) {
        throw new Error("BlazePose is not initialized");
      }
      // detectForVideo requires strictly increasing timestamps.
      const timestamp = Math.max(Math.floor(timestampMs), lastTimestamp + 1);
      lastTimestamp = timestamp;
      const started = performance.now();
      const result = landmarker.detectForVideo(video, timestamp);
      const inferenceMs = performance.now() - started;
      const landmarks = (result?.landmarks?.[0] || []).map(toPoint);
      return { landmarks, inferenceMs };
    },
    close() {
      closed = true;
      try {
        landmarker?.close();
      } catch (error) {
        // Closing an already released landmarker is harmless.
      }
      landmarker = null;
    },
  };
}
