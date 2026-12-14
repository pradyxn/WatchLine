(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.WatchLineCameraFraming = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  function fitRect(sourceWidth, sourceHeight, targetWidth, targetHeight) {
    const values = [sourceWidth, sourceHeight, targetWidth, targetHeight];
    if (!values.every((value) => Number.isFinite(value) && value > 0)) {
      throw new RangeError("Source and target dimensions must be positive finite numbers.");
    }
    const scale = Math.min(targetWidth / sourceWidth, targetHeight / sourceHeight);
    const width = Math.max(1, Math.min(targetWidth, Math.round(sourceWidth * scale)));
    const height = Math.max(1, Math.min(targetHeight, Math.round(sourceHeight * scale)));
    return {
      x: Math.floor((targetWidth - width) / 2),
      y: Math.floor((targetHeight - height) / 2),
      width,
      height,
    };
  }

  function drawContainedFrame(context, source, canvas) {
    if (!context || !source || !canvas) {
      throw new TypeError("A 2D context, source video, and destination canvas are required.");
    }
    const sourceWidth = Number(source.videoWidth || source.naturalWidth || source.width);
    const sourceHeight = Number(source.videoHeight || source.naturalHeight || source.height);
    const rect = fitRect(sourceWidth, sourceHeight, canvas.width, canvas.height);
    context.fillStyle = "#000000";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(
      source,
      0,
      0,
      sourceWidth,
      sourceHeight,
      rect.x,
      rect.y,
      rect.width,
      rect.height
    );
    return {
      sourceWidth,
      sourceHeight,
      outputWidth: canvas.width,
      outputHeight: canvas.height,
      contentRect: rect,
    };
  }

  function drawCoverFrame(context, source, canvas) {
    if (!context || !source || !canvas) {
      throw new TypeError("A 2D context, source video, and destination canvas are required.");
    }
    const sourceWidth = Number(source.videoWidth || source.naturalWidth || source.width);
    const sourceHeight = Number(source.videoHeight || source.naturalHeight || source.height);
    if (![sourceWidth, sourceHeight, canvas.width, canvas.height].every(
      (value) => Number.isFinite(value) && value > 0
    )) {
      throw new RangeError("Source and target dimensions must be positive finite numbers.");
    }
    const sourceRatio = sourceWidth / sourceHeight;
    const targetRatio = canvas.width / canvas.height;
    let sx = 0;
    let sy = 0;
    let sw = sourceWidth;
    let sh = sourceHeight;
    if (sourceRatio > targetRatio) {
      sw = sourceHeight * targetRatio;
      sx = (sourceWidth - sw) / 2;
    } else if (sourceRatio < targetRatio) {
      sh = sourceWidth / targetRatio;
      sy = (sourceHeight - sh) / 2;
    }
    context.drawImage(source, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
    return {
      sourceWidth,
      sourceHeight,
      outputWidth: canvas.width,
      outputHeight: canvas.height,
      cropRect: { x: sx, y: sy, width: sw, height: sh },
    };
  }

  function cameraErrorMessage(error) {
    const name = error && error.name ? String(error.name) : "";
    const messages = {
      NotAllowedError: "Camera permission was denied. Allow camera access for this site in your browser settings, then try again.",
      PermissionDeniedError: "Camera permission was denied. Allow camera access for this site in your browser settings, then try again.",
      NotFoundError: "No camera was found. Connect a camera or choose another available device.",
      DevicesNotFoundError: "No camera was found. Connect a camera or choose another available device.",
      NotReadableError: "The camera is busy or unavailable. Close other apps using it, then try again.",
      TrackStartError: "The camera could not start. Close other apps using it and retry.",
      OverconstrainedError: "The selected camera cannot satisfy the requested settings. Choose another camera.",
      ConstraintNotSatisfiedError: "The selected camera cannot satisfy the requested settings. Choose another camera.",
      SecurityError: "Camera access requires a secure page. Open WatchLine from http://localhost or HTTPS.",
      AbortError: "Camera startup was interrupted. Try starting the camera again.",
    };
    return messages[name] || "Camera startup failed. Check browser permissions, reconnect the camera, and try again.";
  }

  return { fitRect, drawContainedFrame, drawCoverFrame, cameraErrorMessage };
});
