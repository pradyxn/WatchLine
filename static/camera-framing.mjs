export function containedFrameRect(sourceWidth, sourceHeight, targetWidth = 640, targetHeight = 360) {
  const values = [sourceWidth, sourceHeight, targetWidth, targetHeight];
  if (values.some((value) => !Number.isFinite(value) || value <= 0)) {
    throw new RangeError("Frame dimensions must be finite positive numbers.");
  }

  const scale = Math.min(targetWidth / sourceWidth, targetHeight / sourceHeight);
  const width = Math.min(targetWidth, Math.max(1, Math.round(sourceWidth * scale)));
  const height = Math.min(targetHeight, Math.max(1, Math.round(sourceHeight * scale)));
  return {
    x: Math.floor((targetWidth - width) / 2),
    y: Math.floor((targetHeight - height) / 2),
    width,
    height,
  };
}

export function drawContainedFrame(context, source, targetCanvas) {
  const sourceWidth = source.videoWidth || source.naturalWidth || source.width;
  const sourceHeight = source.videoHeight || source.naturalHeight || source.height;
  const targetWidth = targetCanvas.width;
  const targetHeight = targetCanvas.height;
  const rect = containedFrameRect(sourceWidth, sourceHeight, targetWidth, targetHeight);

  context.fillStyle = "#000000";
  context.fillRect(0, 0, targetWidth, targetHeight);
  context.drawImage(source, rect.x, rect.y, rect.width, rect.height);

  return {
    source_width: sourceWidth,
    source_height: sourceHeight,
    output_width: targetWidth,
    output_height: targetHeight,
    content_x: rect.x,
    content_y: rect.y,
    content_width: rect.width,
    content_height: rect.height,
  };
}

export function cameraErrorMessage(error) {
  const name = error?.name || "UnknownError";
  const messages = {
    NotAllowedError: "Camera permission was denied. Allow camera access for this local site in your browser settings, then try START again.",
    NotFoundError: "No camera was found. Connect a camera and refresh the device list.",
    NotReadableError: "The camera is busy or unavailable. Close other apps using it, then try again.",
    OverconstrainedError: "The selected camera cannot provide the requested video mode. Choose another camera.",
    SecurityError: "Camera access is blocked. Open WatchLine from http://localhost or another secure context.",
    AbortError: "Camera startup was interrupted. Check the connection and try again.",
  };
  return messages[name] || `Camera startup failed (${name}). Check browser permissions and whether another app is using the camera.`;
}

export function cameraPreviewState(showFullFrame, mirrored) {
  return {
    framingClass: showFullFrame ? "is-full-frame" : "is-cropped",
    mirrorClass: mirrored ? "is-mirrored" : "is-unmirrored",
  };
}
