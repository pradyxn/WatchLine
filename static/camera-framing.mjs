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
