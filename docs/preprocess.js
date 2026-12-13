/* Turn a drawing into the 28×28 input the network expects.
 *
 * The pipeline mirrors what MNIST does to its own digits:
 *   1. ink = how dark each canvas pixel is (alpha-weighted);
 *   2. crop to the bounding box of the ink;
 *   3. scale that box, keeping the aspect ratio, so the longest side is 20 px;
 *   4. paste the result into a 28×28 frame and shift it so the ink's centre of
 *      mass sits at the middle, which is where MNIST digits sit.
 *
 * Without step 3 a thick, badly-centred drawing looks nothing like the
 * training data and the network answers nonsense. Everything is pure array
 * maths so the same code runs in the page and under node.
 */
(function (global) {
  "use strict";

  const SIZE = 28;
  const BOX = 20;
  const INK_THRESHOLD = 0.06; // ignore faint antialiasing when finding the bbox
  const MIN_SPAN = 0.2; // a digit has to span a fifth of the canvas
  const MIN_INK = 8; // summed ink (0..1 per pixel) below this is a scribble

  function inkFromPixels(pixels, width, height) {
    const ink = new Float32Array(width * height);
    for (let i = 0; i < ink.length; i += 1) {
      const offset = i * 4;
      const alpha = pixels[offset + 3] / 255;
      if (alpha === 0) continue;
      const luminance =
        (0.299 * pixels[offset] + 0.587 * pixels[offset + 1] + 0.114 * pixels[offset + 2]) / 255;
      ink[i] = alpha * (1 - luminance);
    }
    return ink;
  }

  function boundingBox(ink, width, height) {
    let minX = width;
    let minY = height;
    let maxX = -1;
    let maxY = -1;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        if (ink[y * width + x] < INK_THRESHOLD) continue;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    if (maxX < 0) return null;
    return { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 };
  }

  /* Area-average the source rectangle down to destWidth × destHeight. */
  function resample(ink, width, box, destWidth, destHeight) {
    const out = new Float32Array(destWidth * destHeight);
    const scaleX = box.width / destWidth;
    const scaleY = box.height / destHeight;
    for (let dy = 0; dy < destHeight; dy += 1) {
      const sy0 = box.y + dy * scaleY;
      const sy1 = sy0 + scaleY;
      for (let dx = 0; dx < destWidth; dx += 1) {
        const sx0 = box.x + dx * scaleX;
        const sx1 = sx0 + scaleX;
        let sum = 0;
        let weight = 0;
        for (let sy = Math.floor(sy0); sy < Math.ceil(sy1); sy += 1) {
          if (sy < 0 || sy >= box.y + box.height) continue;
          const overlapY = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
          if (overlapY <= 0) continue;
          for (let sx = Math.floor(sx0); sx < Math.ceil(sx1); sx += 1) {
            if (sx < 0 || sx >= box.x + box.width) continue;
            const overlapX = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
            if (overlapX <= 0) continue;
            const area = overlapX * overlapY;
            sum += area * ink[sy * width + sx];
            weight += area;
          }
        }
        out[dy * destWidth + dx] = weight > 0 ? sum / weight : 0;
      }
    }
    return out;
  }

  function centreOfMass(grid) {
    let total = 0;
    let sumX = 0;
    let sumY = 0;
    for (let y = 0; y < SIZE; y += 1) {
      for (let x = 0; x < SIZE; x += 1) {
        const value = grid[y * SIZE + x];
        if (value === 0) continue;
        total += value;
        sumX += value * x;
        sumY += value * y;
      }
    }
    if (total === 0) return null;
    return { x: sumX / total, y: sumY / total };
  }

  function inkMass(ink, width, box) {
    let total = 0;
    for (let y = box.y; y < box.y + box.height; y += 1) {
      for (let x = box.x; x < box.x + box.width; x += 1) {
        total += ink[y * width + x];
      }
    }
    return total;
  }

  function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
  }

  function preprocess(imageData) {
    const { width, height, data } = imageData;
    const ink = inkFromPixels(data, width, height);
    const box = boundingBox(ink, width, height);
    if (!box) return null;

    // Scaling makes any blob full-size, so a single dot or a short scribble is
    // answered with high confidence. Refuse input that cannot be a digit.
    // Thresholds are defined on a 280 px canvas; ink scales with the area.
    const area = (Math.min(width, height) / 280) ** 2;
    if (
      Math.max(box.width, box.height) < Math.min(width, height) * MIN_SPAN ||
      inkMass(ink, width, box) < MIN_INK * area
    ) {
      return null;
    }

    const scale = BOX / Math.max(box.width, box.height);
    const scaledWidth = clamp(Math.round(box.width * scale), 1, BOX);
    const scaledHeight = clamp(Math.round(box.height * scale), 1, BOX);
    const scaled = resample(ink, width, box, scaledWidth, scaledHeight);

    let offsetX = Math.floor((SIZE - scaledWidth) / 2);
    let offsetY = Math.floor((SIZE - scaledHeight) / 2);
    const frame = new Float32Array(SIZE * SIZE);

    function paste(x0, y0) {
      frame.fill(0);
      for (let y = 0; y < scaledHeight; y += 1) {
        for (let x = 0; x < scaledWidth; x += 1) {
          frame[(y0 + y) * SIZE + x0 + x] = scaled[y * scaledWidth + x];
        }
      }
    }

    paste(offsetX, offsetY);
    const centre = centreOfMass(frame);
    if (centre) {
      offsetX = clamp(offsetX + Math.round(SIZE / 2 - centre.x), 0, SIZE - scaledWidth);
      offsetY = clamp(offsetY + Math.round(SIZE / 2 - centre.y), 0, SIZE - scaledHeight);
      paste(offsetX, offsetY);
    }

    return frame;
  }

  global.MLPWeb = global.MLPWeb || {};
  global.MLPWeb.preprocess = preprocess;
  global.MLPWeb.SIZE = SIZE;
})(globalThis);
