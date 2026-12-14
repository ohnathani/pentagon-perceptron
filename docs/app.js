/* Page wiring: canvas drawing, preprocessing, forward pass and the read-out. */
(function () {
  "use strict";

  const SIZE = 28;
  const PAD = 280;
  const BRUSH_DEFAULT = 18;

  const pad = document.getElementById("pad");
  const padCtx = pad.getContext("2d", { willReadFrequently: true });
  const brushInput = document.getElementById("brush");
  const clearButton = document.getElementById("clear");
  const samplesWrap = document.getElementById("samples-wrap");
  const samplesBox = document.getElementById("samples");
  const banner = document.getElementById("banner");
  const digitOut = document.getElementById("digit");
  const confidenceOut = document.getElementById("confidence");
  const statusOut = document.getElementById("status");
  const sampleNote = document.getElementById("sample-note");
  const barsList = document.getElementById("bars");
  const previewCanvas = document.getElementById("preview");
  const layerA1 = document.getElementById("layer-a1");
  const layerA2 = document.getElementById("layer-a2");
  const logitsBox = document.getElementById("logits");
  const modelInfo = document.getElementById("model-info");
  const liveOut = document.getElementById("live");
  const internalsCard = document.querySelector(".internals-card");
  const readout = document.querySelector(".readout");

  const numberOfClasses = 10;
  const barRows = [];
  const logitCells = [];
  let model = null;
  let samples = [];
  let reference = null; // the sample currently shown, if any
  let drawing = false;
  let pendingFrame = 0;
  let pixelRatio = 1;

  /* ---------------------------------------------------------------- setup */

  /* The canvas is drawn at the device pixel ratio so strokes stay crisp on
     retina screens; all drawing stays in the 280-unit coordinate system. */
  function configureCanvas() {
    const ratio = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
    if (ratio === pixelRatio) return false;
    pixelRatio = ratio;
    pad.width = Math.round(PAD * ratio);
    pad.height = Math.round(PAD * ratio);
    padCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return true;
  }

  function clearPad() {
    // the paper and its dot grid come from CSS; the canvas only holds ink
    padCtx.clearRect(0, 0, PAD, PAD);
    padCtx.lineCap = "round";
    padCtx.lineJoin = "round";
    padCtx.strokeStyle = "#111318";
    padCtx.lineWidth = Number(brushInput.value) || BRUSH_DEFAULT;
  }

  function buildBars() {
    for (let digit = 0; digit < numberOfClasses; digit += 1) {
      const row = document.createElement("li");
      row.className = "bar-row";
      row.innerHTML =
        '<span class="bar-digit" aria-hidden="true">' +
        digit +
        '</span><span class="bar-track" aria-hidden="true"><span class="bar-fill"></span></span>' +
        '<span class="bar-value" aria-hidden="true">0.0%</span>';
      barsList.appendChild(row);
      barRows.push({
        row: row,
        fill: row.querySelector(".bar-fill"),
        value: row.querySelector(".bar-value"),
      });
    }
  }

  function buildLogits() {
    for (let digit = 0; digit < numberOfClasses; digit += 1) {
      const cell = document.createElement("div");
      cell.className = "logit";
      cell.innerHTML =
        '<span class="logit-digit">' + digit + "</span><span>0.00</span>";
      logitsBox.appendChild(cell);
      logitCells.push({ cell: cell, value: cell.lastChild });
    }
  }

  function buildSampleButtons() {
    if (!samples.length) return;
    samples.forEach(function (sample) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample";
      button.textContent = String(sample.digit);
      button.setAttribute("aria-pressed", "false");
      button.setAttribute(
        "aria-label",
        "Load the MNIST test image of a " + sample.digit,
      );
      button.addEventListener("click", function () {
        showSample(sample);
      });
      samplesBox.appendChild(button);
      sample.button = button;
    });
    samplesWrap.hidden = false;
  }

  function markActiveSample(sample) {
    samples.forEach(function (candidate) {
      candidate.button.setAttribute(
        "aria-pressed",
        candidate === sample ? "true" : "false",
      );
    });
  }

  /* --------------------------------------------------------------- drawing */

  function pointerPosition(event) {
    const rect = pad.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * PAD,
      y: ((event.clientY - rect.top) / rect.height) * PAD,
    };
  }

  function hasInk(image) {
    const data = image.data;
    for (let i = 0; i < data.length; i += 4) {
      const alpha = data[i + 3] / 255;
      if (alpha === 0) continue;
      const luminance =
        (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) / 255;
      if (alpha * (1 - luminance) > 0.06) return true;
    }
    return false;
  }

  function schedulePrediction() {
    if (pendingFrame) return;
    pendingFrame = window.requestAnimationFrame(function () {
      pendingFrame = 0;
      predictFromPad();
    });
  }

  function startStroke(event) {
    if (!model) return;
    drawing = true;
    pad.setPointerCapture(event.pointerId);
    const point = pointerPosition(event);
    padCtx.lineWidth = Number(brushInput.value) || BRUSH_DEFAULT;
    padCtx.beginPath();
    padCtx.moveTo(point.x, point.y);
    padCtx.lineTo(point.x + 0.01, point.y);
    padCtx.stroke();
    dropReference();
    schedulePrediction();
  }

  function continueStroke(event) {
    if (!drawing) return;
    const point = pointerPosition(event);
    padCtx.lineTo(point.x, point.y);
    padCtx.stroke();
    schedulePrediction();
  }

  function endStroke(event) {
    if (!drawing) return;
    drawing = false;
    if (pad.hasPointerCapture(event.pointerId)) {
      pad.releasePointerCapture(event.pointerId);
    }
    predictFromPad();
  }

  function dropReference() {
    if (!reference) return;
    reference = null;
    markActiveSample(null);
    sampleNote.textContent = "";
    sampleNote.classList.remove("is-match");
  }

  /* ------------------------------------------------------------ prediction */

  function predictFromPad() {
    if (!model) return;
    const image = padCtx.getImageData(0, 0, pad.width, pad.height);
    const tensor = globalThis.MLPWeb.preprocess(image);
    if (!tensor) {
      reset(
        hasInk(image)
          ? "Not enough ink — draw a larger digit"
          : "Draw something to classify",
      );
      return;
    }
    render(globalThis.MLPWeb.forward(model, tensor), tensor, null);
  }

  function showSample(sample) {
    if (!model) return;
    reference = sample;
    drawing = false;
    markActiveSample(sample);

    // samples.json keeps the raw 0-255 pixels; the network expects 0-1.
    const ink = Float32Array.from(sample.image, function (value) {
      return value / 255;
    });
    drawTensorToPad(ink);
    render(globalThis.MLPWeb.forward(model, ink), ink, sample);
  }

  function reset(message) {
    dropReference();
    internalsCard.dataset.state = "empty";
    readout.dataset.state = "empty";
    digitOut.classList.add("is-empty");
    digitOut.textContent = "–";
    confidenceOut.textContent = message || "Draw something to classify";
    statusOut.textContent = "waiting for a digit";
    liveOut.textContent = message || "Waiting for a digit";
    barRows.forEach(function (bar, digit) {
      bar.fill.style.width = "0%";
      bar.value.textContent = "0.0%";
      bar.row.classList.remove("is-top");
      bar.row.setAttribute("aria-label", "digit " + digit + ": no data yet");
    });
    logitCells.forEach(function (logit) {
      logit.value.textContent = "0.0";
      logit.cell.classList.remove("is-top");
      logit.cell.removeAttribute("title");
    });
    clearCanvas(previewCanvas);
    clearCanvas(layerA1);
    clearCanvas(layerA2);
  }

  /* Logits span thousands on clean MNIST digits, so short forms keep the grid
     readable; the exact value stays in the tooltip. */
  function formatLogit(value) {
    let text;
    if (Math.abs(value) >= 1000) text = (value / 1000).toFixed(1) + "k";
    else if (Math.abs(value) >= 100) text = value.toFixed(0);
    else text = value.toFixed(1);
    return text === "-0.0" ? "0.0" : text;
  }

  function render(result, tensor, sample) {
    const predicted = result.prediction;
    const confidence = result.probabilities[predicted];
    internalsCard.dataset.state = "filled";
    readout.dataset.state = "filled";
    digitOut.classList.remove("is-empty");
    digitOut.textContent = String(predicted);
    confidenceOut.textContent =
      (confidence * 100).toFixed(1) + "% confident";
    statusOut.textContent =
      (sample ? "reference image" : "live") + " · " + predicted;
    liveOut.textContent =
      "Predicted " +
      predicted +
      ", " +
      (confidence * 100).toFixed(1) +
      " percent confident" +
      (sample ? " (MNIST test image " + sample.test_index + ")" : "");

    barRows.forEach(function (bar, digit) {
      const probability = result.probabilities[digit];
      bar.fill.style.width = (probability * 100).toFixed(2) + "%";
      bar.value.textContent = (probability * 100).toFixed(1) + "%";
      bar.row.classList.toggle("is-top", digit === predicted);
      bar.row.setAttribute(
        "aria-label",
        "digit " + digit + ": " + (probability * 100).toFixed(1) + "%",
      );
    });

    result.logits.forEach(function (logit, digit) {
      logitCells[digit].value.textContent = formatLogit(logit);
      logitCells[digit].cell.title = digit + ": " + logit.toFixed(2);
      logitCells[digit].cell.classList.toggle("is-top", digit === predicted);
    });

    drawPreview(tensor);
    drawActivations(layerA1, result.activations[0], 16, 8);
    drawActivations(layerA2, result.activations[1], 8, 8);

    if (sample) {
      const difference = Math.max.apply(
        null,
        Array.from(result.logits, function (value, digit) {
          return Math.abs(value - sample.logits[digit]);
        }),
      );
      const matches = difference < 1e-3;
      sampleNote.textContent =
        "MNIST test image #" +
        sample.test_index +
        (matches
          ? " · matches the NumPy reference (max |Δlogit| " + difference.toExponential(1) + ")"
          : " · disagrees with the NumPy reference by " + difference.toExponential(2));
      sampleNote.classList.toggle("is-match", matches);
    }
  }

  /* ------------------------------------------------------------- rendering */

  function drawTensorToPad(ink) {
    const source = document.createElement("canvas");
    source.width = SIZE;
    source.height = SIZE;
    const sourceCtx = source.getContext("2d");
    const image = sourceCtx.createImageData(SIZE, SIZE);
    for (let i = 0; i < ink.length; i += 1) {
      // Transparent ink only, so the dotted paper behind the canvas stays
      // visible: a sample looks drawn on the same sheet as your own stroke.
      image.data[i * 4] = 17;
      image.data[i * 4 + 1] = 19;
      image.data[i * 4 + 2] = 24;
      image.data[i * 4 + 3] = Math.round(255 * Math.min(1, Math.max(0, ink[i])));
    }
    sourceCtx.putImageData(image, 0, 0);
    padCtx.save();
    // 28x28 is the real resolution; smoothing it over 20x looks out of focus,
    // so show the pixels it actually has, like the preview below.
    padCtx.imageSmoothingEnabled = false;
    padCtx.drawImage(source, 0, 0, PAD, PAD);
    padCtx.restore();
  }

  function drawPreview(ink) {
    const source = document.createElement("canvas");
    source.width = SIZE;
    source.height = SIZE;
    const sourceCtx = source.getContext("2d");
    const image = sourceCtx.createImageData(SIZE, SIZE);
    for (let i = 0; i < ink.length; i += 1) {
      const shade = Math.round(255 * Math.min(1, Math.max(0, ink[i])));
      image.data[i * 4] = shade; // white ink on black, as MNIST stores it
      image.data[i * 4 + 1] = shade;
      image.data[i * 4 + 2] = shade;
      image.data[i * 4 + 3] = 255;
    }
    sourceCtx.putImageData(image, 0, 0);

    const target = previewCanvas.getContext("2d");
    target.imageSmoothingEnabled = false;
    target.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
    target.drawImage(source, 0, 0, previewCanvas.width, previewCanvas.height);
  }

  function clearCanvas(canvas) {
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
  }

  function primaryRgb() {
    const value = getComputedStyle(document.documentElement)
      .getPropertyValue("--primary")
      .trim();
    const match = /^#?([0-9a-f]{6})$/i.exec(value);
    if (!match) return { r: 36, g: 71, b: 216 };
    const number = parseInt(match[1], 16);
    return { r: (number >> 16) & 255, g: (number >> 8) & 255, b: number & 255 };
  }

  function drawActivations(canvas, values, columns, rows) {
    const context = canvas.getContext("2d");
    const cellWidth = canvas.width / columns;
    const cellHeight = canvas.height / rows;
    const colour = primaryRgb();
    let max = 0;
    for (let i = 0; i < values.length; i += 1) {
      if (values[i] > max) max = values[i];
    }
    context.clearRect(0, 0, canvas.width, canvas.height);
    for (let index = 0; index < values.length; index += 1) {
      const strength = max > 0 ? values[index] / max : 0;
      const column = index % columns;
      const row = Math.floor(index / columns);
      context.fillStyle =
        "rgba(" + colour.r + "," + colour.g + "," + colour.b + "," + strength.toFixed(3) + ")";
      context.fillRect(
        column * cellWidth + 0.5,
        row * cellHeight + 0.5,
        cellWidth - 1,
        cellHeight - 1,
      );
    }
  }

  /* ---------------------------------------------------------------- theme */

  const THEME_KEY = "mlp-theme";

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const button = document.getElementById("theme");
    const dark = theme === "dark";
    button.setAttribute("aria-pressed", String(dark));
    button.setAttribute(
      "aria-label",
      dark ? "Switch to light theme" : "Switch to dark theme",
    );
    const themeColor = document.getElementById("theme-color");
    if (themeColor) themeColor.content = dark ? "#0e1014" : "#f5f5f1";
  }

  function setupTheme() {
    // Light is the default; a stored choice wins on later visits.
    applyTheme(window.localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light");

    document.getElementById("theme").addEventListener("click", function () {
      const next =
        document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      window.localStorage.setItem(THEME_KEY, next);
      applyTheme(next);
    });
  }

  /* ------------------------------------------------------------------ boot */

  function showBanner(message) {
    banner.textContent = message;
    banner.hidden = false;
  }

  /* A refresh while the 1 MB model is downloading can leave a truncated entry
     in the HTTP cache, and a CDN can hand back an empty body. One retry that
     bypasses the cache tells either of those apart from a missing file. */
  async function fetchJson(url) {
    async function read(options) {
      const response = await fetch(url, options);
      if (!response.ok) throw new Error("HTTP " + response.status);
      const text = await response.text();
      if (text === "") throw new Error("empty response");
      return JSON.parse(text);
    }
    try {
      return await read();
    } catch (error) {
      return read({ cache: "no-store" });
    }
  }

  async function loadModel() {
    model = globalThis.MLPWeb.createModel(await fetchJson("./model.json"));
    const accuracy =
      model.testAccuracy === null || model.testAccuracy === undefined
        ? "accuracy unavailable"
        : (model.testAccuracy * 100).toFixed(2) + " % test accuracy";
    modelInfo.textContent =
      model.layerSizes.join(" → ") +
      " · " +
      model.parameterCount.toLocaleString("en-US") +
      " parameters · " +
      accuracy +
      " · exported from " +
      model.source;
  }

  async function loadSamples() {
    try {
      const payload = await fetchJson("./samples.json");
      samples = payload.samples || [];
      buildSampleButtons();
    } catch (error) {
      /* samples are a convenience; the page works without them */
    }
  }

  async function boot() {
    setupTheme();
    configureCanvas();
    clearPad();
    buildBars();
    buildLogits();
    reset();

    pad.addEventListener("pointerdown", startStroke);
    pad.addEventListener("pointermove", continueStroke);
    pad.addEventListener("pointerup", endStroke);
    pad.addEventListener("pointercancel", endStroke);

    brushInput.addEventListener("input", function () {
      padCtx.lineWidth = Number(brushInput.value) || BRUSH_DEFAULT;
    });

    clearButton.addEventListener("click", function () {
      clearPad();
      reset();
    });

    window.addEventListener("resize", function () {
      if (configureCanvas()) {
        clearPad();
        reset();
      }
    });

    try {
      await loadModel();
    } catch (error) {
      modelInfo.textContent = "model.json unavailable — no prediction possible";
      pad.style.cursor = "not-allowed";
      pad.setAttribute("aria-disabled", "true");
      showBanner(
        /HTTP 404/.test(error.message)
          ? "model.json is missing from this folder. Generate it with " +
              "python3 scripts/export_web_model.py, then reload."
          : "model.json could not be loaded (" +
              error.message +
              "). Serve this folder over HTTP — for example " +
              "python3 -m http.server -d docs — instead of opening the file directly.",
      );
      return;
    }

    await loadSamples();

    const requested = new URLSearchParams(window.location.search).get("sample");
    if (requested !== null) {
      const match = samples.find(function (sample) {
        return String(sample.digit) === requested;
      });
      if (match) showSample(match);
    }
  }

  boot();
})();
