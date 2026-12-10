/* ==========================================================================
   Garbage Classifier - page logic (static build, TensorFlow.js)
   Upload (drag & drop / file picker / paste) or camera capture, then the
   image is resized to 96x96 and run through the model in the browser with
   TensorFlow.js. Nothing is uploaded anywhere.
   ========================================================================== */

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const dropzone = $("dropzone");
  const fileInput = $("fileInput");
  const uploadPreview = $("uploadPreview");
  const uploadImage = $("uploadImage");
  const clearUpload = $("clearUpload");

  const video = $("video");
  const canvas = $("canvas");
  const snapshot = $("snapshot");
  const camPlaceholder = $("camPlaceholder");
  const camHint = $("camHint");
  const startCam = $("startCam");
  const snapBtn = $("snapBtn");
  const retakeBtn = $("retakeBtn");
  const stopCam = $("stopCam");

  const emptyState = $("emptyState");
  const loadingState = $("loadingState");
  const errorState = $("errorState");
  const errorText = $("errorText");
  const resultCard = $("resultCard");
  const resultEmoji = $("resultEmoji");
  const resultEyebrow = $("resultEyebrow");
  const resultClass = $("resultClass");
  const resultConfidence = $("resultConfidence");
  const resultBars = $("resultBars");
  const resultClosest = $("resultClosest");
  const demoNote = $("demoNote");
  const fineprint = $("fineprint");
  const resultArea = $("resultArea");

  const demoToggle = null;  // the static build has no demo mode
  const maxMb = Number(document.body.dataset.maxMb || 16);

  const tabUpload = $("tabUpload");
  const tabCamera = $("tabCamera");
  const panelUpload = $("panelUpload");
  const panelCamera = $("panelCamera");

  const modelStatus = $("modelStatus");
  const modelStatusText = $("modelStatusText");
  const modelBanner = $("modelBanner");
  const modelBannerText = $("modelBannerText");
  const classPills = $("classPills");

  /* ----------------------------- the model ------------------------------ */

  // Same order as class_names.json: index 0 is "battery", ... 11 "white-glass".
  const CLASS_NAMES = [
    "battery", "biological", "brown-glass", "cardboard", "clothes",
    "green-glass", "metal", "paper", "plastic", "shoes", "trash", "white-glass",
  ];

  // A colour and an emoji per class, so the answer reads at a glance.
  const CLASS_STYLE = {
    "battery":     ["\u{1F50B}", "#f59e0b"],
    "biological":  ["\u{1F331}", "#22c55e"],
    "brown-glass": ["\u{1F7E4}", "#92400e"],
    "cardboard":   ["\u{1F4E6}", "#c2410c"],
    "clothes":     ["\u{1F455}", "#ec4899"],
    "green-glass": ["\u{1F7E2}", "#15803d"],
    "metal":       ["\u{1F96B}", "#64748b"],
    "paper":       ["\u{1F4C4}", "#0ea5e9"],
    "plastic":     ["\u{1F9F4}", "#0891b2"],
    "shoes":       ["\u{1F45F}", "#7c3aed"],
    "trash":       ["\u{1F5D1}\u{FE0F}", "#6b7280"],
    "white-glass": ["\u26AA", "#94a3b8"],
  };
  const FALLBACK_STYLE = ["\u{1F5D1}\u{FE0F}", "#6b7280"];

  // If the best class scores below this, the page says "Not sure" instead of
  // naming a class with confidence. 0.55 means 55 %.
  const CONFIDENCE_THRESHOLD = 0.55;

  // Must match IMG_SIZE in the notebook.
  const IMG_SIZE = 96;
  const MODEL_URL = "model/model.json";

  let model = null;
  let modelError = null;

  function showModelLoaded() {
    modelStatus.classList.remove("bad");
    modelStatus.classList.add("ok");
    modelStatusText.textContent = "Model loaded";
  }

  function showModelFailed(message) {
    modelError = message;
    modelStatus.classList.remove("ok");
    modelStatus.classList.add("bad");
    modelStatusText.textContent = "Model file could not be loaded";
    if (modelBannerText) modelBannerText.textContent = message;
    modelBanner.hidden = false;
  }

  async function loadModel() {
    try {
      model = await tf.loadGraphModel(MODEL_URL);
      showModelLoaded();
    } catch (error) {
      showModelFailed(error && error.message ? error.message : String(error));
    }
  }

  function renderClassPills() {
    if (!classPills) return;
    CLASS_NAMES.forEach((name) => {
      const pill = document.createElement("span");
      pill.className = "class-pill";
      const emoji = document.createElement("span");
      emoji.setAttribute("aria-hidden", "true");
      emoji.textContent = (CLASS_STYLE[name] || FALLBACK_STYLE)[0];
      pill.appendChild(emoji);
      pill.appendChild(document.createTextNode(name));
      classPills.appendChild(pill);
    });
  }

  /* --------------------------- the prediction --------------------------- */

  // The model starts with MobileNetV2's preprocess_input inside it, so it
  // wants RAW pixels from 0 to 255. Do not divide by 255 here.
  //
  // The Flask version resized the photo with PIL's LANCZOS filter. A browser's
  // own drawImage resampling is different enough to move the probabilities by
  // up to 20 points, so the same Lanczos-3 filter is done here by hand: shrink
  // the photo to 512 px on its long side first (cheap), then filter down to
  // 96x96. Against the Keras model on 7 photos this stays within 5 points and
  // the winning class never changed.
  const RESIZE_CAP = 512;

  function lanczos(x) {
    if (x === 0) return 1;
    if (x <= -3 || x >= 3) return 0;
    const px = Math.PI * x;
    return (3 * Math.sin(px) * Math.sin(px / 3)) / (px * px);
  }

  // For every output pixel: which source pixels it reads, and with what weight.
  function lanczosContributions(srcLen, dstLen) {
    const scale = srcLen / dstLen;
    const support = 3 * Math.max(1, scale);
    const table = [];
    for (let i = 0; i < dstLen; i++) {
      const center = (i + 0.5) * scale - 0.5;
      const lo = Math.max(0, Math.ceil(center - support));
      const hi = Math.min(srcLen - 1, Math.floor(center + support));
      const weights = [];
      let sum = 0;
      for (let j = lo; j <= hi; j++) {
        const w = lanczos((j - center) / Math.max(1, scale));
        weights.push([j, w]);
        sum += w;
      }
      table.push(weights.map(([j, w]) => [j, w / sum]));
    }
    return table;
  }

  function canvasOf(width, height) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    return [canvas, ctx];
  }

  function imageToTensor(source, width, height) {
    // 1. shrink the photo to at most 512 px on its long side
    let base = source;
    let baseW = width;
    let baseH = height;
    const long = Math.max(width, height);
    if (long > RESIZE_CAP) {
      const k = RESIZE_CAP / long;
      baseW = Math.max(1, Math.round(width * k));
      baseH = Math.max(1, Math.round(height * k));
      const [small, smallCtx] = canvasOf(baseW, baseH);
      smallCtx.imageSmoothingEnabled = true;
      smallCtx.imageSmoothingQuality = "high";
      smallCtx.drawImage(source, 0, 0, baseW, baseH);
      base = small;
    }

    // 2. Lanczos-3 down to 96x96, horizontally then vertically
    const [srcCanvas, srcCtx] = canvasOf(baseW, baseH);
    srcCtx.drawImage(base, 0, 0, baseW, baseH);
    const pixels = srcCtx.getImageData(0, 0, baseW, baseH).data;
    const xTable = lanczosContributions(baseW, IMG_SIZE);
    const yTable = lanczosContributions(baseH, IMG_SIZE);

    const rows = new Float32Array(IMG_SIZE * baseH * 3);
    for (let y = 0; y < baseH; y++) {
      for (let i = 0; i < IMG_SIZE; i++) {
        let r = 0, g = 0, bl = 0;
        for (const [j, w] of xTable[i]) {
          const o = (y * baseW + j) * 4;
          r += pixels[o] * w;
          g += pixels[o + 1] * w;
          bl += pixels[o + 2] * w;
        }
        const o = (y * IMG_SIZE + i) * 3;
        rows[o] = r;
        rows[o + 1] = g;
        rows[o + 2] = bl;
      }
    }

    const out = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
    for (let y = 0; y < IMG_SIZE; y++) {
      for (let i = 0; i < IMG_SIZE; i++) {
        let r = 0, g = 0, bl = 0;
        for (const [j, w] of yTable[y]) {
          const o = (j * IMG_SIZE + i) * 3;
          r += rows[o] * w;
          g += rows[o + 1] * w;
          bl += rows[o + 2] * w;
        }
        const o = (y * IMG_SIZE + i) * 3;
        out[o] = r;
        out[o + 1] = g;
        out[o + 2] = bl;
      }
    }

    return tf.tensor4d(out, [1, IMG_SIZE, IMG_SIZE, 3]);
  }

  function loadBitmap(blob) {
    if (window.createImageBitmap) {
      return createImageBitmap(blob).then((bitmap) => ({
        source: bitmap,
        width: bitmap.width,
        height: bitmap.height,
      }));
    }
    // Older Safari: decode through an <img> instead.
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => resolve({ source: img, width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => reject(new Error("The image could not be read."));
      img.src = url;
    });
  }

  function topResults(probabilities) {
    const probs = Array.from(probabilities);
    const order = probs
      .map((_, index) => index)
      .sort((a, b) => probs[b] - probs[a])
      .slice(0, 3);
    return order.map((index) => {
      const name = CLASS_NAMES[index] || "class " + index;
      const style = CLASS_STYLE[name] || FALLBACK_STYLE;
      return {
        name: name,
        emoji: style[0],
        color: style[1],
        probability: Math.round(probs[index] * 1000) / 10,
      };
    });
  }

  async function predict(blob) {
    const image = await loadBitmap(blob);
    const input = imageToTensor(image.source, image.width, image.height);
    let output = null;
    try {
      output = model.predict(input);
      const probabilities = await output.data();
      const top = topResults(probabilities);
      const thresholdPct = Math.round(CONFIDENCE_THRESHOLD * 1000) / 10;
      return {
        ok: true,
        demo: false,
        width: image.width,
        height: image.height,
        top: top,
        confident: top[0].probability >= thresholdPct,
        threshold: thresholdPct,
      };
    } finally {
      input.dispose();
      if (output) output.dispose();
    }
  }

  let stream = null;
  let busy = false;

  /* ----------------------------- tabs ----------------------------------- */

  function selectTab(name) {
    const camera = name === "camera";

    tabUpload.classList.toggle("is-active", !camera);
    tabCamera.classList.toggle("is-active", camera);
    tabUpload.setAttribute("aria-selected", String(!camera));
    tabCamera.setAttribute("aria-selected", String(camera));

    panelUpload.hidden = camera;
    panelCamera.hidden = !camera;

    // Going back to upload must switch the camera light off: stop every track
    // and drop the stream, not just hide the video element.
    if (!camera) resetCameraBox();
  }

  tabUpload.addEventListener("click", () => selectTab("upload"));
  tabCamera.addEventListener("click", () => selectTab("camera"));

  /* ----------------------------- result states -------------------------- */

  function showOnly(element) {
    [emptyState, loadingState, errorState, resultCard].forEach((node) => {
      node.hidden = node !== element;
    });
    fineprint.hidden = element !== resultCard;
  }

  function showError(message) {
    errorText.textContent = message;
    showOnly(errorState);
  }

  // A darker shade of the class colour: the raw colour is too pale to read
  // as text for classes such as white-glass or trash.
  function darken(hex, amount) {
    const value = parseInt(hex.replace("#", ""), 16);
    const parts = [(value >> 16) & 255, (value >> 8) & 255, value & 255];
    return (
      "#" +
      parts
        .map((channel) => Math.round(channel * (1 - amount)).toString(16).padStart(2, "0"))
        .join("")
    );
  }

  function renderResult(data) {
    const best = data.top[0];
    // Below the threshold the server sends confident: false, and the card
    // switches to a calm "Not sure" look with no class colour.
    const sure = data.confident !== false;

    resultCard.classList.toggle("is-unsure", !sure);

    if (sure) {
      resultCard.style.setProperty("--accent", best.color);
      resultCard.style.setProperty("--accent-ink", darken(best.color, 0.4));
      resultCard.style.setProperty("--soft", best.color + "1f");
      resultEyebrow.textContent = "Most likely class";
      resultEmoji.textContent = best.emoji;
      resultClass.textContent = best.name;
      resultConfidence.textContent = best.probability.toFixed(1) + "% confidence";
      resultClosest.hidden = true;
      resultClosest.textContent = "";
    } else {
      resultCard.style.removeProperty("--accent");
      resultCard.style.removeProperty("--accent-ink");
      resultCard.style.removeProperty("--soft");
      resultEyebrow.textContent = "Not sure";
      resultEmoji.textContent = "\u{1F914}";
      resultClass.textContent = "This does not look like one of the 12 waste classes";
      resultConfidence.textContent =
        "No class scored above " + (data.threshold ?? 55) + "%.";
      resultClosest.hidden = false;
      resultClosest.textContent = "";
      const emoji = document.createElement("span");
      emoji.className = "closest-emoji";
      emoji.setAttribute("aria-hidden", "true");
      emoji.textContent = best.emoji;
      resultClosest.appendChild(document.createTextNode("Closest match: "));
      resultClosest.appendChild(emoji);
      resultClosest.appendChild(
        document.createTextNode(
          " " + best.name + " (" + best.probability.toFixed(1) + "%)"
        )
      );
    }

    resultBars.innerHTML = "";
    data.top.forEach((item) => {
      const row = document.createElement("li");

      const top = document.createElement("div");
      top.className = "bar-top";

      const name = document.createElement("span");
      name.className = "bar-name";
      const emoji = document.createElement("span");
      emoji.setAttribute("aria-hidden", "true");
      emoji.textContent = item.emoji;
      name.appendChild(emoji);
      name.appendChild(document.createTextNode(item.name));

      const pct = document.createElement("span");
      pct.className = "bar-pct";
      pct.textContent = item.probability.toFixed(1) + "%";

      top.appendChild(name);
      top.appendChild(pct);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = Math.max(item.probability, 1.5) + "%";
      fill.style.background = item.color;
      track.appendChild(fill);

      row.appendChild(top);
      row.appendChild(track);
      resultBars.appendChild(row);
    });

    demoNote.hidden = !data.demo;
    showOnly(resultCard);
    resultArea.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  /* ----------------------------- sending -------------------------------- */

  async function sendImage(blob, filename) {
    if (busy) return;

    await modelReady;
    if (!model) {
      showError(
        modelError
          ? "The model could not be loaded (" + modelError + ")."
          : "The model is still loading. Give it a second and try again."
      );
      return;
    }

    busy = true;
    showOnly(loadingState);

    try {
      const data = await predict(blob);
      renderResult(data);
    } catch (err) {
      showError("The prediction failed: " + (err && err.message ? err.message : err));
    } finally {
      busy = false;
    }
  }

  /* ----------------------------- upload --------------------------------- */

  function handleFile(file) {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      showError("That is not an image file. Please choose a JPG, PNG or WEBP photo.");
      return;
    }
    if (file.size > maxMb * 1024 * 1024) {
      showError("That image is bigger than " + maxMb + " MB. Try a smaller photo.");
      return;
    }

    uploadImage.src = URL.createObjectURL(file);
    uploadPreview.hidden = false;
    dropzone.hidden = true;
    sendImage(file, file.name || "upload.jpg");
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));

  ["dragenter", "dragover"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add("drag");
    });
  });
  ["dragleave", "dragend"].forEach((type) => {
    dropzone.addEventListener(type, () => dropzone.classList.remove("drag"));
  });
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("drag");
    const file = event.dataTransfer.files[0];
    handleFile(file);
  });

  // Stop the browser from opening a photo that is dropped outside the box.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  clearUpload.addEventListener("click", () => {
    fileInput.value = "";
    uploadPreview.hidden = true;
    uploadImage.removeAttribute("src");
    dropzone.hidden = false;
    showOnly(emptyState);
  });

  // Paste a screenshot from the clipboard.
  window.addEventListener("paste", (event) => {
    const items = (event.clipboardData || {}).items || [];
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        handleFile(item.getAsFile());
        break;
      }
    }
  });

  /* ----------------------------- camera --------------------------------- */

  function showCamHint(message) {
    camHint.textContent = message;
    camHint.hidden = false;
  }

  function stopStream() {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
    }
    video.srcObject = null;
    video.hidden = true;
  }

  function resetCameraBox() {
    stopStream();
    snapshot.hidden = true;
    snapshot.removeAttribute("src");
    camPlaceholder.hidden = false;
    startCam.hidden = false;
    snapBtn.hidden = true;
    retakeBtn.hidden = true;
    stopCam.hidden = true;
  }

  function cameraErrorMessage(error) {
    const name = error && error.name ? error.name : "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      return "The browser blocked the camera. Click the camera icon in the address bar, allow access, then press Start camera again.";
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      return "No camera was found. Plug one in, or use the upload box instead.";
    }
    if (name === "NotReadableError" || name === "TrackStartError") {
      return "The camera is busy in another app. Close it and try again.";
    }
    return "The camera did not start (" + (name || "unknown reason") + "). You can still upload a photo.";
  }

  startCam.addEventListener("click", async () => {
    camHint.hidden = true;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCamHint(
        "This browser will not give the page a camera here. Browsers only allow the " +
          "camera on an https address or on localhost, so use the upload box instead."
      );
      return;
    }

    startCam.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      if (panelCamera.hidden) {
        // she switched back to upload while the browser was asking for permission
        stopStream();
        return;
      }
      video.srcObject = stream;
      await video.play().catch(() => {});
      video.hidden = false;
      camPlaceholder.hidden = true;
      startCam.hidden = true;
      snapBtn.hidden = false;
      stopCam.hidden = false;
      retakeBtn.hidden = true;
      snapshot.hidden = true;
    } catch (error) {
      showCamHint(cameraErrorMessage(error));
    } finally {
      startCam.disabled = false;
    }
  });

  snapBtn.addEventListener("click", () => {
    if (!video.videoWidth) {
      showCamHint("The camera is still warming up. Give it a second and press Capture again.");
      return;
    }
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) {
          showError("The photo could not be read from the camera. Try again.");
          return;
        }
        snapshot.src = URL.createObjectURL(blob);
        snapshot.hidden = false;
        video.hidden = true;
        snapBtn.hidden = true;
        retakeBtn.hidden = false;
        stopStream();
        stopCam.hidden = true;
        sendImage(blob, "camera.jpg");
      },
      "image/jpeg",
      0.92
    );
  });

  retakeBtn.addEventListener("click", async () => {
    snapshot.hidden = true;
    retakeBtn.hidden = true;
    startCam.hidden = false;
    camPlaceholder.hidden = false;
    showOnly(emptyState);
    await startCam.click();
  });

  stopCam.addEventListener("click", () => {
    resetCameraBox();
  });

  renderClassPills();

  // Load the model once at startup, and let an early upload wait for it.
  const modelReady = loadModel();

  window.addEventListener("pagehide", stopStream);
})();
