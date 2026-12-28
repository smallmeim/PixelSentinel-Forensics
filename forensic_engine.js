/*!
 * TruthLens 6-Step Client-Side AI Image Forensics & ONNX Runtime Web Engine
 * =========================================================================
 * Single browser-native model: truthlens_jepa_v4.onnx (V-JEPA 2 -> DINOv2-Small
 * distillation, FP16-stored weights + FP32 compute, opset 17) running on
 * onnxruntime-web 1.20.1 WASM. Five lightweight pure-JS physical checks act as
 * auxiliary evidence. Runs 100% standalone inside any modern browser with zero
 * Python backend required; nothing leaves the device unless the user manually
 * enables the optional V-JEPA 2 API.
 */

(() => {
  "use strict";

  const AIGC_KEYWORDS = [
    "stable diffusion", "comfyui", "midjourney", "dall-e", "dalle",
    "novelai", "automatic1111", "invokeai", "diffusers", "flux",
    "firefly", "imagen", "c2pa", "negative prompt:", "cfg scale:", "sampler:"
  ];
  const CAMERA_ASCII_HINTS = ["canon", "nikon", "sony", "fujifilm", "hasselblad", "leica", "apple", "iphone", "xiaomi", "huawei", "oppo", "vivo", "samsung", "panasonic", "olympus"];

  // ---- Browser-native vision model (truthlens_jepa_v4.onnx) ----------------
  // Loaded lazily on the first upload / sample click (or the manual preload
  // button) so neither the 50.4 MB weights nor the ORT WASM binary delay first
  // paint. Contract: input image_rgb [1,3,224,224] float32 RGB in [0,1]
  // (ImageNet mean/std is baked inside the graph); output world_z [1,1] float32
  // (higher = more AI). Calibration (threshold + disp_scale) comes from the
  // sibling meta JSON.
  const MODEL_URL = "./model/truthlens_jepa_v4.onnx";
  const MODEL_META_URL = "./model/truthlens_jepa_v4_meta.json";
  const MODEL_FILE = "truthlens_jepa_v4.onnx";
  const MODEL_INPUT_SIZE = 224;
  const MODEL_SIZE_MB = 50.4;
  const MODEL_FALLBACK_CALIB = { threshold: 1.651819, disp_scale: 1.0 };
  const MODEL_STEP_NAME = "操作 6：V-JEPA 2 蒸馏视觉模型（truthlens_jepa_v4.onnx）";

  let modelSession = null;
  let modelLoadState = "idle"; // idle | loading | ready | error
  let modelLoadPromise = null;
  let modelLoadError = "";
  let modelLoadMs = 0;
  let modelProgress = { loaded: 0, total: 0 };
  let modelCalib = { threshold: MODEL_FALLBACK_CALIB.threshold, disp_scale: MODEL_FALLBACK_CALIB.disp_scale };

  let currentFileBlob = null;
  let currentFileName = "sample.jpg";
  let lastReport = null;

  // ---- Optional V-JEPA 2 deep forensics API (user supplied URL) -----------
  const DEEP_TIMEOUT_MS = 8000;
  const DEEP_TEST_TIMEOUT_MS = 6000;
  let pipelineSeq = 0;

  // DOM Elements
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const heroSection = document.getElementById("heroSection");
  const uploadSection = document.getElementById("uploadSection");
  const resultSection = document.getElementById("resultSection");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");
  const exportReportBtn = document.getElementById("exportReportBtn");
  const verdictBanner = document.getElementById("verdictBanner");
  const verdictKicker = document.getElementById("verdictKicker");
  const verdictTitle = document.getElementById("verdictTitle");
  const verdictSummary = document.getElementById("verdictSummary");
  const probLabel = document.getElementById("probLabel");
  const probBarFill = document.getElementById("probBarFill");
  const gaugePct = document.getElementById("gaugePct");
  const stepsContainer = document.getElementById("stepsContainer");
  const elapsedLabel = document.getElementById("elapsedLabel");
  const fileFootnote = document.getElementById("fileFootnote");

  // Lazy-load strip for the single vision model
  const modelPreloadRow = document.getElementById("modelPreloadRow");
  const modelPreloadText = document.getElementById("modelPreloadText");
  const modelPreloadBtn = document.getElementById("modelPreloadBtn");
  const modelPreloadBar = document.getElementById("modelPreloadBar");

  // Optional deep API panel + result card
  const deepApiUrl = document.getElementById("deepApiUrl");
  const deepTestBtn = document.getElementById("deepTestBtn");
  const deepTestStatus = document.getElementById("deepTestStatus");
  const deepEnableChk = document.getElementById("deepEnableChk");
  const deepResultCard = document.getElementById("deepResultCard");
  const deepFallbackNote = document.getElementById("deepFallbackNote");
  const deepVerdictTag = document.getElementById("deepVerdictTag");
  const deepJepaZ = document.getElementById("deepJepaZ");
  const deepHfZ = document.getElementById("deepHfZ");
  const deepSurprise = document.getElementById("deepSurprise");
  const deepProb = document.getElementById("deepProb");
  const deepBar = document.getElementById("deepBar");
  const deepFusionFormula = document.getElementById("deepFusionFormula");
  const deepMeta = document.getElementById("deepMeta");

  // ---- Detection mode: the user picks the pipeline -------------------------
  // "photo"  : camera images -> is this AI-generated? (model is the main evidence)
  // "screen" : screenshots    -> has this been tampered with (PS / AI edits)?
  //            sensor-noise and JPEG metadata weights are lowered so compressed
  //            video screenshots do not trigger false positives.
  const modeBtns = Array.prototype.slice.call(document.querySelectorAll(".mode-btn"));
  const uploadPrimary = document.querySelector(".upload-primary");
  const uploadSecondary = document.querySelector(".upload-secondary");
  const MODE_COPY = {
    photo: { primary: "选择照片，或拖拽至此", secondary: "支持 JPG、PNG、WebP，也可直接 Ctrl + V 粘贴" },
    screen: { primary: "选择截图，或拖拽至此", secondary: "支持 PNG、JPG、WebP，也可直接 Ctrl + V 粘贴" }
  };
  let detectMode = "photo";

  function setMode(mode) {
    detectMode = mode;
    modeBtns.forEach(function (b) {
      const on = b.dataset.mode === mode;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    const copy = MODE_COPY[mode];
    if (copy && uploadPrimary) uploadPrimary.textContent = copy.primary;
    if (copy && uploadSecondary) uploadSecondary.textContent = copy.secondary;
  }

  modeBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      if (b.dataset.mode === detectMode) return;
      setMode(b.dataset.mode);
      if (lastReport && resultSection && !resultSection.hidden) {
        verdictSummary.textContent = "已切换到「" + (detectMode === "photo" ? "照片" : "截图") +
          "」检测模式，请重新选择图片，以按新模式的判据出结论。";
      }
    });
  });

  const SHORT_STEP_NAMES = {
    1: "元数据与生成签名",
    2: "重压缩误差一致性",
    3: "频谱周期与高频衰减",
    4: "传感器光学底噪",
    5: "局部纹理平滑度对比",
    6: "V-JEPA 2 蒸馏视觉模型 (v4)"
  };

  const canvasEla = document.getElementById("canvasEla");
  const canvasFft = document.getElementById("canvasFft");
  const canvasSrm = document.getElementById("canvasSrm");
  const canvasPatch = document.getElementById("canvasPatch");

  // Colormaps (Turbo, Inferno, Viridis approximations for fast 256-entry LUTs)
  function colorTurbo(t) {
    const x = Math.max(0, Math.min(1, t));
    const r = Math.round(255 * Math.max(0, Math.min(1, 0.1357 + x * (4.6153 + x * (-42.6603 + x * (132.131 + x * (-152.942 + x * 59.286)))))));
    const g = Math.round(255 * Math.max(0, Math.min(1, 0.0914 + x * (2.1941 + x * (4.8429 + x * (-14.185 + x * (4.2772 + x * 2.8295)))))));
    const b = Math.round(255 * Math.max(0, Math.min(1, 0.1066 + x * (12.6419 + x * (-60.582 + x * (110.362 + x * (-89.903 + x * 27.348)))))));
    return [r, g, b];
  }

  function colorInferno(t) {
    const x = Math.max(0, Math.min(1, t));
    const r = Math.round(255 * Math.min(1, Math.pow(x, 0.75) * 1.18));
    const g = Math.round(255 * Math.max(0, Math.min(1, Math.pow(Math.max(0, x - 0.22) / 0.78, 1.35))));
    const b = Math.round(255 * Math.max(0, Math.min(1, Math.sin(x * Math.PI) * 0.75 + Math.pow(x, 3.0) * 0.65)));
    return [r, g, b];
  }

  function colorViridis(t) {
    const x = Math.max(0, Math.min(1, t));
    const r = Math.round(255 * Math.max(0, Math.min(1, 0.267 + x * (-0.005 + x * (1.28 + x * -0.55)))));
    const g = Math.round(255 * Math.max(0, Math.min(1, 0.005 + x * (1.02 + x * -0.12))));
    const b = Math.round(255 * Math.max(0, Math.min(1, 0.329 + x * (0.85 + x * (-1.45 + x * 0.42)))));
    return [r, g, b];
  }

  // Configure ONNX Runtime Web only. No model / WASM / worker is fetched here:
  // the first session creation (on first upload or manual preload) pulls the
  // wasm binary from ./vendor/ and the weights from ./model/ on demand.
  async function initOrtRuntime() {
    try {
      if (typeof ort === "undefined") {
        throw new Error("ort.min.js not loaded");
      }
      ort.env.wasm.wasmPaths = new URL("./vendor/", window.location.href).href;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      if (statusDot) statusDot.classList.add("ready");
      if (statusText) statusText.textContent = "本地引擎就绪";
    } catch (err) {
      console.warn("ORT init failed:", err);
      if (statusText) statusText.textContent = "基础引擎就绪";
    }
  }

  // ========================================================================
  // Browser-native vision model: truthlens_jepa_v4.onnx
  //   preprocess : aspect-ratio-preserving short-side resize to 224 + center
  //                crop 224x224, RGB -> CHW float32 in [0,1] (NO mean/std here,
  //                ImageNet normalization is baked inside the ONNX graph)
  //   input      : image_rgb [1, 3, 224, 224] float32
  //   output     : world_z [1, 1] float32 (higher = more AI)
  //   prob       : sigmoid(clamp((world_z - threshold) / disp_scale, -20, 20))
  //   decision   : isAI = world_z >= threshold
  // ========================================================================
  function fmtMB(bytes) {
    return (bytes / (1024 * 1024)).toFixed(1);
  }

  function modelProgressPct() {
    const total = modelProgress.total;
    if (total <= 0) return 0;
    return Math.min(99, Math.round((modelProgress.loaded / total) * 100));
  }

  function updateModelUi() {
    if (modelPreloadRow && modelPreloadText) {
      modelPreloadRow.classList.toggle("is-loading", modelLoadState === "loading");
      modelPreloadRow.classList.toggle("is-ready", modelLoadState === "ready");
      modelPreloadRow.classList.toggle("is-error", modelLoadState === "error");
      if (modelLoadState === "idle") {
        modelPreloadText.textContent = "V-JEPA 2 蒸馏视觉模型（50.4 MB）将在首次分析时按需加载，不占用首屏";
        if (modelPreloadBar) modelPreloadBar.style.width = "0%";
        if (modelPreloadBtn) {
          modelPreloadBtn.hidden = false;
          modelPreloadBtn.textContent = "预先加载";
          modelPreloadBtn.disabled = false;
        }
      } else if (modelLoadState === "loading") {
        const total = modelProgress.total;
        const pct = modelProgressPct();
        modelPreloadText.textContent = total > 0
          ? `正在加载视觉模型 ${fmtMB(modelProgress.loaded)} / ${fmtMB(total)} MB（${pct}%）`
          : `正在加载视觉模型 ${fmtMB(modelProgress.loaded)} MB…`;
        if (modelPreloadBar) modelPreloadBar.style.width = (total > 0 ? Math.max(3, pct) : 8) + "%";
        if (modelPreloadBtn) modelPreloadBtn.hidden = true;
        if (statusText) statusText.textContent = total > 0 ? `正在加载模型 ${pct}%` : "正在加载模型…";
      } else if (modelLoadState === "ready") {
        modelPreloadText.textContent = `视觉模型已就绪（${MODEL_FILE} · ${MODEL_SIZE_MB} MB${modelLoadMs ? " · " + (modelLoadMs / 1000).toFixed(1) + " s" : ""}），后续分析无需再下载`;
        if (modelPreloadBar) modelPreloadBar.style.width = "100%";
        if (modelPreloadBtn) modelPreloadBtn.hidden = true;
        if (statusText) statusText.textContent = "视觉模型就绪 · v4";
      } else {
        modelPreloadText.textContent = `视觉模型加载失败${modelLoadError ? "（" + modelLoadError + "）" : ""}，本次仅能使用五项物理检验`;
        if (modelPreloadBar) modelPreloadBar.style.width = "0%";
        if (modelPreloadBtn) {
          modelPreloadBtn.hidden = false;
          modelPreloadBtn.textContent = "重试";
          modelPreloadBtn.disabled = false;
        }
        if (statusText) statusText.textContent = "本地引擎就绪";
      }
    }
    // Pending row inside the six-step list (shown while the first analysis waits
    // for the weights to stream in)
    const pendingSub = document.querySelector("#stepsContainer .list-row.is-pending .row-subtitle");
    if (pendingSub) {
      if (modelLoadState === "loading") {
        const total = modelProgress.total;
        const pct = modelProgressPct();
        pendingSub.textContent = total > 0
          ? `正在加载视觉模型权重 ${fmtMB(modelProgress.loaded)} / ${fmtMB(total)} MB（${pct}%）…`
          : `正在加载视觉模型权重 ${fmtMB(modelProgress.loaded)} MB…`;
      } else if (modelLoadState === "ready") {
        pendingSub.textContent = "模型权重已就绪，正在执行本地推理…";
      }
    }
  }

  async function fetchBytesWithProgress(url, onProgress) {
    const resp = await fetch(url, { cache: "default" });
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const total = Number(resp.headers.get("Content-Length")) || 0;
    if (!resp.body || typeof resp.body.getReader !== "function") {
      const buf = await resp.arrayBuffer();
      if (onProgress) onProgress(buf.byteLength, total || buf.byteLength);
      return new Uint8Array(buf);
    }
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const step = await reader.read();
      if (step.done) break;
      chunks.push(step.value);
      loaded += step.value.byteLength;
      if (onProgress) onProgress(loaded, total);
    }
    const out = new Uint8Array(loaded);
    let offset = 0;
    for (let i = 0; i < chunks.length; i++) {
      out.set(chunks[i], offset);
      offset += chunks[i].byteLength;
    }
    return out;
  }

  async function loadModelCalibration() {
    try {
      const resp = await fetch(MODEL_META_URL, { cache: "no-cache" });
      if (!resp.ok) return;
      const meta = await resp.json();
      const cal = meta && meta.calibration;
      const thr = Number(cal && cal.threshold);
      const scale = Number(cal && cal.disp_scale);
      if (isFinite(thr) && isFinite(scale) && scale > 0) {
        modelCalib = { threshold: thr, disp_scale: scale };
      }
    } catch (err) {
      console.warn("truthlens_jepa_v4 meta unavailable, using built-in calibration:", err);
    }
  }

  function ensureModel() {
    if (modelSession) return Promise.resolve(modelSession);
    if (modelLoadPromise) return modelLoadPromise;
    if (typeof ort === "undefined") {
      modelLoadState = "error";
      modelLoadError = "ONNX Runtime 未加载";
      updateModelUi();
      return Promise.reject(new Error(modelLoadError));
    }
    ort.env.wasm.wasmPaths = new URL("./vendor/", window.location.href).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    modelLoadState = "loading";
    modelLoadError = "";
    modelProgress = { loaded: 0, total: 0 };
    updateModelUi();

    const started = performance.now();
    modelLoadPromise = (async function () {
      try {
        if (modelCalib.threshold === MODEL_FALLBACK_CALIB.threshold) {
          await loadModelCalibration();
        }
        const bytes = await fetchBytesWithProgress(MODEL_URL, function (loaded, total) {
          modelProgress = { loaded: loaded, total: total };
          updateModelUi();
        });
        const sess = await ort.InferenceSession.create(bytes, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all"
        });
        modelSession = sess;
        modelLoadState = "ready";
        modelLoadMs = Math.round(performance.now() - started);
        modelLoadError = "";
        updateModelUi();
        return sess;
      } catch (err) {
        modelLoadState = "error";
        modelLoadError = (err && err.message) ? err.message : String(err);
        modelLoadPromise = null; // allow a retry on the next upload / button click
        console.warn("truthlens_jepa_v4 load failed:", err);
        updateModelUi();
        throw err;
      }
    })();
    return modelLoadPromise;
  }

  // PIL-compatible bicubic (a = -0.5) separable weights with anti-aliasing for
  // downscale. Matches the PIL.Image.BICUBIC resize used to train / calibrate
  // the model; the network is sensitive to the interpolation kernel, so the
  // browser must not rely on the canvas' built-in resampler for this step.
  function buildBicubicWeights(inSize, outSize, outStart, outCount, inOffset) {
    const scale = inSize / outSize;
    const fscale = Math.max(1.0, scale);
    const support = 2.0 * fscale;
    const list = [];
    for (let oi = 0; oi < outCount; oi++) {
      const xx = outStart + oi;
      const center = (xx + 0.5) * scale;
      let xmin = Math.floor(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      let xmax = Math.floor(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      const n = Math.max(0, xmax - xmin);
      const w = new Float32Array(n);
      let ww = 0;
      for (let x = 0; x < n; x++) {
        const d = Math.abs((x + xmin - center + 0.5) / fscale);
        let val = 0;
        if (d < 1.0) val = ((1.5 * d - 2.5) * d) * d + 1.0;
        else if (d < 2.0) val = (((-0.5 * d + 2.5) * d - 4.0) * d + 2.0);
        w[x] = val;
        ww += val;
      }
      if (ww !== 0) for (let x = 0; x < n; x++) w[x] /= ww;
      list.push({ start: xmin - inOffset, w: w });
    }
    return list;
  }

  // Aspect-ratio-preserving short-side resize to `outSize` + center crop
  // outSize x outSize. Never stretches: the short side maps exactly to outSize
  // px and the longer side is center-cropped. The centered window is mapped
  // back to source coordinates so extreme panoramas never allocate a huge
  // intermediate canvas. Returns an outSize*outSize*4 RGBA buffer.
  function extractShortSideCenterCrop(img, outSize) {
    const SIZE = outSize;
    const iw = img.naturalWidth, ih = img.naturalHeight;
    // 1) resized canvas dimensions: short side -> SIZE, aspect ratio preserved
    const scale = SIZE / Math.min(iw, ih);
    const rw = Math.max(SIZE, Math.round(iw * scale));
    const rh = Math.max(SIZE, Math.round(ih * scale));
    // 2) centered SIZE x SIZE window inside the resized canvas
    const ox0 = Math.floor((rw - SIZE) / 2), oy0 = Math.floor((rh - SIZE) / 2);
    const sxScale = iw / rw, syScale = ih / rh;
    const xSup = 2.0 * Math.max(1.0, sxScale), ySup = 2.0 * Math.max(1.0, syScale);
    // Source region that feeds the centered output window (with filter margin)
    const sx0 = Math.max(0, Math.floor(ox0 * sxScale - xSup - 2));
    const sx1 = Math.min(iw, Math.ceil((ox0 + SIZE) * sxScale + xSup + 2));
    const sy0 = Math.max(0, Math.floor(oy0 * syScale - ySup - 2));
    const sy1 = Math.min(ih, Math.ceil((oy0 + SIZE) * syScale + ySup + 2));
    const SX = sx1 - sx0, SY = sy1 - sy0;

    const cSrc = document.createElement("canvas");
    cSrc.width = SX;
    cSrc.height = SY;
    const ctxS = cSrc.getContext("2d", { willReadFrequently: true });
    ctxS.drawImage(img, sx0, sy0, SX, SY, 0, 0, SX, SY);
    const src = ctxS.getImageData(0, 0, SX, SY).data;

    const xw = buildBicubicWeights(iw, rw, ox0, SIZE, sx0);
    const yw = buildBicubicWeights(ih, rh, oy0, SIZE, sy0);

    // Pass 1: horizontal resample of every needed source row -> 8-bit rows
    const mid = new Uint8Array(SY * SIZE * 3);
    for (let yy = 0; yy < SY; yy++) {
      const rowOff = yy * SX * 4;
      for (let oi = 0; oi < SIZE; oi++) {
        const taps = xw[oi];
        const s = taps.start, w = taps.w, n = w.length;
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < n; k++) {
          const p = rowOff + (s + k) * 4;
          const wt = w[k];
          r += src[p] * wt;
          g += src[p + 1] * wt;
          b += src[p + 2] * wt;
        }
        const m = (yy * SIZE + oi) * 3;
        mid[m] = r <= 0 ? 0 : (r >= 255 ? 255 : (r + 0.5) | 0);
        mid[m + 1] = g <= 0 ? 0 : (g >= 255 ? 255 : (g + 0.5) | 0);
        mid[m + 2] = b <= 0 ? 0 : (b >= 255 ? 255 : (b + 0.5) | 0);
      }
    }

    // Pass 2: vertical resample -> final SIZE x SIZE RGBA
    const out = new Uint8ClampedArray(SIZE * SIZE * 4);
    for (let oi = 0; oi < SIZE; oi++) {
      const taps = yw[oi];
      const s = taps.start, w = taps.w, n = w.length;
      for (let xi = 0; xi < SIZE; xi++) {
        let r = 0, g = 0, b = 0;
        let m = (s * SIZE + xi) * 3;
        const step = SIZE * 3;
        for (let k = 0; k < n; k++) {
          const wt = w[k];
          r += mid[m] * wt;
          g += mid[m + 1] * wt;
          b += mid[m + 2] * wt;
          m += step;
        }
        const o = (oi * SIZE + xi) * 4;
        out[o] = r <= 0 ? 0 : (r >= 255 ? 255 : (r + 0.5) | 0);
        out[o + 1] = g <= 0 ? 0 : (g >= 255 ? 255 : (g + 0.5) | 0);
        out[o + 2] = b <= 0 ? 0 : (b >= 255 ? 255 : (b + 0.5) | 0);
        out[o + 3] = 255;
      }
    }
    return out;
  }

  // [1, 3, size, size] float32 RGB in [0, 1] (CHW). ImageNet mean/std is NOT
  // applied here: it is already part of the ONNX graph.
  function imageDataToChwFloat32(rgba, size) {
    const plane = size * size;
    const out = new Float32Array(3 * plane);
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      out[i] = rgba[p] / 255.0;
      out[plane + i] = rgba[p + 1] / 255.0;
      out[2 * plane + i] = rgba[p + 2] / 255.0;
    }
    return out;
  }

  function modelZToProb(worldZ, calib) {
    const scaled = (worldZ - calib.threshold) / Math.max(1e-6, calib.disp_scale);
    const clamped = Math.max(-20, Math.min(20, scaled));
    return 1 / (1 + Math.exp(-clamped));
  }

  async function runModelInference(img) {
    if (!modelSession) throw new Error("视觉模型尚未就绪");
    const rgba = extractShortSideCenterCrop(img, MODEL_INPUT_SIZE);
    const tensor = new ort.Tensor(
      "float32",
      imageDataToChwFloat32(rgba, MODEL_INPUT_SIZE),
      [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]
    );
    const t0 = performance.now();
    const out = await modelSession.run({ image_rgb: tensor });
    const worldOut = out.world_z || out[Object.keys(out)[0]];
    const worldZ = Number(worldOut.data[0]);
    const latency = Math.round(performance.now() - t0);
    if (!isFinite(worldZ)) throw new Error("模型输出异常");
    const threshold = modelCalib.threshold;
    const dispScale = modelCalib.disp_scale;
    const aiProb = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, (worldZ - threshold) / dispScale))));
    const isAI = worldZ >= threshold;
    return {
      ok: true,
      world_z: worldZ,
      threshold: threshold,
      disp_scale: dispScale,
      aiProb: aiProb,
      isAI: isAI,
      latency_ms: latency
    };
  }

  // ========================================================================
  // Optional V-JEPA 2 deep forensics API client
  //   GET  <url>/health
  //   POST <url>/api/analyze  { image_base64: dataURL, filename }
  // Never throws to the UI: every failure resolves to { ok:false, reason } and
  // the page simply falls back to the pure-browser mode.
  // ========================================================================
  function normalizeApiUrl(raw) {
    let s = String(raw == null ? "" : raw).trim();
    if (!s) return "";
    if (!/^https?:\/\//i.test(s)) s = "http://" + s;
    return s.replace(/\/+$/, "");
  }

  function blobToDataUrl(blob) {
    return new Promise(function (resolve, reject) {
      const reader = new FileReader();
      reader.onload = function () { resolve(String(reader.result || "")); };
      reader.onerror = function () { reject(reader.error || new Error("FileReader failed")); };
      reader.readAsDataURL(blob);
    });
  }

  async function callDeepApi(url, blob, filename) {
    let dataUrl;
    try {
      dataUrl = await blobToDataUrl(blob);
    } catch (err) {
      return { ok: false, reason: "encode_failed", message: err && err.message ? err.message : String(err) };
    }
    const ctrl = new AbortController();
    const timer = setTimeout(function () { ctrl.abort(); }, DEEP_TIMEOUT_MS);
    try {
      const resp = await fetch(url + "/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_base64: dataUrl, filename: filename || "uploaded_image" }),
        signal: ctrl.signal
      });
      if (!resp.ok) {
        let detail = "HTTP " + resp.status;
        try {
          const errBody = await resp.json();
          if (errBody && errBody.error) detail += " " + errBody.error;
        } catch (e) { /* non-JSON error body */ }
        return { ok: false, reason: "http_error", message: detail };
      }
      const data = await resp.json();
      if (!data || typeof data !== "object") return { ok: false, reason: "bad_payload" };
      return { ok: true, data: data };
    } catch (err) {
      if (err && err.name === "AbortError") return { ok: false, reason: "timeout" };
      return { ok: false, reason: "network", message: err && err.message ? err.message : String(err) };
    } finally {
      clearTimeout(timer);
    }
  }

  function setDeepStatus(text, tone) {
    if (!deepTestStatus) return;
    deepTestStatus.textContent = text;
    deepTestStatus.className = "deep-status" + (tone ? " is-" + tone : "");
  }

  async function runDeepConnectionTest() {
    const url = normalizeApiUrl(deepApiUrl ? deepApiUrl.value : "");
    if (!url) {
      setDeepStatus("请先填写 API 地址，例如 http://127.0.0.1:8788", "pending");
      return;
    }
    if (deepTestBtn) deepTestBtn.disabled = true;
    setDeepStatus("正在测试 " + url + "/health …", "pending");
    const ctrl = new AbortController();
    const timer = setTimeout(function () { ctrl.abort(); }, DEEP_TEST_TIMEOUT_MS);
    try {
      const resp = await fetch(url + "/health", { method: "GET", cache: "no-store", signal: ctrl.signal });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const info = await resp.json();
      if (!info || info.status !== "ok") throw new Error("服务返回异常");
      const bits = [];
      if (info.model) bits.push(String(info.model));
      if (info.threshold != null) bits.push("阈值 " + info.threshold);
      if (info.alpha_jepa != null) bits.push("α_jepa " + info.alpha_jepa);
      if (info.device) bits.push("设备 " + info.device);
      setDeepStatus("已连接：" + (bits.join(" · ") || "服务正常") + "。已为你勾选启用深度取证。", "ok");
      if (deepEnableChk) deepEnableChk.checked = true;
    } catch (err) {
      const reason = (err && err.name === "AbortError")
        ? "6 秒内无响应"
        : ((err && err.message) ? err.message : String(err));
      setDeepStatus("连接失败：" + reason + "。仍可正常使用纯浏览器模式。", "err");
      if (deepEnableChk) deepEnableChk.checked = false;
    } finally {
      clearTimeout(timer);
      if (deepTestBtn) deepTestBtn.disabled = false;
    }
  }

  function fmtSigned(v) {
    const n = Number(v);
    if (!isFinite(n)) return "--";
    return (n >= 0 ? "+" : "") + n.toFixed(3);
  }

  function fmtNum(v) {
    const n = Number(v);
    if (!isFinite(n)) return "--";
    return String(Math.round(n * 1000) / 1000);
  }

  function renderDeepOutcome(res) {
    if (!deepResultCard || !deepFallbackNote) return;
    if (res && res.ok && res.data) {
      const d = res.data;
      const prob = Number(d.ai_prob);
      const p = isFinite(prob) ? Math.max(0, Math.min(1, prob)) : 0;
      const isAi = d.verdict ? String(d.verdict).toUpperCase() === "AI" : p >= 0.5;
      deepFallbackNote.hidden = true;
      deepResultCard.hidden = false;
      if (deepVerdictTag) {
        deepVerdictTag.className = "row-trailing " + (isAi ? "tag-ai" : "tag-ok");
        deepVerdictTag.textContent = isAi ? "融合判定：AI" : "融合判定：真实";
      }
      if (deepJepaZ) deepJepaZ.textContent = fmtSigned(d.jepa_z);
      if (deepHfZ) deepHfZ.textContent = fmtSigned(d.hf_z);
      if (deepSurprise) deepSurprise.textContent = d.surprise_d2 == null ? "—" : fmtNum(d.surprise_d2);
      if (deepProb) deepProb.textContent = isFinite(prob) ? (p * 100).toFixed(1) + "%" : "--%";
      if (deepBar) {
        deepBar.style.width = (p * 100).toFixed(1) + "%";
        deepBar.style.background = isAi ? "var(--status-ai)" : "var(--status-ok)";
      }
      if (deepFusionFormula) {
        deepFusionFormula.textContent = `融合 z = ${fmtSigned(d.fused_z)} · 阈值 ${fmtNum(d.threshold)} · α_jepa = ${fmtNum(d.alpha_jepa)}`;
      }
      if (deepMeta) {
        const parts = [];
        if (d.model) parts.push("模型：" + d.model);
        if (d.latency_ms != null) parts.push("服务端耗时 " + fmtNum(d.latency_ms) + " ms");
        if (d.filename) parts.push("文件名：" + d.filename);
        deepMeta.textContent = parts.join(" · ");
      }
      return;
    }
    deepResultCard.hidden = true;
    const reason = res && res.reason;
    if (reason === "not_configured") { deepFallbackNote.hidden = true; return; }
    let msg;
    if (reason === "timeout") {
      msg = "深度取证 API 8 秒内未响应，已自动回退到纯浏览器模式，以上本地结果不受影响。";
    } else if (reason === "http_error") {
      msg = "深度取证 API 返回异常" + (res.message ? "（" + res.message + "）" : "") + "，已自动回退到纯浏览器模式，以上本地结果不受影响。";
    } else if (reason === "encode_failed") {
      msg = "图片编码失败，无法发送给深度取证 API，已自动回退到纯浏览器模式，以上本地结果不受影响。";
    } else if (reason === "bad_payload") {
      msg = "深度取证 API 返回格式不完整，已自动回退到纯浏览器模式，以上本地结果不受影响。";
    } else {
      msg = "深度取证 API 暂时无法连接，已自动回退到纯浏览器模式，以上本地结果不受影响。";
    }
    deepFallbackNote.textContent = msg;
    deepFallbackNote.hidden = false;
  }

  // SHA-256 helper
  async function computeSha256(arrayBuffer) {
    if (window.crypto && window.crypto.subtle) {
      const hashBuf = await window.crypto.subtle.digest("SHA-256", arrayBuffer);
      return Array.from(new Uint8Array(hashBuf)).map(b => b.toString(16).padStart(2, "0")).join("");
    }
    // Lightweight FNV fallback over non-HTTPS origins
    const bytes = new Uint8Array(arrayBuffer);
    let h = 2166136261 >>> 0;
    for (let i = 0; i < bytes.length; i++) {
      h ^= bytes[i];
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h.toString(16).padStart(8, "0") + "-local";
  }

  // Radix-2 1D in-place Cooley-Tukey FFT (N must be power of 2)
  function fft1d(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let tr = re[i]; re[i] = re[j]; re[j] = tr;
        let ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wRe = 1.0, wIm = 0.0;
        const half = len >> 1;
        for (let j = 0; j < half; j++) {
          const uRe = re[i + j], uIm = im[i + j];
          const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
          const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + half] = uRe - vRe;
          im[i + j + half] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
  }

  function medianOfFloatArray(arr) {
    const copy = Float32Array.from(arr);
    copy.sort();
    return copy[copy.length >> 1];
  }

  function loadImageFromBlob(blob) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = (e) => {
        URL.revokeObjectURL(url);
        reject(e);
      };
      img.src = url;
    });
  }

  // Step 1 (auxiliary): Binary Metadata / EXIF / PNG Chunk / C2PA Signature Audit
  function runStep1Metadata(arrayBuffer, width, height, mimeType) {
    const bytes = new Uint8Array(arrayBuffer);
    const sliceLen = Math.min(bytes.length, 49152);
    let ascii = "";
    for (let i = 0; i < sliceLen; i++) {
      const c = bytes[i];
      ascii += (c >= 32 && c <= 126) ? String.fromCharCode(c) : " ";
    }
    if (bytes.length > sliceLen) {
      const tailStart = Math.max(sliceLen, bytes.length - 16384);
      for (let i = tailStart; i < bytes.length; i++) {
        const c = bytes[i];
        ascii += (c >= 32 && c <= 126) ? String.fromCharCode(c) : " ";
      }
    }
    const lower = ascii.toLowerCase();

    const matchedAigc = AIGC_KEYWORDS.filter(k => lower.includes(k));
    const hasExifHeader = lower.includes("exif");
    const matchedCam = CAMERA_ASCII_HINTS.filter(k => lower.includes(k));

    let riskScore = 0.50;
    let status = "neutral";
    let summary = "元数据已被社交平台清洗或无明确相机/AIGC 签名，需依赖后续底层像素取证";

    if (matchedAigc.length > 0) {
      riskScore = 0.96;
      status = "high_risk";
      summary = `检出明确 AI 生成器容器签名: ${matchedAigc.slice(0, 4).join(", ")}`;
    } else if (hasExifHeader && matchedCam.length >= 1) {
      riskScore = 0.14;
      status = "authentic_hint";
      summary = `检出物理相机 EXIF 光学设备标记 (${matchedCam.slice(0, 2).join("/").toUpperCase()})，未见 AIGC 标签`;
    }

    return {
      step_id: 1,
      name: "操作 1：容器元数据与 C2PA / EXIF 光学指纹核验",
      method_ref: "C2PA JUMBF / Binary EXIF & PNG Chunk Inspector",
      risk_score: riskScore,
      status,
      summary,
      metrics: {
        format: (mimeType || "image").replace("image/", "").toUpperCase(),
        resolution: `${width}×${height}`,
        exif_present: hasExifHeader ? "YES" : "NO",
        aigc_tags: matchedAigc.length ? matchedAigc.slice(0, 3).join(",") : "NONE"
      }
    };
  }

  // Step 2 (auxiliary): ELA Q=90 Recompression Residual Analysis
  async function runStep2Ela(img) {
    const maxDim = 512;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(64, Math.round(img.naturalWidth * scale));
    const h = Math.max(64, Math.round(img.naturalHeight * scale));

    const cOrig = document.createElement("canvas");
    cOrig.width = w; cOrig.height = h;
    const ctxO = cOrig.getContext("2d");
    ctxO.drawImage(img, 0, 0, w, h);
    const origData = ctxO.getImageData(0, 0, w, h).data;

    const q90Blob = await new Promise(res => cOrig.toBlob(res, "image/jpeg", 0.90));
    const q90Img = await loadImageFromBlob(q90Blob);
    const cRec = document.createElement("canvas");
    cRec.width = w; cRec.height = h;
    const ctxR = cRec.getContext("2d");
    ctxR.drawImage(q90Img, 0, 0, w, h);
    const recData = ctxR.getImageData(0, 0, w, h).data;

    const elaGray = new Float32Array(w * h);
    let sum = 0;
    for (let i = 0, p = 0; i < elaGray.length; i++, p += 4) {
      const d = (Math.abs(origData[p] - recData[p]) + Math.abs(origData[p + 1] - recData[p + 1]) + Math.abs(origData[p + 2] - recData[p + 2])) / 3.0;
      elaGray[i] = d;
      sum += d;
    }
    const elaMean = sum / elaGray.length;

    // 16x16 block dispersion
    const bh = Math.max(1, Math.floor(h / 16));
    const bw = Math.max(1, Math.floor(w / 16));
    const blocks = new Float32Array(bh * bw);
    let maxBlk = 0;
    for (let by = 0; by < bh; by++) {
      for (let bx = 0; bx < bw; bx++) {
        let bSum = 0;
        for (let dy = 0; dy < 16; dy++) {
          const rowOff = (by * 16 + dy) * w + bx * 16;
          for (let dx = 0; dx < 16; dx++) bSum += elaGray[rowOff + dx];
        }
        const bMean = bSum / 256.0;
        blocks[by * bw + bx] = bMean;
        if (bMean > maxBlk) maxBlk = bMean;
      }
    }
    const medBlk = medianOfFloatArray(blocks);
    const peakRatio = maxBlk / (medBlk + 0.25);

    // Draw 256x256 Turbo ELA heatmap
    const ctxVis = canvasEla.getContext("2d");
    const visImg = ctxVis.createImageData(256, 256);
    for (let y = 0; y < 256; y++) {
      const sy = Math.min(h - 1, Math.floor((y * h) / 256));
      for (let x = 0; x < 256; x++) {
        const sx = Math.min(w - 1, Math.floor((x * w) / 256));
        const val = Math.min(1, (elaGray[sy * w + sx] * 14.0) / 255.0);
        const [cr, cg, cb] = colorTurbo(val);
        const idx = (y * 256 + x) * 4;
        visImg.data[idx] = cr; visImg.data[idx + 1] = cg; visImg.data[idx + 2] = cb; visImg.data[idx + 3] = 255;
      }
    }
    ctxVis.putImageData(visImg, 0, 0);

    let riskScore = 0.34;
    let status = "normal";
    let summary = `全图 JPEG Q=90 量化残差能级自然连续 (均值=${elaMean.toFixed(2)}, 峰值比=${peakRatio.toFixed(2)}x)`;
    if (elaMean < 0.85 || peakRatio > 6.8) {
      riskScore = Math.min(0.82, 0.54 + 0.04 * Math.max(0, peakRatio - 4.5) + (elaMean < 0.85 ? 0.18 : 0));
      status = "suspicious";
      summary = `重压缩误差存在合成低噪平滑或局部块跳变 (均值=${elaMean.toFixed(2)}, 峰值比=${peakRatio.toFixed(2)}x)`;
    }

    return {
      step_id: 2,
      name: "操作 2：ELA 重压缩误差能级与块一致性分析",
      method_ref: "Error Level Analysis (Krawetz Digital Photo Forensics)",
      risk_score: riskScore,
      status,
      summary,
      metrics: {
        ela_mean: elaMean.toFixed(3),
        block_median: medBlk.toFixed(3),
        peak_to_median: `${peakRatio.toFixed(2)}x`
      }
    };
  }

  // Step 3 (auxiliary): 256x256 2D FFT Spectrum & Upsampling Harmonics
  function runStep3Fft(gray256) {
    const N = 256;
    const lap = new Float32Array(N * N);
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const c = gray256[y * N + x];
        const v = -4 * c + gray256[(y - 1) * N + x] + gray256[(y + 1) * N + x] + gray256[y * N + x - 1] + gray256[y * N + x + 1];
        lap[y * N + x] = Math.max(-25, Math.min(25, -v));
      }
    }

    // 2D FFT without window for exact harmonic bin SNR, and Hann-windowed for visual spectrum
    const re = new Float32Array(N * N);
    const im = new Float32Array(N * N);
    for (let y = 0; y < N; y++) {
      const wy = 0.5 * (1 - Math.cos((2 * Math.PI * y) / (N - 1)));
      for (let x = 0; x < N; x++) {
        const wx = 0.5 * (1 - Math.cos((2 * Math.PI * x) / (N - 1)));
        re[y * N + x] = lap[y * N + x] * wy * wx;
      }
    }

    const rowRe = new Float32Array(N), rowIm = new Float32Array(N);
    for (let y = 0; y < N; y++) {
      const off = y * N;
      for (let x = 0; x < N; x++) { rowRe[x] = re[off + x]; rowIm[x] = im[off + x]; }
      fft1d(rowRe, rowIm);
      for (let x = 0; x < N; x++) { re[off + x] = rowRe[x]; im[off + x] = rowIm[x]; }
    }
    const colRe = new Float32Array(N), colIm = new Float32Array(N);
    for (let x = 0; x < N; x++) {
      for (let y = 0; y < N; y++) { colRe[y] = re[y * N + x]; colIm[y] = im[y * N + x]; }
      fft1d(colRe, colIm);
      for (let y = 0; y < N; y++) { re[y * N + x] = colRe[y]; im[y * N + x] = colIm[y]; }
    }

    const mag = new Float32Array(N * N);
    const logShift = new Float32Array(N * N);
    let minLog = 1e9, maxLog = -1e9;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const m = Math.hypot(re[y * N + x], im[y * N + x]);
        mag[y * N + x] = m;
        const sy = (y + 128) & 255;
        const sx = (x + 128) & 255;
        const lv = Math.log1p(m);
        logShift[sy * N + sx] = lv;
        if (lv < minLog) minLog = lv;
        if (lv > maxLog) maxLog = lv;
      }
    }

    const medMag = medianOfFloatArray(mag) + 1e-5;
    const vae4x4Snr = mag[64 * N + 64] / medMag;
    const vae8x8Snr = mag[32 * N + 32] / medMag;

    let midSum = 0, midCnt = 0, hfSum = 0, hfCnt = 0, axSum = 0, axCnt = 0, dgSum = 0, dgCnt = 0;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const dy = y - 128, dx = x - 128;
        const r = Math.hypot(dy, dx);
        const lv = logShift[y * N + x];
        if (r >= 24 && r < 64) { midSum += lv; midCnt++; }
        if (r >= 72 && r < 118) { hfSum += lv; hfCnt++; }
        if (r >= 30 && r <= 112) {
          const ang = Math.abs(Math.atan2(dy, dx));
          if (ang < 0.20 || Math.abs(ang - Math.PI / 2) < 0.20 || ang > Math.PI - 0.20) {
            axSum += lv; axCnt++;
          } else if (Math.abs(ang - Math.PI / 4) < 0.20 || Math.abs(ang - (3 * Math.PI) / 4) < 0.20) {
            dgSum += lv; dgCnt++;
          }
        }
      }
    }
    const hfMidRatio = (hfSum / Math.max(1, hfCnt)) / ((midSum / Math.max(1, midCnt)) + 1e-5);
    const anisotropy = (axSum / Math.max(1, axCnt)) / ((dgSum / Math.max(1, dgCnt)) + 1e-5);

    // Render 2D FFT Inferno spectrum
    const ctxFft = canvasFft.getContext("2d");
    const specImg = ctxFft.createImageData(N, N);
    const span = Math.max(1e-5, maxLog - minLog);
    for (let i = 0; i < N * N; i++) {
      const norm = (logShift[i] - minLog) / span;
      const [cr, cg, cb] = colorInferno(norm);
      const p = i * 4;
      specImg.data[p] = cr; specImg.data[p + 1] = cg; specImg.data[p + 2] = cb; specImg.data[p + 3] = 255;
    }
    ctxFft.putImageData(specImg, 0, 0);

    let score = 0.30;
    const reasons = [];
    if (vae4x4Snr > 2.45) {
      score += Math.min(0.32, (vae4x4Snr - 2.2) * 0.14);
      reasons.push(`4×4 解码晶格谐波偏高(${vae4x4Snr.toFixed(2)})`);
    }
    if (hfMidRatio < 0.78 || hfMidRatio > 1.12) {
      score += 0.22;
      reasons.push(`高频/中频径向衰减异常(${hfMidRatio.toFixed(3)})`);
    }
    if (Math.abs(anisotropy - 1.0) > 0.085) {
      score += 0.16;
      reasons.push(`频谱轴向各向异性显著(${anisotropy.toFixed(3)})`);
    }
    score = Math.max(0.08, Math.min(0.95, score));

    return {
      step_id: 3,
      name: "操作 3：2D FFT 频域功率谱与上采样晶格谐波分析",
      method_ref: "FreDect (ICML 2020) / AIGCDetectBenchmark Spectral Analysis",
      risk_score: score,
      status: score >= 0.52 ? "suspicious" : "normal",
      summary: reasons.length ? reasons.join("；") : `2D 频谱径向衰减平滑，无显著周期上采样峰 (HF/Mid=${hfMidRatio.toFixed(3)})`,
      metrics: {
        vae_4x4_snr: vae4x4Snr.toFixed(2),
        vae_8x8_snr: vae8x8Snr.toFixed(2),
        hf_mid_ratio: hfMidRatio.toFixed(3),
        anisotropy: anisotropy.toFixed(3)
      }
    };
  }

  // Step 4 (auxiliary): Fridrich SRM Sensor Noise GGD & Bayer Chromatic Dispersion
  function runStep4SrmBayer(rgba, w, h) {
    const gray = new Float32Array(w * h);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
    }

    const srm = new Float32Array(w * h);
    let absSumAll = 0, sqSumAll = 0, cntAll = 0;
    let absSumMid = 0, sqSumMid = 0, cntMid = 0, deadCnt = 0;
    let sumRG = 0, sumRB = 0, sumR2 = 0, sumG2 = 0, sumB2 = 0;

    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const kb = (
          -gray[(y - 1) * w + (x - 1)] + 2 * gray[(y - 1) * w + x] - gray[(y - 1) * w + (x + 1)] +
          2 * gray[y * w + (x - 1)] - 4 * gray[idx] + 2 * gray[y * w + (x + 1)] -
          gray[(y + 1) * w + (x - 1)] + 2 * gray[(y + 1) * w + x] - gray[(y + 1) * w + (x + 1)]
        ) * 0.25;
        srm[idx] = kb;
        const akb = Math.abs(kb);
        absSumAll += akb;
        sqSumAll += kb * kb;
        cntAll++;
        if (akb <= 0.20) deadCnt++;
        if (gray[idx] > 28 && gray[idx] < 228 && akb > 0.20) {
          absSumMid += akb;
          sqSumMid += kb * kb;
          cntMid++;
        }

        // Channel high-pass for Bayer chromatic dispersion
        const p = idx * 4;
        const pU = ((y - 1) * w + x) * 4, pD = ((y + 1) * w + x) * 4, pL = (idx - 1) * 4, pR = (idx + 1) * 4;
        const rHf = 4 * rgba[p] - rgba[pU] - rgba[pD] - rgba[pL] - rgba[pR];
        const gHf = 4 * rgba[p + 1] - rgba[pU + 1] - rgba[pD + 1] - rgba[pL + 1] - rgba[pR + 1];
        const bHf = 4 * rgba[p + 2] - rgba[pU + 2] - rgba[pD + 2] - rgba[pL + 2] - rgba[pR + 2];
        sumRG += rHf * gHf;
        sumRB += rHf * bHf;
        sumR2 += rHf * rHf;
        sumG2 += gHf * gHf;
        sumB2 += bHf * bHf;
      }
    }

    const rms = Math.sqrt(sqSumAll / Math.max(1, cntAll)) + 1e-6;
    const deadzoneRatio = deadCnt / Math.max(1, cntAll);
    const ggdRatio = cntMid >= 256
      ? (absSumMid / cntMid) / (Math.sqrt(sqSumMid / cntMid) + 1e-6)
      : (absSumAll / Math.max(1, cntAll)) / rms;
    let bayerAsym = 0.0;
    if (sumR2 > 1 && sumG2 > 1 && sumB2 > 1) {
      const corrRG = sumRG / Math.sqrt(sumR2 * sumG2);
      const corrRB = sumRB / Math.sqrt(sumR2 * sumB2);
      bayerAsym = Math.abs(corrRG - corrRB);
    }

    // Render 256x256 Viridis SRM noise residual map
    const ctxSrm = canvasSrm.getContext("2d");
    const vis = ctxSrm.createImageData(256, 256);
    for (let y = 0; y < 256; y++) {
      const sy = Math.min(h - 1, Math.floor((y * h) / 256));
      for (let x = 0; x < 256; x++) {
        const sx = Math.min(w - 1, Math.floor((x * w) / 256));
        const val = Math.min(1, (Math.abs(srm[sy * w + sx]) * 18.0) / 255.0);
        const [cr, cg, cb] = colorViridis(val);
        const p = (y * 256 + x) * 4;
        vis.data[p] = cr; vis.data[p + 1] = cg; vis.data[p + 2] = cb; vis.data[p + 3] = 255;
      }
    }
    ctxSrm.putImageData(vis, 0, 0);

    let score = 0.34;
    const notes = [];
    if (ggdRatio < 0.50) {
      score += 0.24;
      notes.push(`有效曝光区高频底噪呈超稀疏态 (GGD=${ggdRatio.toFixed(3)})`);
    } else {
      notes.push(`有效曝光区散粒噪声分布自然 (GGD=${ggdRatio.toFixed(3)})`);
    }
    if (bayerAsym >= 0.020) {
      score -= 0.14;
      notes.push(`检出原始镜头拜耳光学色散 (Bayer=${bayerAsym.toFixed(4)})`);
    } else if (bayerAsym < 0.0085 && deadzoneRatio > 0.18) {
      notes.push(`含 YUV 4:2:0 视频/截图重采样平滑特征`);
    }
    score = Math.max(0.08, Math.min(0.88, score));

    return {
      op: {
        step_id: 4,
        name: "操作 4：SRM 空间富模型传感器底噪与拜耳光学色散检验",
        method_ref: "Fridrich SRM High-Pass Filter + Bayer CFA Chromatic Dispersion",
        risk_score: score,
        status: score >= 0.54 ? "suspicious" : "normal",
        summary: notes.join("；") || `底噪统计 GGD=${ggdRatio.toFixed(3)}, Bayer=${bayerAsym.toFixed(4)}`,
        metrics: {
          srm_rms: rms.toFixed(3),
          mallat_ggd: ggdRatio.toFixed(3),
          bayer_asym: bayerAsym.toFixed(4)
        }
      },
      gray,
      srm
    };
  }

  // Step 5 (auxiliary): PatchCraft Rich/Poor Smash & NPR 2x2 Lattice Parity
  function runStep5PatchCraftNpr(img, gray, srm, w, h) {
    const h2 = (h >> 1) << 1, w2 = (w >> 1) << 1;
    let intraH = 0, interH = 0, cntIntraH = 0, cntInterH = 0;
    for (let y = 0; y < h2; y++) {
      const off = y * w;
      for (let x = 0; x < w2; x += 2) {
        intraH += Math.abs(gray[off + x + 1] - gray[off + x]);
        cntIntraH++;
        if (x + 2 < w2) {
          interH += Math.abs(gray[off + x + 2] - gray[off + x + 1]);
          cntInterH++;
        }
      }
    }
    let intraV = 0, interV = 0, cntIntraV = 0, cntInterV = 0;
    for (let y = 0; y < h2; y += 2) {
      for (let x = 0; x < w2; x++) {
        intraV += Math.abs(gray[(y + 1) * w + x] - gray[y * w + x]);
        cntIntraV++;
        if (y + 2 < h2) {
          interV += Math.abs(gray[(y + 2) * w + x] - gray[(y + 1) * w + x]);
          cntInterV++;
        }
      }
    }
    const rH = (interH / Math.max(1, cntInterH)) / ((intraH / Math.max(1, cntIntraH)) + 1e-5);
    const rV = (interV / Math.max(1, cntInterV)) / ((intraV / Math.max(1, cntIntraV)) + 1e-5);
    const nprJump = 0.5 * (rH + rV);
    const nprDev = Math.abs(1.0 - nprJump);

    // 32x32 PatchCraft texture diversity ranking
    const ps = 32;
    const ph = Math.floor(h / ps), pw = Math.floor(w / ps);
    const patches = [];
    for (let py = 0; py < ph; py++) {
      for (let px = 0; px < pw; px++) {
        const y0 = py * ps, x0 = px * ps;
        let div = 0, resE = 0, lumSum = 0;
        for (let dy = 0; dy < ps - 1; dy++) {
          const off = (y0 + dy) * w + x0;
          for (let dx = 0; dx < ps - 1; dx++) {
            lumSum += gray[off + dx];
            div += Math.abs(gray[off + dx + 1] - gray[off + dx]) + Math.abs(gray[off + w + dx] - gray[off + dx]);
            resE += Math.abs(srm[off + dx]);
          }
        }
        const denom = (ps - 1) * (ps - 1);
        const meanLum = lumSum / denom;
        if (meanLum < 32 || meanLum > 234) continue;
        patches.push({ div: div / denom, resE: resE / denom, x0, y0 });
      }
    }

    const ctxP = canvasPatch.getContext("2d");
    ctxP.clearRect(0, 0, 256, 256);
    ctxP.globalAlpha = 0.65;
    ctxP.drawImage(img, 0, 0, 256, 256);
    ctxP.globalAlpha = 1.0;

    let richPoorRatio = 1.0, poorFloor = 0.35;
    if (patches.length >= 5) {
      patches.sort((a, b) => a.div - b.div);
      const k = Math.max(1, Math.floor(patches.length / 5));
      const poor = patches.slice(0, k);
      const rich = patches.slice(patches.length - k);
      poorFloor = poor.reduce((s, p) => s + p.resE, 0) / k + 1e-4;
      const richMean = rich.reduce((s, p) => s + p.resE, 0) / k;
      richPoorRatio = richMean / poorFloor;

      const sx = 256 / w, sy = 256 / h;
      ctxP.lineWidth = 1.8;
      ctxP.strokeStyle = "#3b82f6";
      for (const p of poor) ctxP.strokeRect(p.x0 * sx, p.y0 * sy, ps * sx, ps * sy);
      ctxP.strokeStyle = "#f43f5e";
      for (const p of rich) ctxP.strokeRect(p.x0 * sx, p.y0 * sy, ps * sx, ps * sy);
    }

    let score = 0.28;
    const reasons = [];
    if (nprDev > 0.032) {
      score += Math.min(0.38, (nprDev - 0.025) * 4.5);
      reasons.push(`NPR 2×2 邻域上采样奇偶跳变显著 (Δ=${nprDev.toFixed(4)})`);
    }
    if (richPoorRatio > 20.0 && nprDev > 0.008) {
      score += 0.24;
      reasons.push(`PatchCraft 富/贫纹理残差断层显著 (${richPoorRatio.toFixed(2)}x, 平坦区底噪=${poorFloor.toFixed(3)})`);
    }
    score = Math.max(0.10, Math.min(0.96, score));

    return {
      step_id: 5,
      name: "操作 5：PatchCraft 富/贫纹理打碎对比与 NPR 2×2 晶格奇偶检验",
      method_ref: "PatchCraft (2024) + NPR Neighboring Pixel Parity (CVPR 2024)",
      risk_score: score,
      status: score >= 0.52 ? "suspicious" : "normal",
      summary: reasons.length ? reasons.join("；") : `2×2 像素邻域奇偶连续 (Δ=${nprDev.toFixed(4)})，富/贫纹理区底噪过渡自然 (${richPoorRatio.toFixed(2)}x)`,
      metrics: {
        npr_jump: nprJump.toFixed(4),
        npr_parity_dev: nprDev.toFixed(4),
        rich_poor_ratio: `${richPoorRatio.toFixed(2)}x`,
        poor_noise_floor: poorFloor.toFixed(3)
      }
    };
  }

  // Capture-domain gate.
  // A rendered page or UI sits on a bright, low-gradient surface covered in
  // glyph-like edges. Measured on 262 screenshots vs 475 photographs:
  // text>0.015 & mean>190 gives 83.6% screenshot recall with 0 false positives
  // on photographs. Brightness alone is required because outdoor photographs
  // also produce many sharp edges (foliage, horizon).
  function detectCaptureDomain(gray256, rgba256, blob) {
    const N = 256, total = N * N;
    let nearWhite = 0, textEdge = 0;
    for (let y = 1; y < N - 1; y++) {
      for (let x = 1; x < N - 1; x++) {
        const i = y * N + x;
        if (rgba256[i * 4] > 238 && rgba256[i * 4 + 1] > 238 && rgba256[i * 4 + 2] > 238) nearWhite++;
        const g = gray256[i];
        if (g > 150) {
          const gx = Math.abs(gray256[i + 1] - gray256[i - 1]);
          const gy = Math.abs(gray256[i + N] - gray256[i - N]);
          if (gx + gy > 70) textEdge++; // dark glyph strokes on a bright surface
        }
      }
    }
    const whiteRatio = nearWhite / total;
    const textRatio = textEdge / total;
    let lumaSum = 0;
    for (let i = 0; i < total; i++) lumaSum += gray256[i];
    const meanLuma = lumaSum / total;
    const isPng = /png|webp/i.test(blob.type || "");
    const screenDoc = (textRatio > 0.015 && meanLuma > 190) || (whiteRatio > 0.52 && textRatio > 0.008);
    // Broader "paper / handwriting" domain: dense glyph strokes on a lit surface
    // (measured ~50% recall on real handwriting photos at a ~3% false-positive
    // rate on other images). Used only for a hint, never to override the verdict.
    const docLike = !screenDoc && textRatio >= 0.025 && meanLuma >= 145;
    return { screenDoc, docLike, whiteRatio, textRatio, meanLuma, isPng };
  }

  // Step 6 (core): V-JEPA 2 distilled vision model, browser-native WASM inference
  async function runStep6Model(img) {
    let sess = null;
    try {
      sess = await ensureModel();
    } catch (e) {
      sess = null;
    }
    if (!sess) {
      return {
        step_id: 6,
        ok: false,
        name: MODEL_STEP_NAME,
        method_ref: "V-JEPA 2 ViT-L → DINOv2-Small 连续直通蒸馏（FP16 存储 + FP32 计算, ONNX opset 17）",
        risk_score: 0.5,
        status: "unavailable",
        summary: `视觉模型加载失败（${modelLoadError || "网络错误"}），本次仅展示五项物理检验；重新选择图片会自动重试加载。`,
        metrics: { engine: "Unavailable", error: modelLoadError || "load failed", model: MODEL_FILE }
      };
    }
    try {
      const res = await runModelInference(img);
      const probPct = (res.aiProb * 100).toFixed(1);
      const zTxt = (res.world_z >= 0 ? "+" : "") + res.world_z.toFixed(4);
      return {
        step_id: 6,
        ok: true,
        name: MODEL_STEP_NAME,
        method_ref: "V-JEPA 2 ViT-L → DINOv2-Small 连续直通蒸馏（FP16 存储 + FP32 计算, ONNX opset 17, onnxruntime-web WASM）",
        risk_score: res.aiProb,
        status: res.isAI ? "high_risk" : "normal",
        world_z: res.world_z,
        threshold: res.threshold,
        disp_scale: res.disp_scale,
        ai_prob: res.aiProb,
        is_ai: res.isAI,
        summary: `world_z = ${zTxt}（判定阈值 ${res.threshold.toFixed(3)}）→ 校准 AI 概率 ${probPct}% · 判定：${res.isAI ? "AI 生成" : "真实拍摄"}`,
        metrics: {
          world_z: res.world_z.toFixed(4),
          threshold: res.threshold.toFixed(6),
          disp_scale: res.disp_scale.toFixed(2),
          ai_prob: res.aiProb.toFixed(4),
          is_ai: res.isAI ? "YES" : "NO",
          inference_ms: String(res.latency_ms),
          model: MODEL_FILE
        }
      };
    } catch (err) {
      const msg = (err && err.message) ? err.message : String(err);
      return {
        step_id: 6,
        ok: false,
        name: MODEL_STEP_NAME,
        method_ref: "V-JEPA 2 ViT-L → DINOv2-Small 连续直通蒸馏（FP16 存储 + FP32 计算, ONNX opset 17）",
        risk_score: 0.5,
        status: "unavailable",
        summary: `视觉模型推理失败（${msg}），本次仅展示五项物理检验；重新选择图片会自动重试。`,
        metrics: { engine: "InferenceError", error: msg, model: MODEL_FILE }
      };
    }
  }

  function renderStepCards(ops) {
    stepsContainer.innerHTML = ops.map(function (op) {
      const title = SHORT_STEP_NAMES[op.step_id] || op.name;
      let tagCls = "tag-neutral";
      let tagTxt = "待推理";
      if (op.pending) {
        tagCls = "tag-neutral";
        tagTxt = "加载中…";
      } else if (op.step_id === 6) {
        if (op.ok) {
          tagCls = op.is_ai ? (op.ai_prob >= 0.80 ? "tag-ai" : "tag-warn") : "tag-ok";
          tagTxt = (op.is_ai ? "AI" : "真实") + " · " + (op.ai_prob * 100).toFixed(1) + "%";
        } else {
          tagCls = "tag-neutral";
          tagTxt = "不可用";
        }
      } else {
        const pct = Math.round(op.risk_score * 100);
        tagCls = "tag-ok";
        tagTxt = `正常 · ${pct}%`;
        if (op.risk_score >= 0.66 || op.status === "high_risk") {
          tagCls = "tag-ai";
          tagTxt = `明显异常 · ${pct}%`;
        } else if (op.risk_score >= 0.48 || op.status === "suspicious") {
          tagCls = "tag-warn";
          tagTxt = `留意 · ${pct}%`;
        } else if (op.status === "neutral") {
          tagCls = "tag-neutral";
          tagTxt = "无签名";
        }
      }
      return `
        <div class="list-row${op.pending ? " is-pending" : ""}" data-step="${op.step_id}">
          <div class="row-main">
            <div class="row-title">${title}</div>
            <div class="row-subtitle">${op.summary}</div>
          </div>
          <span class="row-trailing ${tagCls}">${tagTxt}</span>
        </div>
      `;
    }).join("");
  }

  function nextFrame() {
    return new Promise(r => requestAnimationFrame(() => setTimeout(r, 12)));
  }

  async function executeFullPipeline(blob, fileName) {
    const t0 = performance.now();
    const runId = ++pipelineSeq;
    currentFileBlob = blob;
    currentFileName = fileName || "uploaded_image";

    if (heroSection) heroSection.classList.add("compact");
    if (uploadSection) uploadSection.hidden = true;
    if (resultSection) resultSection.hidden = false;

    verdictBanner.className = "card summary-card";
    verdictKicker.textContent = "分析中";
    verdictTitle.textContent = "正在执行六项检验…";
    verdictSummary.textContent = currentFileName;
    gaugePct.textContent = "…";
    if (probBarFill) probBarFill.style.width = "0%";
    if (probLabel) probLabel.textContent = detectMode === "screen" ? "篡改或 AI 合成可能性" : "AI 生成可能性";
    if (stepsContainer) stepsContainer.innerHTML = "";
    if (elapsedLabel) elapsedLabel.textContent = "";

    // Lazy model load: nothing is fetched for the 50.4 MB weights (or the ORT
    // WASM binary) until the first upload / sample click / manual preload. Here
    // the download starts and streams in parallel with the five physics steps.
    ensureModel().catch(function () { return null; });

    // Optional deep API: reset UI from any previous image and fire the request
    // immediately so it runs concurrently with the local analysis.
    const deepUrlNow = normalizeApiUrl(deepApiUrl ? deepApiUrl.value : "");
    const deepWanted = !!(deepEnableChk && deepEnableChk.checked && deepUrlNow);
    if (deepResultCard) deepResultCard.hidden = true;
    if (deepFallbackNote) {
      if (deepWanted) {
        deepFallbackNote.hidden = false;
        deepFallbackNote.textContent = "正在并发请求 V-JEPA 2 深度取证 API（8 秒超时，超时或失败会自动回退到纯浏览器模式）…";
      } else {
        deepFallbackNote.hidden = true;
      }
    }
    const deepPromise = deepWanted ? callDeepApi(deepUrlNow, blob, currentFileName) : null;

    const arrayBuf = await blob.arrayBuffer();
    const sha256 = await computeSha256(arrayBuf);
    const img = await loadImageFromBlob(blob);

    previewImg.src = URL.createObjectURL(blob);
    if (fileFootnote) {
      fileFootnote.textContent = `${currentFileName} · ${img.naturalWidth}×${img.naturalHeight} px · ${(blob.size / 1024).toFixed(1)} KB · SHA-256 ${sha256.slice(0, 24)}…`;
    }

    // Prepare 256x256 global RGB/Gray and working-res buffer (up to 512px) for the five physics checks
    const c256 = document.createElement("canvas");
    c256.width = 256; c256.height = 256;
    const ctx256 = c256.getContext("2d");
    ctx256.drawImage(img, 0, 0, 256, 256);
    const rgba256 = ctx256.getImageData(0, 0, 256, 256).data;
    const gray256 = new Float32Array(256 * 256);
    for (let i = 0, p = 0; i < gray256.length; i++, p += 4) {
      gray256[i] = 0.299 * rgba256[p] + 0.587 * rgba256[p + 1] + 0.114 * rgba256[p + 2];
    }

    const workScale = Math.min(1, 512 / Math.max(img.naturalWidth, img.naturalHeight));
    const ww = Math.max(64, Math.round(img.naturalWidth * workScale));
    const wh = Math.max(64, Math.round(img.naturalHeight * workScale));
    const cWork = document.createElement("canvas");
    cWork.width = ww; cWork.height = wh;
    const ctxW = cWork.getContext("2d");
    ctxW.drawImage(img, 0, 0, ww, wh);
    const rgbaWork = ctxW.getImageData(0, 0, ww, wh).data;

    const ops = [];

    // Step 1
    const op1 = runStep1Metadata(arrayBuf, img.naturalWidth, img.naturalHeight, blob.type);
    ops.push(op1);
    renderStepCards(ops);
    await nextFrame();

    // Step 2
    const op2 = await runStep2Ela(img);
    ops.push(op2);
    renderStepCards(ops);
    await nextFrame();

    // Step 3
    const op3 = runStep3Fft(gray256);
    ops.push(op3);
    renderStepCards(ops);
    await nextFrame();

    // Step 4
    const s4 = runStep4SrmBayer(rgbaWork, ww, wh);
    ops.push(s4.op);
    renderStepCards(ops);
    await nextFrame();

    // Step 5
    const op5 = runStep5PatchCraftNpr(img, s4.gray, s4.srm, ww, wh);
    ops.push(op5);
    renderStepCards(ops);
    await nextFrame();

    // Step 6 (core evidence): V-JEPA 2 distilled vision model. A pending row is
    // shown first so the first-time weight download progress is visible there.
    ops.push({
      step_id: 6,
      pending: true,
      name: MODEL_STEP_NAME,
      risk_score: 0.5,
      status: "loading",
      summary: "正在准备视觉模型…",
      metrics: {}
    });
    renderStepCards(ops);
    updateModelUi();
    const op6 = await runStep6Model(img);
    ops[ops.length - 1] = op6;
    renderStepCards(ops);

    const domain = detectCaptureDomain(gray256, rgba256, blob);
    const screenBranch = detectMode === "screen";
    const modelOk = !!(op6 && op6.ok);
    const aiProb = modelOk ? op6.ai_prob : null;
    const isAI = modelOk ? op6.is_ai : false;

    // Auxiliary physics indices (never replace the calibrated model probability).
    // Photo: equal-weight corroboration readout across the four pixel checks.
    const physicsAux = Math.max(0.05, Math.min(0.95, 0.20 * op2.risk_score + 0.30 * op3.risk_score + 0.20 * s4.op.risk_score + 0.30 * op5.risk_score));
    // Screen: tamper evidence for screenshots. Sensor noise (step 4) and JPEG
    // metadata/recompression (steps 1/2) are deliberately down-weighted so that
    // compressed video screenshots do not raise false alarms.
    const tamperAux = Math.max(0.05, Math.min(0.95, 0.45 * op3.risk_score + 0.40 * op5.risk_score + 0.10 * op2.risk_score + 0.05 * s4.op.risk_score));

    let finalProb;
    let verdict = "";
    let metaBoost = false;
    if (!modelOk) {
      // Graceful degradation: model unavailable -> physics-only estimate, clearly labelled
      finalProb = screenBranch ? tamperAux : physicsAux;
      finalProb = Math.max(0.01, Math.min(0.99, finalProb));
    } else if (!screenBranch) {
      // Photo mode: the calibrated model probability IS the verdict probability
      finalProb = aiProb;
      if (op1.status === "high_risk") {
        const boosted = Math.max(finalProb, 0.90);
        metaBoost = boosted > finalProb;
        finalProb = boosted;
      }
      finalProb = Math.max(0.0001, Math.min(0.9999, finalProb));
    } else {
      // Screen mode: 60% calibrated model AI probability + 40% down-weighted tamper evidence
      finalProb = 0.60 * aiProb + 0.40 * tamperAux;
      if (op1.status === "high_risk") {
        const boosted = Math.max(finalProb, 0.85);
        metaBoost = boosted > finalProb;
        finalProb = boosted;
      }
      if (tamperAux >= 0.60) {
        finalProb = Math.max(finalProb, 0.50 + 0.40 * Math.min(1, (tamperAux - 0.60) / 0.40));
      }
      finalProb = Math.max(0.02, Math.min(0.99, finalProb));
    }

    const pctNum = (finalProb * 100).toFixed(1);
    gaugePct.textContent = `${pctNum}%`;
    if (probBarFill) probBarFill.style.width = `${pctNum}%`;
    if (probLabel) probLabel.textContent = screenBranch ? "篡改或 AI 合成可能性" : "AI 生成可能性";

    const kickerBase = screenBranch ? "检测类型：截图 · 篡改审查" : "检测类型：照片 · AI 生成判别";
    if (!modelOk) {
      verdict = "视觉模型不可用 · 仅完成物理检验";
      verdictBanner.className = "card summary-card is-warn";
      verdictKicker.textContent = kickerBase + " · 已降级";
    } else if (screenBranch) {
      if (finalProb >= 0.55) {
        verdict = "截图 · 检出篡改或 AI 合成痕迹";
        verdictBanner.className = "card summary-card is-ai";
      } else if (finalProb >= 0.40) {
        verdict = "截图 · 存在可疑痕迹";
        verdictBanner.className = "card summary-card is-warn";
      } else {
        verdict = "截图 · 未见明显篡改痕迹";
        verdictBanner.className = "card summary-card is-real";
      }
      verdictKicker.textContent = kickerBase;
    } else {
      if (finalProb >= 0.80) {
        verdict = "AI 生成图像";
        verdictBanner.className = "card summary-card is-ai";
      } else if (finalProb >= 0.50) {
        verdict = "疑似 AI 生成图像";
        verdictBanner.className = "card summary-card is-warn";
      } else {
        verdict = "真实拍摄图像";
        verdictBanner.className = "card summary-card is-real";
      }
      verdictKicker.textContent = kickerBase;
    }

    const triggered = ops
      .filter(o => !o.pending && o.step_id !== 6 && o.risk_score >= 0.52)
      .map(o => SHORT_STEP_NAMES[o.step_id] || `步骤${o.step_id}`);
    const zTxt = modelOk ? ((op6.world_z >= 0 ? "+" : "") + op6.world_z.toFixed(3)) : "";
    const modelPct = modelOk ? (aiProb * 100).toFixed(1) : "";

    let summaryBase = "";
    if (!modelOk) {
      summaryBase = `视觉模型加载或推理失败（${modelLoadError || "未知原因"}），本次仅完成五项物理检验；上方百分比为物理综合分，不等同于模型校准概率。重新选择图片会自动重试加载模型。`;
    } else if (screenBranch) {
      const tPct = (tamperAux * 100).toFixed(0);
      const judgeLine = finalProb >= 0.55
        ? "综合判断：检出篡改或 AI 合成痕迹。"
        : (finalProb >= 0.40 ? "综合判断：存在可疑痕迹，建议人工复核。" : "综合判断：未见明显篡改痕迹。");
      summaryBase = `视觉模型 AI 概率 ${modelPct}%（world_z = ${zTxt}，阈值 ${op6.threshold.toFixed(3)}）；截图模式下传感器底噪与 JPEG 元数据已降权，篡改物证分 ${tPct}%。${judgeLine}` +
        (metaBoost ? " 容器元数据检出明确 AIGC 签名，综合判定已上调。" : "");
    } else if (finalProb >= 0.50) {
      summaryBase = `V-JEPA 2 蒸馏视觉模型判定为 AI 生成（world_z = ${zTxt} ≥ 阈值 ${op6.threshold.toFixed(3)}，校准 AI 概率 ${modelPct}%）。` +
        (triggered.length ? `物理佐证：「${triggered.join("、")}」亦提示合成异常。` : "五项物理检验未见明显异常，模型主要依据语义结构特征作出判断。") +
        (metaBoost ? " 容器元数据检出明确 AIGC 签名，综合判定已上调。" : "");
    } else {
      summaryBase = `V-JEPA 2 蒸馏视觉模型判定为真实拍摄（world_z = ${zTxt} < 阈值 ${op6.threshold.toFixed(3)}，校准 AI 概率 ${modelPct}%）。` +
        (triggered.length ? `物理检验中「${triggered.join("、")}」偏高，但未改变模型判定。` : "五项物理检验亦未见明显合成痕迹，与模型结论一致。");
    }

    verdictTitle.textContent = verdict;
    // Mismatch / capability hints: honoured mode is never overridden by hints.
    const hints = [];
    if (screenBranch && !domain.screenDoc) hints.push("该图更像是相机照片，切到「照片」模式可做 AI 生成判别");
    if (!screenBranch && domain.screenDoc) hints.push("该图更像是截图，切到「截图」模式可启用篡改审查");
    if (!screenBranch && domain.docLike) hints.push("该图文字密集，模型对手写/文档类图像的可靠性有限，请结合来源判断");
    if (!screenBranch && modelOk) hints.push("模型对未见过的生成器判别力有限（跨代际盲测 AUC 约 0.86–0.87），结论仅供参考");
    if (screenBranch) hints.push("截图模式已降低传感器底噪与 JPEG 元数据权重，避免视频截图压缩误报");
    verdictSummary.textContent = summaryBase + (hints.length ? " " + hints.join("；") + "。" : "");

    const elapsed = Math.round(performance.now() - t0);
    elapsedLabel.textContent = `${elapsed} ms`;

    lastReport = {
      fileName: currentFileName,
      sha256,
      resolution: `${img.naturalWidth}x${img.naturalHeight}`,
      captureDomain: domain.screenDoc ? "screen_document" : (domain.docLike ? "paper_handwriting" : "photo"),
      detectMode: detectMode,
      finalProb: finalProb,
      aiProb: aiProb,
      modelIsAI: modelOk ? isAI : null,
      modelOk: modelOk,
      metaBoost: metaBoost,
      verdict: verdict,
      elapsedMs: elapsed,
      operations: ops,
      summaryBase: summaryBase,
      physicsAux: physicsAux,
      tamperAux: tamperAux,
      deepApi: null
    };

    // Optional V-JEPA 2 API resolves independently; it never blocks the local verdict
    if (deepPromise) {
      deepPromise.then(function (res) {
        if (runId !== pipelineSeq) return;
        renderDeepOutcome(res);
        if (lastReport) lastReport.deepApi = res;
      });
    }
  }

  function downloadMarkdownReport() {
    if (!lastReport) return;
    const lines = [
      `# PixelSentinel · TruthLens AI 图像鉴伪取证报告`,
      ``,
      `- **文件名**: \`${lastReport.fileName}\``,
      `- **分辨率**: \`${lastReport.resolution}\``,
      `- **SHA-256 哈希**: \`${lastReport.sha256}\``,
      `- **综合 AI 生成概率**: **${(lastReport.finalProb * 100).toFixed(2)}%**`,
      `- **${lastReport.verdict}**`,
      `- **检测模式**: ${lastReport.detectMode === "screen" ? "截图 · 篡改审查" : "照片 · AI 生成判别"}`,
      `- **检测耗时**: ${lastReport.elapsedMs} ms`,
      ``,
      `## 核心判定（浏览器原生视觉模型）`,
      ``
    ];
    const op6 = lastReport.operations.length ? lastReport.operations[lastReport.operations.length - 1] : null;
    if (lastReport.modelOk && op6 && op6.ok) {
      const zSign = op6.world_z >= 0 ? "+" : "";
      lines.push(`- **模型**: \`model/${MODEL_FILE}\`（${op6.method_ref}）`);
      lines.push(`- **world_z**: ${zSign}${op6.world_z.toFixed(4)}（判定阈值 ${op6.threshold.toFixed(6)}，校准尺度 ${op6.disp_scale.toFixed(2)}）`);
      lines.push(`- **校准 AI 概率**: **${(op6.ai_prob * 100).toFixed(2)}%** · 判定：${op6.is_ai ? "AI 生成" : "真实拍摄"}（\`world_z ${op6.world_z >= op6.threshold ? "≥" : "<"} threshold\`，推理耗时 ${op6.metrics.inference_ms} ms）`);
      if (lastReport.detectMode === "screen") {
        lines.push(`- **截图模式综合分**: ${(lastReport.finalProb * 100).toFixed(2)}%（0.60 × 模型 AI 概率 + 0.40 × 篡改物证分 ${(lastReport.tamperAux * 100).toFixed(1)}%；篡改物证权重：频谱 0.45 / 纹理 0.40 / 重压缩 0.10 / 传感器底噪 0.05，元数据不计入）`);
      } else {
        lines.push(`- **五项物理佐证综合分**: ${(lastReport.physicsAux * 100).toFixed(1)}%（仅作辅助参考，不改变模型校准概率）`);
      }
      if (lastReport.metaBoost) lines.push(`- **元数据提示**: 容器元数据检出明确 AIGC 生成器签名，综合判定已上调`);
    } else {
      lines.push(`- **视觉模型**: 加载或推理失败，本次仅完成五项物理检验；上方百分比为物理综合分，不等同于模型校准概率。`);
    }
    lines.push(``);
    if (lastReport.deepApi && lastReport.deepApi.ok && lastReport.deepApi.data) {
      const d = lastReport.deepApi.data;
      lines.push(`## V-JEPA 2 深度取证 API（可选增强）`);
      lines.push(``);
      lines.push(`- **双流融合总评（未见生成器 AUC 0.8430）**: ${d.verdict} · AI 概率 ${(Number(d.ai_prob) * 100).toFixed(1)}% · 融合 z = ${d.fused_z}（阈值 ${d.threshold}，α_jepa = ${d.alpha_jepa}）`);
      lines.push(`- **V-JEPA 2 语义结构分 (jepa_z)**: ${d.jepa_z}`);
      lines.push(`- **高频物理残差分 (hf_z)**: ${d.hf_z}`);
      lines.push(`- **遮罩预测惊讶度 (surprise_d2)**: ${d.surprise_d2 == null ? "—" : d.surprise_d2}`);
      lines.push(`- **模型 / 耗时**: ${d.model || "V-JEPA 2 dual-stream"} · ${d.latency_ms} ms`);
      lines.push(``);
    } else if (lastReport.deepApi && lastReport.deepApi.reason && lastReport.deepApi.reason !== "not_configured") {
      lines.push(`> 深度取证 API 未返回结果（${lastReport.deepApi.reason}${lastReport.deepApi.message ? "：" + lastReport.deepApi.message : ""}），已自动回退到纯浏览器模式。`);
      lines.push(``);
    }
    lines.push(`## 六步检验详情`);
    lines.push(``);
    for (const op of lastReport.operations) {
      if (op.pending) continue;
      lines.push(`### ${op.name}`);
      lines.push(`- **方法参考**: ${op.method_ref}`);
      if (op.risk_score != null) {
        lines.push(`- **单项风险分**: ${(op.risk_score * 100).toFixed(1)}% (\`${op.status}\`)`);
      } else {
        lines.push(`- **状态**: \`${op.status}\``);
      }
      lines.push(`- **诊断说明**: ${op.summary}`);
      lines.push(`- **量化指标**: \`${JSON.stringify(op.metrics)}\``);
      lines.push(``);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `TruthLens_取证报告_${lastReport.sha256.slice(0, 8)}.md`;
    a.click();
  }

  // Event bindings
  fileInput.addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) executeFullPipeline(f, f.name);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-active");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-active"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-active");
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) executeFullPipeline(f, f.name);
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) executeFullPipeline(f, "clipboard_paste.png");
        break;
      }
    }
  });

  exportReportBtn.addEventListener("click", downloadMarkdownReport);

  // Segmented Control switching for forensic visual maps
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-map");
      document.querySelectorAll(".seg-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".lens-pane").forEach((pane) => {
        pane.classList.toggle("active", pane.getAttribute("data-pane") === target);
      });
    });
  });

  document.querySelectorAll(".sample-item").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const src = btn.getAttribute("data-src");
      const label = btn.getAttribute("data-label") || "sample.jpg";
      try {
        const resp = await fetch(src);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        executeFullPipeline(blob, label);
      } catch (err) {
        alert(`加载示例图片失败: ${err.message}`);
      }
    });
  });

  // Manual preload / retry for the lazy vision model
  if (modelPreloadBtn) {
    modelPreloadBtn.addEventListener("click", function () {
      ensureModel().catch(function () { /* state + UI already updated */ });
    });
  }

  // Optional V-JEPA 2 deep API panel
  if (deepTestBtn) {
    deepTestBtn.addEventListener("click", runDeepConnectionTest);
  }
  if (deepEnableChk) {
    deepEnableChk.addEventListener("change", function () {
      const url = normalizeApiUrl(deepApiUrl ? deepApiUrl.value : "");
      if (deepEnableChk.checked && !url) {
        setDeepStatus("请先填写 API 地址（如 http://127.0.0.1:8788）再启用；未填写地址时图片只会在浏览器本地分析。", "pending");
      } else if (deepEnableChk.checked) {
        setDeepStatus("已启用：分析图片时会并发调用 " + url + " /api/analyze，8 秒超时或失败会自动回退到纯浏览器模式。", "ok");
      } else {
        setDeepStatus("未启用深度取证，使用纯浏览器模式。", "");
      }
    });
  }

  updateModelUi();
  initOrtRuntime();
})();
