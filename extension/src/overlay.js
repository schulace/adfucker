// brandmask overlay: masks brand logos in one <video> of the page with the run2 engine
// (crates/web Engine: segmenter, tracks, classifier, policy, hulls, flow lock and GPU masker,
// compiled to wasm, on WebGPU). Shared by the extension's injected script (content.js) and
// the local test pages (test/).
//
// Rendering (extension/DESIGN.md §3.2): the whole processed frame (the analysed frame with its
// logos filled) is drawn on a WebGPU canvas exactly over the video's picture. The canvas is the
// video's next sibling, in the video's parent, with the video's z-index and
// pointer-events: none, so whatever the site stacks above the video (controls, captions, ad
// UI) stays above the canvas, and it moves into fullscreen with the video's container.
//
// Frames (§3.5): requestVideoFrameCallback; every presented frame is processed. One arriving
// while the previous one is in flight is held (a VideoFrame of it, the latest only) and
// processed as soon as that one is done, so a slow full frame followed by a quick flow-only
// one keeps up with the video; a frame replaced in the slot before its turn is dropped, so
// the lag never grows past one frame. On pause and seek the current frame is processed once.
// The frame-time controller in the engine adjusts the classifier budget to the target.
//
// No WebGPU, no `subgroups`, DRM (EME) or cross-origin (tainted) video: nothing is drawn and
// the status says why. There is no CPU path.

const TAG = '[brandmask]';
const now = () => performance.now();

/// Status values (the popup shows them).
export const STATUS = {
  off: 'off',
  loading: 'loading',
  masking: 'masking',
  paused: 'paused',
  noVideo: 'no-video',
  drm: 'skipped-drm',
  crossOrigin: 'skipped-cross-origin',
  noWebgpu: 'no-webgpu',
  error: 'error',
};

/// The extension's default settings (chrome.storage.sync keys; options page).
export const DEFAULT_SETTINGS = {
  allow: [], // brand slugs left unmasked
  unknown: true, // mask unknown branding
  fill: 'blur', // blur | pixelate | solid
  frameTargetMs: 16, // frame-time target (8-33)
  debug: false, // boxes, brand names, frame time
};

/// brandmask_policy::Profile (JSON) for the settings: every brand and unknown branding masked
/// by default; allowed brands are rules. Unknown branding has no brand, so no rule matches it
/// and it gets the default: with it off, the default is allow and a last rule masks every
/// named brand.
export function profileFor(s) {
  const fill =
    s.fill === 'pixelate' ? { mode: 'pixelate', block_frac: 0.2 } : s.fill === 'solid' ? { mode: 'solid', rgb: [0, 0, 0] } : { mode: 'blur_mean', radius_frac: 0.25, noise: 6.0 };
  const rule = (s.allow || []).map((brand) => ({ action: 'allow', brand }));
  if (s.unknown === false) rule.push({ action: 'mask', brand: '*' });
  return { name: 'extension', default: s.unknown === false ? 'allow' : 'mask', fill, rule };
}

/// The rectangle (px, relative to the element's border box) of the video's picture inside its
/// box (object-fit; object-position centred).
function pictureRect(video) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const cs = getComputedStyle(video);
  const bl = parseFloat(cs.borderLeftWidth) + parseFloat(cs.paddingLeft);
  const bt = parseFloat(cs.borderTopWidth) + parseFloat(cs.paddingTop);
  const br = parseFloat(cs.borderRightWidth) + parseFloat(cs.paddingRight);
  const bb = parseFloat(cs.borderBottomWidth) + parseFloat(cs.paddingBottom);
  const cw = Math.max(0, video.offsetWidth - bl - br);
  const ch = Math.max(0, video.offsetHeight - bt - bb);
  let sx;
  let sy;
  switch (cs.objectFit) {
    case 'fill':
      sx = cw / vw;
      sy = ch / vh;
      break;
    case 'cover':
      sx = sy = Math.max(cw / vw, ch / vh);
      break;
    case 'none':
      sx = sy = 1;
      break;
    case 'scale-down':
      sx = sy = Math.min(1, cw / vw, ch / vh);
      break;
    default: // contain (the <video> default)
      sx = sy = Math.min(cw / vw, ch / vh);
  }
  const w = vw * sx;
  const h = vh * sy;
  // Cover crops the picture to the content box: the canvas is clipped like the video.
  const x = bl + (cw - w) / 2;
  const y = bt + (ch - h) / 2;
  return { x, y, w, h, clip: { x: bl, y: bt, w: cw, h: ch } };
}

/// The largest playing, visible video of the document (or the largest visible one).
export function pickVideo(doc = document) {
  let best = null;
  let bestScore = 0;
  for (const v of doc.querySelectorAll('video')) {
    const r = v.getBoundingClientRect();
    const vis = Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0)) * Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0));
    if (vis < 160 * 90 || getComputedStyle(v).visibility === 'hidden') continue;
    const score = vis * (v.paused ? 1 : 4) * (v.readyState >= 2 ? 2 : 1);
    if (score > bestScore) {
      best = v;
      bestScore = score;
    }
  }
  return best;
}

/// Whether this browser and GPU can run the engine: WebGPU with `subgroups` (Burn's matmul
/// emits subgroup kernels, see extension/README.md). Returns null when fine, else the reason.
export async function unsupportedReason() {
  if (!navigator.gpu) return 'This browser has no WebGPU. Use a current Chrome (134 or later).';
  let adapter = null;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch (_) {
    adapter = null;
  }
  if (!adapter) return 'WebGPU has no GPU adapter here (GPU blocklisted or disabled). Use a current Chrome on a supported GPU.';
  if (!adapter.features.has('subgroups')) return 'This GPU or browser lacks WebGPU subgroups. Use a current Chrome (134 or later) on a supported GPU.';
  return null;
}

/// Fetches the wasm module and the model files and creates the engine.
async function loadEngine(baseUrl, log) {
  const t0 = now();
  const mod = await import(baseUrl + 'pkg/brandmask_web.js');
  await mod.default({ module_or_path: baseUrl + 'pkg/brandmask_web_bg.wasm' });
  const get = async (path, text) => {
    const r = await fetch(baseUrl + 'models/' + path);
    if (!r.ok) throw new Error(`models/${path}: HTTP ${r.status}`);
    return text ? r.text() : new Uint8Array(await r.arrayBuffer());
  };
  const [segSt, segJson, arch, student, headJson, head, config] = await Promise.all([
    get('segmenter.safetensors'),
    get('segmenter.json', true),
    get('classifier/student_arch.json', true),
    get('classifier/student.safetensors'),
    get('classifier/head.json', true),
    get('classifier/head.safetensors'),
    get('config.json', true),
  ]);
  const t1 = now();
  const engine = await mod.Engine.create(segSt, segJson, arch, student, headJson, head, config);
  log(`engine ready on ${engine.describe()}: wasm + models ${(t1 - t0).toFixed(0)} ms, device + weights + warm-up ${(now() - t1).toFixed(0)} ms; convolutions ${engine.convChoice()}`);
  return engine;
}

/// Masks one video at a time in this document. `opts.baseUrl`: the extension root (with a
/// trailing slash) holding pkg/ and models/.
export class Masker {
  constructor(opts) {
    this.opts = { baseUrl: '', settings: { ...DEFAULT_SETTINGS }, onStatus: () => {}, ...opts };
    this.settings = { ...DEFAULT_SETTINGS, ...this.opts.settings };
    this.state = STATUS.off;
    this.detail = '';
    this.engine = null;
    this.video = null;
    this.canvas = null;
    this.debugCanvas = null;
    this.busy = false;
    this.held = null;
    this.rvfc = null; // the pending requestVideoFrameCallback id (at most one)
    this.alive = false;
    this.stats = { frames: 0, dropped: 0, flowOnly: 0, sumMs: 0, lastMs: NaN, budget: 0, ema: NaN, maxMs: 0, alternating: false, masked: 0 };
    this.records = [];
    this.onFrame = this.onFrame.bind(this);
    this.onEvent = this.onEvent.bind(this);
    this.onLayout = () => this.layout();
  }

  log(...a) {
    console.info(TAG, ...a);
  }

  setStatus(state, detail = '') {
    if (state === this.state && detail === this.detail) return;
    this.state = state;
    this.detail = detail;
    // The state on <html data-brandmask> for tests; removed when off (the page is as before).
    if (state === STATUS.off) delete document.documentElement.dataset.brandmask;
    else document.documentElement.dataset.brandmask = state;
    this.opts.onStatus(this.status());
  }

  status() {
    const s = this.stats;
    return {
      state: this.state,
      detail: this.detail,
      frames: s.frames,
      dropped: s.dropped,
      flowOnly: s.flowOnly,
      lastMs: s.lastMs,
      meanMs: s.frames ? s.sumMs / s.frames : NaN,
      maxMs: s.maxMs,
      emaMs: s.ema,
      budget: s.budget,
      alternating: s.alternating,
      masked: s.masked,
      adapter: this.engine ? this.engine.describe() : '',
      // Busy time per stage so far (ms totals and calls; the engine's StageTimer).
      stages: this.engine && s.frames ? JSON.parse(this.engine.stages()) : null,
    };
  }

  /// Turns masking on: checks WebGPU, loads the engine, picks the video, starts the frame loop.
  async start() {
    if (this.alive) return this.status();
    this.alive = true;
    this.setStatus(STATUS.loading);
    const why = await unsupportedReason();
    if (why) {
      this.alive = false;
      this.setStatus(STATUS.noWebgpu, why);
      return this.status();
    }
    try {
      if (!this.engine) this.engine = await loadEngine(this.opts.baseUrl, (m) => this.log(m));
      this.applySettings(this.settings);
    } catch (e) {
      this.alive = false;
      console.warn(TAG, 'engine failed to load:', e);
      this.setStatus(STATUS.error, String(e && e.message ? e.message : e));
      return this.status();
    }
    if (!this.alive) return this.status(); // stopped while loading
    this.watch = setInterval(() => this.rescan(), 1000);
    document.addEventListener('fullscreenchange', this.onLayout);
    window.addEventListener('resize', this.onLayout);
    this.rescan();
    return this.status();
  }

  /// Turns masking off: removes the canvases and frees the GPU device; the page is as before.
  stop() {
    this.alive = false;
    clearInterval(this.watch);
    document.removeEventListener('fullscreenchange', this.onLayout);
    window.removeEventListener('resize', this.onLayout);
    this.detach();
    if (this.engine) {
      const e = this.engine;
      this.engine = null;
      const free = () => {
        try {
          e.destroy();
          e.free();
        } catch (_) {}
      };
      // A frame in flight finishes first (its awaits hold the engine).
      if (this.busy) setTimeout(free, 200);
      else free();
    }
    this.setStatus(STATUS.off);
    return this.status();
  }

  applySettings(s) {
    this.settings = { ...DEFAULT_SETTINGS, ...s };
    if (!this.engine) return;
    this.engine.setProfile(JSON.stringify(profileFor(this.settings)));
    this.engine.setFrameTarget(Number(this.settings.frameTargetMs) || 16);
    if (this.debugCanvas && !this.settings.debug) this.debugCanvas.getContext('2d').clearRect(0, 0, this.debugCanvas.width, this.debugCanvas.height);
  }

  /// Keeps masking the right video: the same one while it is connected and shown, else the
  /// largest playing one (YouTube swaps sources in one element; other sites replace it).
  rescan() {
    if (!this.alive) return;
    const cur = this.video;
    if (cur && cur.isConnected && cur.getBoundingClientRect().width >= 160) {
      this.checkSource();
      // Sites move the video without resizing it (no ResizeObserver call): re-lay out the
      // canvas here too, for paused videos (playing ones are laid out every frame).
      if (this.canvas && this.canvas.style.display === 'block') this.layout();
      return;
    }
    const v = pickVideo();
    if (!v) {
      this.detach();
      this.setStatus(STATUS.noVideo);
      return;
    }
    this.attach(v);
  }

  attach(v) {
    this.detach();
    this.video = v;
    this.src = null;
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('data-brandmask', 'frame');
    this.debugCanvas = document.createElement('canvas');
    this.debugCanvas.setAttribute('data-brandmask', 'debug');
    for (const c of [this.canvas, this.debugCanvas]) {
      Object.assign(c.style, { position: 'absolute', pointerEvents: 'none', display: 'none', margin: '0', padding: '0', border: '0' });
    }
    v.after(this.canvas, this.debugCanvas);
    this.engine.attachCanvas(this.canvas);
    this.ro = new ResizeObserver(this.onLayout);
    this.ro.observe(v);
    for (const ev of ['seeked', 'pause', 'emptied', 'loadeddata', 'play']) v.addEventListener(ev, this.onEvent);
    this.engine.reset();
    this.checkSource();
    this.layout();
    this.armFrame();
    if (v.paused) this.processNow();
  }

  detach() {
    this.dropHeld();
    const v = this.video;
    if (v) {
      for (const ev of ['seeked', 'pause', 'emptied', 'loadeddata', 'play']) v.removeEventListener(ev, this.onEvent);
      if (this.rvfc !== null) v.cancelVideoFrameCallback(this.rvfc);
    }
    this.rvfc = null;
    if (this.ro) this.ro.disconnect();
    this.ro = null;
    if (this.canvas) this.canvas.remove();
    if (this.debugCanvas) this.debugCanvas.remove();
    this.canvas = this.debugCanvas = null;
    this.video = null;
  }

  /// DRM and cross-origin checks, once per source. A tainted copy would throw inside the
  /// engine's GPU copy (aborting the module), so it is probed with a 1x1 getImageData first.
  checkSource() {
    const v = this.video;
    if (!v || v.currentSrc === this.src) return;
    if (v.readyState < 2) return;
    this.src = v.currentSrc;
    this.engine.reset();
    this.blocked = null;
    if (v.mediaKeys) {
      this.blocked = STATUS.drm;
    } else {
      try {
        const c = new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true });
        c.drawImage(v, 0, 0, 1, 1);
        c.getImageData(0, 0, 1, 1);
      } catch (e) {
        if (e.name !== 'SecurityError') throw e;
        this.blocked = STATUS.crossOrigin;
      }
    }
    if (this.blocked) {
      this.hide();
      this.setStatus(this.blocked, this.blocked === STATUS.drm ? 'protected video can’t be masked' : 'cross-origin video: the page does not allow reading its pixels');
    }
  }

  onEvent(e) {
    if (e.type === 'emptied' || e.type === 'loadeddata') {
      this.src = null;
      this.checkSource();
    }
    if (e.type === 'seeked' || e.type === 'pause') {
      if (e.type === 'seeked') this.engine && this.engine.reset();
      this.processNow();
    }
    if (e.type === 'play') this.armFrame();
  }

  /// Requests the next frame callback unless one is pending: a pending callback survives a
  /// pause, so re-arming on every 'play' (YouTube fires several around an ad switch) would
  /// run two loops and process every frame twice.
  armFrame() {
    if (this.alive && this.video && this.rvfc === null) this.rvfc = this.video.requestVideoFrameCallback(this.onFrame);
  }

  onFrame() {
    this.rvfc = null;
    const v = this.video;
    if (!this.alive || !v) return;
    this.armFrame();
    if (this.busy) {
      this.hold(v);
      return;
    }
    this.process();
  }

  /// Holds the frame `v` shows (one slot, the latest wins) for after the frame in flight.
  hold(v) {
    this.dropHeld();
    let f = null;
    if (!this.blocked) {
      try {
        f = new VideoFrame(v);
      } catch (_) {
        f = null;
      }
    }
    if (f) this.held = f;
    else this.stats.dropped++;
  }

  /// Drops the held frame, if any.
  dropHeld() {
    if (this.held) {
      this.held.close();
      this.held = null;
      this.stats.dropped++;
    }
  }

  processNow() {
    if (this.busy) {
      this.pendingNow = true;
      return;
    }
    this.process();
  }

  hide() {
    if (this.canvas) this.canvas.style.display = 'none';
    if (this.debugCanvas) this.debugCanvas.style.display = 'none';
  }

  /// Canvases over the video's picture, in the video's stacking position.
  layout() {
    const v = this.video;
    const c = this.canvas;
    if (!v || !c) return false;
    if (v.videoWidth === 0 || v.readyState < 2) {
      // No frame (source switching): nothing stale on screen.
      this.hide();
      return false;
    }
    if (document.fullscreenElement === v) {
      // The <video> element itself is fullscreen: nothing can be drawn over it.
      this.hide();
      return false;
    }
    if (c.previousElementSibling !== v && c.previousElementSibling !== null) v.after(c, this.debugCanvas);
    const cs = getComputedStyle(v);
    const pic = pictureRect(v);
    const cl = pic.clip;
    // The visible part of the picture (object-fit: cover crops it).
    const x0 = Math.max(pic.x, cl.x);
    const y0 = Math.max(pic.y, cl.y);
    const x1 = Math.min(pic.x + pic.w, cl.x + cl.w);
    const y1 = Math.min(pic.y + pic.h, cl.y + cl.h);
    if (x1 - x0 < 1 || y1 - y0 < 1) {
      this.hide();
      return false;
    }
    const left = v.offsetLeft + pic.x;
    const top = v.offsetTop + pic.y;
    const z = cs.zIndex === 'auto' ? 'auto' : cs.zIndex;
    const clipPath = `inset(${y0 - pic.y}px ${pic.x + pic.w - x1}px ${pic.y + pic.h - y1}px ${x0 - pic.x}px)`;
    for (const k of [c, this.debugCanvas]) {
      Object.assign(k.style, { left: `${left}px`, top: `${top}px`, width: `${pic.w}px`, height: `${pic.h}px`, zIndex: z, clipPath, transform: cs.transform === 'none' ? '' : cs.transform });
    }
    return true;
  }

  /// Processes `frame` (a held VideoFrame, closed here) or else the frame the video shows.
  async process(frame = null) {
    const v = this.video;
    const eng = this.engine;
    if (!v || !eng || this.blocked || v.readyState < 2 || v.videoWidth === 0) {
      if (frame) frame.close();
      return;
    }
    this.checkSource();
    if (this.blocked) {
      if (frame) frame.close();
      return;
    }
    this.busy = true;
    const t0 = now();
    try {
      const w = frame ? frame.displayWidth : v.videoWidth;
      const h = frame ? frame.displayHeight : v.videoHeight;
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = this.debugCanvas.width = w;
        this.canvas.height = this.debugCanvas.height = h;
      }
      const f = await eng.process(frame || v);
      if (!this.alive || this.engine !== eng) return;
      const ms = now() - t0;
      eng.frameDone(ms);
      const s = this.stats;
      s.frames++;
      s.sumMs += ms;
      s.lastMs = ms;
      s.maxMs = Math.max(s.maxMs, ms);
      s.budget = f.budget;
      s.ema = f.ema_ms;
      s.alternating = f.alternating;
      s.masked = f.masked;
      if (f.flow_only) s.flowOnly++;
      this.lastFrame = { w: f.width, h: f.height, records: f.records, flowOnly: f.flow_only };
      if (this.opts.keepRecords) this.records.push(f.records);
      f.free();
      if (this.layout()) {
        this.canvas.style.display = 'block';
        this.drawDebug();
      }
      // Status for tests and debugging (the page can read it; it holds no page data).
      if (s.frames % 15 === 1) this.canvas.dataset.stats = JSON.stringify(this.status());
      this.setStatus(v.paused ? STATUS.paused : STATUS.masking);
    } catch (e) {
      console.warn(TAG, 'frame failed:', e);
      this.setStatus(STATUS.error, String(e && e.message ? e.message : e));
    } finally {
      if (frame) frame.close();
      this.busy = false;
    }
    if (this.pendingNow) {
      this.pendingNow = false;
      this.dropHeld();
      this.process();
    } else if (this.held && this.alive) {
      const f = this.held;
      this.held = null;
      this.process(f);
    }
  }

  drawDebug() {
    const c = this.debugCanvas;
    if (!c || !this.settings.debug) {
      if (c) c.style.display = 'none';
      return;
    }
    c.style.display = 'block';
    const g = c.getContext('2d');
    g.clearRect(0, 0, c.width, c.height);
    const recs = JSON.parse(this.lastFrame.records);
    const px = Math.max(1, c.width / 640);
    g.lineWidth = 2 * px;
    g.font = `${Math.round(13 * px)}px sans-serif`;
    for (const r of recs) {
      if (!r.bbox && !r.geometry) continue;
      const b = r.bbox || null;
      if (!b) continue;
      g.strokeStyle = r.action === 'mask' ? '#ff3b6b' : '#3bd1ff';
      g.fillStyle = g.strokeStyle;
      g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
      g.fillText(`${r.brand} ${r.source}`, b[0], Math.max(b[1] - 4 * px, 14 * px));
    }
    const s = this.status();
    const text = `${s.lastMs.toFixed(1)} ms (mean ${s.meanMs.toFixed(1)}) budget ${s.budget}${s.alternating ? ' alt' : ''} dropped ${s.dropped}`;
    g.fillStyle = 'rgba(0,0,0,0.6)';
    g.fillRect(0, 0, g.measureText(text).width + 12 * px, 20 * px);
    g.fillStyle = '#fff';
    g.fillText(text, 6 * px, 15 * px);
  }
}
