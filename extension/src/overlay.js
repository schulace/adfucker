// brandmask overlay: finds <video> elements, runs the stage-1 segmenter (crates/web, wasm on
// WebGPU) on their frames and draws the kept segments on a canvas laid over each video's
// displayed picture. Shared by the extension's content script (content.js) and the local test
// page (test/index.html).
//
// Per frame (requestVideoFrameCallback, else requestAnimationFrame): the video's current frame
// is copied on the GPU into the segmenter's device (Segmenter.runImage: WebGPU
// copyExternalImageToTexture, no CPU copy of the pixels) and segmented (net + read-back +
// segments, all in wasm), and the mask is drawn. Fallback (zeroCopy off, or no runImage): the
// frame is drawn at 640 x (640 * h / w) on a canvas, read with getImageData and uploaded. At most `maxInFlight` frames are in flight at a
// time, across all videos (2: frame N+1's net runs on the GPU while frame N is read back and
// post-processed); frames arriving meanwhile are skipped, never queued.

const TAG = '[brandmask]';
const NET_W = 640;
const NET_MAX_H = 384;

const DEFAULTS = {
  pkgUrl: null, // URL of the wasm-bindgen output directory (with trailing slash)
  zeroCopy: true, // capture frames on the GPU (runImage); false: drawImage + getImageData
  captureWidth: NET_W, // getImageData path: frame width handed to the segmenter (the GPU area-downscales to 640)
  color: [255, 0, 200], // mask colour
  alpha: 0.6, // mask opacity (1 = fully masked)
  boxes: true, // outline kept segments with their peak probability
  logEvery: 60, // log mean timings every N processed frames
  maxInFlight: 2, // frames segmented concurrently (1 = lowest latency, 2 = pipelined throughput)
  minVideoWidth: 160, // smaller (displayed) videos are ignored
};

const once = new Set();
function logOnce(key, ...args) {
  if (once.has(key)) return;
  once.add(key);
  console.warn(TAG, ...args);
}

const now = () => performance.now();

/// The rectangle (viewport px) of the video's picture inside its element box (object-fit,
/// object-position centred).
function contentRect(video, box) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const cs = getComputedStyle(video);
  const bl = parseFloat(cs.borderLeftWidth) + parseFloat(cs.paddingLeft);
  const bt = parseFloat(cs.borderTopWidth) + parseFloat(cs.paddingTop);
  const br = parseFloat(cs.borderRightWidth) + parseFloat(cs.paddingRight);
  const bb = parseFloat(cs.borderBottomWidth) + parseFloat(cs.paddingBottom);
  const cx = box.left + bl;
  const cy = box.top + bt;
  const cw = Math.max(0, box.width - bl - br);
  const ch = Math.max(0, box.height - bt - bb);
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
  return { x: cx + (cw - w) / 2, y: cy + (ch - h) / 2, w, h, clip: { x: cx, y: cy, w: cw, h: ch } };
}

class Stats {
  constructor() {
    this.reset();
  }
  reset() {
    this.n = 0;
    this.skipped = 0;
    this.sum = { capture: 0, upload: 0, gpu: 0, net: 0, read: 0, post: 0, draw: 0, total: 0 };
    this.max = { total: 0 };
    this.t0 = now();
  }
  add(t) {
    this.n++;
    for (const k in this.sum) if (Number.isFinite(t[k])) this.sum[k] += t[k];
    this.max.total = Math.max(this.max.total, t.total);
  }
  line() {
    const m = (k) => (this.sum[k] / this.n).toFixed(1);
    const fps = (this.n / ((now() - this.t0) / 1000)).toFixed(1);
    return `${this.n} frames (${this.skipped} skipped, ${fps} fps segmented): mean ms capture ${m('capture')}, upload ${m('upload')}, net+readback ${m('gpu')}${this.sum.net ? ` (net ${m('net')}, readback ${m('read')})` : ''}, post ${m('post')}, draw ${m('draw')}, total ${m('total')} (max ${this.max.total.toFixed(1)})`;
  }
}

class Tracker {
  constructor(engine, video) {
    this.engine = engine;
    this.video = video;
    this.disabled = false;
    this.result = null;
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('data-brandmask', '');
    Object.assign(this.canvas.style, {
      position: 'fixed',
      left: '0px',
      top: '0px',
      width: '0px',
      height: '0px',
      pointerEvents: 'none',
      zIndex: '2147483647',
      display: 'none',
    });
    this.ctx = this.canvas.getContext('2d');
    this.capture = new OffscreenCanvas(1, 1);
    this.cctx = this.capture.getContext('2d', { willReadFrequently: true });
    this.maskCanvas = new OffscreenCanvas(1, 1);
    this.mctx = this.maskCanvas.getContext('2d');
    this.layoutQueued = false;
    this.ro = new ResizeObserver(() => this.queueLayout());
    this.ro.observe(video);
    this.onFrame = this.onFrame.bind(this);
    this.alive = true;
    this.schedule();
  }

  dispose() {
    this.alive = false;
    this.ro.disconnect();
    this.canvas.remove();
  }

  schedule() {
    if (!this.alive) return;
    if ('requestVideoFrameCallback' in this.video) {
      this.video.requestVideoFrameCallback(this.onFrame);
    } else {
      requestAnimationFrame(() => {
        // rAF fallback: only when the frame (time) changed.
        if (this.video.currentTime !== this.lastTime) {
          this.lastTime = this.video.currentTime;
          this.onFrame();
        } else {
          this.schedule();
        }
      });
    }
  }

  onFrame() {
    this.schedule();
    if (this.disabled) return;
    this.engine.offer(this);
  }

  /// Whether this video can be segmented now (and the reason it cannot, logged once).
  usable() {
    const v = this.video;
    if (v.videoWidth === 0 || v.videoHeight === 0) return false;
    if (v.getBoundingClientRect().width < this.engine.opts.minVideoWidth) return false;
    if (v.mediaKeys) {
      // EME/DRM: drawImage yields black frames (no exception).
      this.disabled = true;
      logOnce('drm', 'DRM-protected video (mediaKeys set): not segmenting it', v);
      this.hide();
      return false;
    }
    return true;
  }

  /// Whether the video's pixels may be read (not cross-origin tainted), probed with a 1x1
  /// getImageData once per source. runImage must not be called on a tainted video: the browser
  /// throws inside the GPU copy, which aborts the wasm module.
  readable() {
    const v = this.video;
    if (this.probedSrc === v.currentSrc) return !this.disabled;
    this.probedSrc = v.currentSrc;
    if (!this.probe) this.probe = new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true });
    try {
      this.probe.drawImage(v, 0, 0, 1, 1);
      this.probe.getImageData(0, 0, 1, 1);
      return true;
    } catch (e) {
      if (e.name !== 'SecurityError') throw e;
      this.disabled = true;
      logOnce('taint', 'cross-origin (tainted) video, cannot read its pixels: not segmenting it', v);
      this.hide();
      return false;
    }
  }

  /// Draws the current frame at capture size and reads it; null when the video is tainted.
  grab() {
    const v = this.video;
    const w = Math.min(this.engine.opts.captureWidth, v.videoWidth);
    const h = Math.min(Math.round((w * v.videoHeight) / v.videoWidth), Math.round((w * NET_MAX_H) / NET_W));
    if (this.capture.width !== w || this.capture.height !== h) {
      this.capture.width = w;
      this.capture.height = h;
    }
    this.cctx.drawImage(v, 0, 0, w, h);
    try {
      return this.cctx.getImageData(0, 0, w, h);
    } catch (e) {
      if (e.name === 'SecurityError') {
        this.disabled = true;
        logOnce('taint', 'cross-origin (tainted) video, cannot read its pixels: not segmenting it', v);
        this.hide();
        return null;
      }
      throw e;
    }
  }

  hide() {
    this.canvas.style.display = 'none';
  }

  queueLayout() {
    if (this.layoutQueued) return;
    this.layoutQueued = true;
    requestAnimationFrame(() => {
      this.layoutQueued = false;
      this.draw();
    });
  }

  /// Puts the overlay in the right parent (the fullscreen element when the video is inside
  /// it) over the video's box, sized to it in device pixels. Returns the picture rect relative
  /// to the overlay, or null when nothing should show.
  layout() {
    const v = this.video;
    if (!v.isConnected || v.videoWidth === 0) return null;
    const fs = document.fullscreenElement;
    if (fs === v) {
      logOnce('fs-video', 'the <video> element itself is fullscreen: an overlay cannot be drawn over it');
      return null;
    }
    const host = fs && fs.contains(v) ? fs : document.body || document.documentElement;
    if (this.canvas.parentNode !== host) host.appendChild(this.canvas);
    const box = v.getBoundingClientRect();
    if (box.width < 1 || box.height < 1) return null;
    const pic = contentRect(v, box);
    const c = pic.clip;
    const dpr = window.devicePixelRatio || 1;
    const pw = Math.max(1, Math.round(c.w * dpr));
    const ph = Math.max(1, Math.round(c.h * dpr));
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
    Object.assign(this.canvas.style, { left: `${c.x}px`, top: `${c.y}px`, width: `${c.w}px`, height: `${c.h}px`, display: 'block' });
    return { x: (pic.x - c.x) * dpr, y: (pic.y - c.y) * dpr, w: pic.w * dpr, h: pic.h * dpr, dpr };
  }

  setResult(r) {
    // Colour the mask once per result (w x h RGBA), drawn scaled in draw().
    const { width: w, height: h } = r;
    if (this.maskCanvas.width !== w || this.maskCanvas.height !== h) {
      this.maskCanvas.width = w;
      this.maskCanvas.height = h;
    }
    const img = new ImageData(w, h);
    const px = img.data;
    const m = r.mask;
    const [cr, cg, cb] = this.engine.opts.color;
    const a = Math.round(this.engine.opts.alpha * 255);
    for (let i = 0; i < m.length; i++) {
      if (m[i]) {
        const o = 4 * i;
        px[o] = cr;
        px[o + 1] = cg;
        px[o + 2] = cb;
        px[o + 3] = a;
      }
    }
    this.mctx.putImageData(img, 0, 0);
    this.result = { w, h, boxes: r.boxes, scores: r.scores };
  }

  draw() {
    const rect = this.layout();
    if (!rect) {
      this.hide();
      return;
    }
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const r = this.result;
    if (!r) return;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.maskCanvas, rect.x, rect.y, rect.w, rect.h);
    if (!this.engine.opts.boxes) return;
    const sx = rect.w / r.w;
    const sy = rect.h / r.h;
    const [cr, cg, cb] = this.engine.opts.color;
    ctx.strokeStyle = `rgb(${cr},${cg},${cb})`;
    ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
    ctx.lineWidth = Math.max(1, 2 * rect.dpr);
    ctx.font = `${Math.round(12 * rect.dpr)}px sans-serif`;
    for (let k = 0; k < r.scores.length; k++) {
      const [x0, y0, x1, y1] = r.boxes.subarray(4 * k, 4 * k + 4);
      const x = rect.x + x0 * sx;
      const y = rect.y + y0 * sy;
      ctx.strokeRect(x, y, (x1 - x0) * sx, (y1 - y0) * sy);
      ctx.fillText(r.scores[k].toFixed(2), x, Math.max(y - 3 * rect.dpr, 12 * rect.dpr));
    }
  }
}

class Engine {
  constructor(opts) {
    this.opts = opts;
    this.trackers = new Map();
    this.seg = null;
    this.segLoading = null;
    this.failed = false;
    this.inFlight = 0;
    this.seq = 0;
    this.stats = new Stats();
    this.firstFrame = true;
  }

  /// Loads the wasm module and creates the segmenter (once).
  loadSegmenter() {
    if (!this.segLoading) {
      this.segLoading = (async () => {
        if (!navigator.gpu) throw new Error('WebGPU is not available (navigator.gpu missing)');
        const t0 = now();
        const mod = await import(this.opts.pkgUrl + 'brandmask_web.js');
        await mod.default({ module_or_path: this.opts.pkgUrl + 'brandmask_web_bg.wasm' });
        const t1 = now();
        const seg = await mod.Segmenter.create();
        console.info(TAG, `segmenter ready on ${seg.describe()} (wasm load ${(t1 - t0).toFixed(0)} ms, device + weights ${(now() - t1).toFixed(0)} ms)`);
        this.seg = seg;
        return seg;
      })().catch((e) => {
        this.failed = true;
        console.warn(TAG, 'segmenter unavailable:', e);
      });
    }
    return this.segLoading;
  }

  track(video) {
    if (this.trackers.has(video)) return;
    this.trackers.set(video, new Tracker(this, video));
  }

  untrack(video) {
    const t = this.trackers.get(video);
    if (t) {
      t.dispose();
      this.trackers.delete(video);
    }
  }

  /// A new frame of `t`'s video: segmented if fewer than maxInFlight frames are in flight,
  /// else skipped.
  offer(t) {
    if (this.failed) return;
    if (this.inFlight >= this.opts.maxInFlight) {
      this.stats.skipped++;
      return;
    }
    if (!t.usable()) return;
    if (!this.seg) {
      this.loadSegmenter();
      return;
    }
    this.inFlight++;
    this.process(t)
      .catch((e) => logOnce('frame-error:' + e, 'frame failed:', e))
      .finally(() => {
        this.inFlight--;
      });
  }

  async process(t) {
    const t0 = now();
    const seq = ++this.seq;
    let r;
    let t1;
    if (this.opts.zeroCopy && this.seg.runImage && t.video.readyState >= 2) {
      if (!t.readable()) return;
      t1 = now();
      r = await this.seg.runImage(t.video);
    } else {
      const img = t.grab();
      if (!img) return;
      t1 = now();
      r = await this.seg.run(new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength), img.width, img.height);
    }
    const t2 = now();
    // read the wasm-side timings before free(): the getters dereference the freed object
    const wasmTimes = { upload: r.t_upload, gpu: r.t_gpu, net: r.t_net, read: r.t_gpu - r.t_net, post: r.t_post };
    try {
      // a newer frame's result already drawn (results normally arrive in submission order)
      if (!t.alive || seq < (t.drawnSeq || 0)) return;
      t.drawnSeq = seq;
      t.setResult(r);
      t.draw();
    } finally {
      r.free();
    }
    const t3 = now();
    const times = { capture: t1 - t0, ...wasmTimes, draw: t3 - t2, total: t3 - t0 };
    if (this.firstFrame) {
      this.firstFrame = false;
      console.info(TAG, `first frame (includes shader compilation): ${times.total.toFixed(0)} ms`, times);
      return;
    }
    this.stats.add(times);
    if (this.stats.n >= this.opts.logEvery) {
      console.info(TAG, this.stats.line());
      this.stats.reset();
    }
  }

  scan(root = document) {
    for (const v of root.querySelectorAll('video')) this.track(v);
  }
}

/// Starts watching the document's videos. Returns the engine (for the test page's console).
export async function start(options = {}) {
  const opts = { ...DEFAULTS, ...options };
  if (!opts.pkgUrl) throw new Error('start: pkgUrl is required');
  const engine = new Engine(opts);
  engine.scan();
  new MutationObserver((records) => {
    for (const rec of records) {
      for (const n of rec.addedNodes) {
        if (n.nodeType !== 1) continue;
        if (n.nodeName === 'VIDEO') engine.track(n);
        else if (n.querySelector) engine.scan(n);
      }
      for (const n of rec.removedNodes) {
        if (n.nodeType !== 1) continue;
        const gone = n.nodeName === 'VIDEO' ? [n] : n.querySelectorAll ? [...n.querySelectorAll('video')] : [];
        for (const v of gone) if (!v.isConnected) engine.untrack(v);
      }
    }
  }).observe(document.documentElement, { childList: true, subtree: true });
  const relayout = () => {
    for (const t of engine.trackers.values()) t.queueLayout();
  };
  window.addEventListener('scroll', relayout, { capture: true, passive: true });
  window.addEventListener('resize', relayout, { passive: true });
  document.addEventListener('fullscreenchange', relayout);
  return engine;
}
