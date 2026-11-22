// Browser segmenter bench (test/bench.html): correctness against the PyTorch reference, then
// per-stage timings over still frames. Runs as a plain await loop, so it works in a hidden tab
// (no requestVideoFrameCallback / requestAnimationFrame).

const now = () => performance.now();

async function bitmap(url) {
  const r = await fetch(url);
  if (!r.ok) return null;
  return createImageBitmap(await r.blob());
}

/// RGBA of `bmp` drawn at w x h (the overlay's capture: drawImage + getImageData).
function makeCapture() {
  const c = new OffscreenCanvas(1, 1);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  return (bmp, w, h) => {
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    ctx.drawImage(bmp, 0, 0, w, h);
    const img = ctx.getImageData(0, 0, w, h);
    return new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
  };
}

function summary(rows, keys) {
  const out = {};
  for (const k of keys) {
    const v = rows.map((r) => r[k]).filter(Number.isFinite).sort((a, b) => a - b);
    if (!v.length) continue;
    out[k] = { mean: v.reduce((a, b) => a + b, 0) / v.length, p50: v[v.length >> 1], p90: v[Math.floor(v.length * 0.9)] };
  }
  return out;
}

function fmt(s) {
  return Object.entries(s)
    .map(([k, v]) => `${k} ${v.mean.toFixed(2)} (p50 ${v.p50.toFixed(2)}, p90 ${v.p90.toFixed(2)})`)
    .join('\n  ');
}

/// Counts WebGPU API calls and the host time spent in them (?trace=1): calls per frame show
/// per-frame pipeline creation, buffer churn and submit counts.
function traceWebGpu() {
  const stats = {};
  const wrap = (proto, cls) => {
    for (const k of Object.getOwnPropertyNames(proto)) {
      const d = Object.getOwnPropertyDescriptor(proto, k);
      if (k === 'constructor' || typeof d.value !== 'function') continue;
      const f = d.value;
      const key = `${cls}.${k}`;
      proto[k] = function (...args) {
        const t = performance.now();
        try {
          return f.apply(this, args);
        } finally {
          const s = (stats[key] ||= { n: 0, ms: 0 });
          s.n++;
          s.ms += performance.now() - t;
        }
      };
    }
  };
  for (const c of ['GPUDevice', 'GPUQueue', 'GPUCommandEncoder', 'GPUComputePassEncoder', 'GPUBuffer']) wrap(globalThis[c].prototype, c);
  return {
    reset: () => {
      for (const k in stats) delete stats[k];
    },
    report: (frames) =>
      Object.entries(stats)
        .sort((a, b) => b[1].ms - a[1].ms)
        .map(([k, s]) => `${k}: ${(s.n / frames).toFixed(1)}/frame, ${(s.ms / frames).toFixed(2)} ms/frame`)
        .join('\n  '),
  };
}

export async function runBench({ pkgUrl, media, n, split, pipe, trace, log }) {
  const tracer = trace ? traceWebGpu() : null;
  const mod = await import(pkgUrl + 'brandmask_web.js');
  await mod.default({ module_or_path: pkgUrl + 'brandmask_web_bg.wasm' });
  const seg = await mod.Segmenter.create();
  const result = { adapter: seg.describe() };
  log(`segmenter on ${result.adapter}`);
  const capture = makeCapture();

  // 1. Correctness: the net on the hash input, then the whole pipeline on the reference frames.
  const ref = await (await fetch(media + 'reference.json')).json();
  const hash = await seg.netOnHashInput();
  let worst = 0;
  for (let k = 0; k < ref.hash.length; k++) worst = Math.max(worst, Math.abs(hash[k * ref.stride] - ref.hash[k]));
  result.hashMaxDiff = worst;
  log(`hash input: max |web - pytorch| = ${worst.toExponential(2)} over ${ref.hash.length} values (native test bound 1e-4) ${worst < 1e-4 ? 'OK' : 'FAIL'}`);
  result.frames = [];
  for (let f = 0; f < ref.frames.length; f++) {
    const bmp = await bitmap(media + `ref${f}.png`);
    if (!bmp) {
      log(`ref${f}.png missing, skipped`);
      continue;
    }
    const rgba = capture(bmp, bmp.width, bmp.height);
    const r = await seg.run(rgba, bmp.width, bmp.height);
    const { width: w, height: h } = r;
    const prob = r.prob;
    r.free();
    let worst = 0;
    let m = 0;
    ref.frames[f].prob.forEach((want, k) => {
      const i = k * ref.stride;
      const x = i % ref.w;
      const y = Math.floor(i / ref.w);
      if (x >= w || y >= h) return;
      worst = Math.max(worst, Math.abs(prob[y * w + x] / 255 - want));
      m++;
    });
    result.frames.push(worst);
    log(`ref${f} (${bmp.width}x${bmp.height}): max |web - pytorch| = ${worst.toFixed(3)} over ${m} values (native test bound 0.01) ${worst < 0.01 ? 'OK' : 'FAIL'}`);
  }

  // 2. Timings over the bench frames at the overlay's capture size (640 x 360).
  const frames = [];
  for (let i = 0; ; i++) {
    const b = await bitmap(media + `f${i}.png`);
    if (!b) break;
    frames.push(b);
  }
  if (!frames.length) throw new Error('no bench frames (test/media/f0.png ...)');
  const W = 640;
  const H = Math.round((W * frames[0].height) / frames[0].width);
  const keys = ['capture', 'upload', 'queue', 'gpu', 'net', 'read', 'post', 'total'];

  const sequential = async (label, splitOn) => {
    seg.setSplit(splitOn);
    for (let i = 0; i < 10; i++) (await seg.run(capture(frames[i % frames.length], W, H), W, H)).free(); // warm-up
    const rows = [];
    tracer?.reset();
    const t0 = now();
    for (let i = 0; i < n; i++) {
      const a = now();
      const rgba = capture(frames[i % frames.length], W, H);
      const b = now();
      const r = await seg.run(rgba, W, H);
      const c = now();
      rows.push({ capture: b - a, upload: r.t_upload, queue: r.t_queue, gpu: r.t_gpu, net: r.t_net, read: r.t_gpu - r.t_net, post: r.t_post, total: c - a });
      r.free();
    }
    const fps = n / ((now() - t0) / 1000);
    const s = summary(rows, keys);
    log(`${label}: ${n} frames, ${fps.toFixed(1)} frames/s, mean ms:\n  ${fmt(s)}`);
    if (tracer) log(`WebGPU calls (${label}):\n  ${tracer.report(n)}`);
    return { fps, ...s };
  };

  if (split) result.split = await sequential('sequential, split (sync after the net)', true);
  result.sequential = await sequential('sequential (as overlay.js)', false);

  if (pipe && seg.submit) {
    // Pipelined: frame i+1 is captured and submitted before frame i's result is awaited.
    seg.setSplit(false);
    const rows = [];
    let pending = seg.submit(capture(frames[0], W, H), W, H);
    const t0 = now();
    for (let i = 0; i < n; i++) {
      const a = now();
      const rgba = capture(frames[(i + 1) % frames.length], W, H);
      const b = now();
      const next = seg.submit(rgba, W, H);
      const r = await pending;
      const c = now();
      rows.push({ capture: b - a, upload: r.t_upload, queue: r.t_queue, gpu: r.t_gpu, post: r.t_post, total: c - a });
      r.free();
      pending = next;
    }
    (await pending).free();
    const fps = n / ((now() - t0) / 1000);
    const s = summary(rows, keys);
    log(`pipelined (2 in flight): ${n} frames, ${fps.toFixed(1)} frames/s, mean ms per loop:\n  ${fmt(s)}`);
    result.pipelined = { fps, ...s };
  }
  return result;
}
