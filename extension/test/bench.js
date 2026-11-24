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
  const gpu = timeComputePasses();
  for (const c of ['GPUDevice', 'GPUQueue', 'GPUCommandEncoder', 'GPUComputePassEncoder', 'GPUBuffer']) wrap(globalThis[c].prototype, c);
  return {
    reset: () => {
      for (const k in stats) delete stats[k];
      gpu.reset();
    },
    report: (frames) =>
      [`GPU time in compute passes (timestamp queries): ${gpu.ms(frames)}`]
        .concat(
          Object.entries(stats)
            .sort((a, b) => b[1].ms - a[1].ms)
            .map(([k, s]) => `${k}: ${(s.n / frames).toFixed(1)}/frame, ${(s.ms / frames).toFixed(2)} ms/frame`),
        )
        .join('\n  '),
  };
}

/// GPU execution time of every compute pass, from WebGPU timestamp queries written at each
/// pass's start and end (when the device has 'timestamp-query'). Passes run one after another,
/// so the sum is the GPU's busy time. Installed before the wasm creates its device.
function timeComputePasses() {
  let ns = 0;
  let pending = 0;
  let unavailable = false;
  const D = GPUDevice.prototype;
  const E = GPUCommandEncoder.prototype;
  const createEncoder = D.createCommandEncoder;
  D.createCommandEncoder = function (...a) {
    const enc = createEncoder.apply(this, a);
    if (this.features.has('timestamp-query')) enc.__ts = { dev: this, n: 0, qs: null };
    else unavailable = true;
    return enc;
  };
  const begin = E.beginComputePass;
  E.beginComputePass = function (desc = {}) {
    const ts = this.__ts;
    if (ts && !desc.timestampWrites && ts.n < 64) {
      ts.qs ||= ts.dev.createQuerySet({ type: 'timestamp', count: 128 });
      desc = { ...desc, timestampWrites: { querySet: ts.qs, beginningOfPassWriteIndex: ts.n, endOfPassWriteIndex: ts.n + 1 } };
      ts.n += 2;
    }
    return begin.call(this, desc);
  };
  const finish = E.finish;
  E.finish = function (...a) {
    const ts = this.__ts;
    if (ts && ts.n) {
      const size = ts.n * 8;
      const res = ts.dev.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const read = ts.dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      this.resolveQuerySet(ts.qs, 0, ts.n, res, 0);
      this.copyBufferToBuffer(res, 0, read, 0, size);
      const cb = finish.apply(this, a);
      cb.__read = { read, res, qs: ts.qs };
      return cb;
    }
    return finish.apply(this, a);
  };
  const submit = GPUQueue.prototype.submit;
  GPUQueue.prototype.submit = function (cbs) {
    const r = submit.call(this, cbs);
    for (const cb of cbs) {
      const t = cb.__read;
      if (!t) continue;
      pending++;
      t.read.mapAsync(GPUMapMode.READ).then(() => {
        const v = new BigUint64Array(t.read.getMappedRange());
        for (let i = 0; i + 1 < v.length; i += 2) if (v[i + 1] > v[i]) ns += Number(v[i + 1] - v[i]);
        t.read.unmap();
        t.read.destroy();
        t.res.destroy();
        t.qs.destroy();
        pending--;
      });
    }
    return r;
  };
  return {
    reset: () => {
      ns = 0;
    },
    ms: (frames) => (unavailable ? 'unavailable (no timestamp-query on the device)' : `${(ns / 1e6 / frames).toFixed(2)} ms/frame${pending ? ` (${pending} reads pending)` : ''}`),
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
  // Older builds (?pkg=...) lack the profiling and check methods: skip what they lack.
  if (!seg.setSplit) seg.setSplit = () => {};
  if (seg.netOnHashInput) {
    const hash = await seg.netOnHashInput();
    let worst = 0;
    for (let k = 0; k < ref.hash.length; k++) worst = Math.max(worst, Math.abs(hash[k * ref.stride] - ref.hash[k]));
    result.hashMaxDiff = worst;
    log(`hash input: max |web - pytorch| = ${worst.toExponential(2)} over ${ref.hash.length} values (native test bound 1e-4) ${worst < 1e-4 ? 'OK' : 'FAIL'}`);
  }
  result.frames = [];
  for (let f = 0; f < ref.frames.length; f++) {
    const bmp = await bitmap(media + `ref${f}.png`);
    if (!bmp) {
      log(`ref${f}.png missing, skipped`);
      continue;
    }
    const paths = [['getImageData + run', () => seg.run(capture(bmp, bmp.width, bmp.height), bmp.width, bmp.height)]];
    if (seg.runImage) paths.push(['runImage (GPU copy)', () => seg.runImage(bmp)]);
    for (const [name, go] of paths) {
      const r = await go();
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
      log(`ref${f} (${bmp.width}x${bmp.height}), ${name}: max |web - pytorch| = ${worst.toFixed(3)} over ${m} values (native test bound 0.01) ${worst < 0.01 ? 'OK' : 'FAIL'}`);
    }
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
  // Probability-map checksum per bench frame (sequential runs), to check the pipelined results.
  const sums = new Map();
  const checksum = (r) => r.prob.reduce((a, v, k) => (a + v * ((k % 251) + 1)) % 1000000007, 0);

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
      if (i < frames.length) sums.set(i, checksum(r));
      r.free();
    }
    const fps = n / ((now() - t0) / 1000);
    const s = summary(rows, keys);
    log(`${label}: ${n} frames, ${fps.toFixed(1)} frames/s, mean ms:\n  ${fmt(s)}`);
    if (tracer) log(`WebGPU calls (${label}):\n  ${tracer.report(n)}`);
    return { fps, ...s };
  };

  // Capture cost from a real <video> (test/media/test.mp4, decoded by the browser), which can
  // differ from the still frames above: drawImage of a video frame + getImageData.
  const video = document.createElement('video');
  video.muted = true;
  video.src = media + 'test.mp4';
  const ok = await new Promise((res) => {
    video.onloadeddata = () => res(true);
    video.onerror = () => res(false);
    setTimeout(() => res(false), 5000);
  });
  if (ok) {
    const vh = Math.round((W * video.videoHeight) / video.videoWidth);
    const t = [];
    for (let i = 0; i < 50; i++) {
      const a = now();
      capture(video, W, vh);
      t.push(now() - a);
    }
    t.sort((a, b) => a - b);
    result.videoCapture = t.reduce((a, b) => a + b, 0) / t.length;
    log(`capture from <video> (${video.videoWidth}x${video.videoHeight} -> ${W}x${vh}, drawImage + getImageData): mean ${result.videoCapture.toFixed(2)} ms, p50 ${t[25].toFixed(2)}`);
  } else log('test.mp4 not loadable: no <video> capture timing');

  if (split) result.split = await sequential('sequential, split (sync after the net)', true);
  result.sequential = await sequential('sequential (as overlay.js)', false);

  if (pipe) {
    // Pipelined: frame i+1 is captured and submitted before frame i's result is awaited.
    seg.setSplit(false);
    const rows = [];
    let mismatches = 0;
    tracer?.reset();
    let pending = seg.run(capture(frames[0], W, H), W, H);
    const t0 = now();
    for (let i = 0; i < n; i++) {
      const a = now();
      const rgba = capture(frames[(i + 1) % frames.length], W, H);
      const b = now();
      const next = seg.run(rgba, W, H);
      const r = await pending;
      const c = now();
      rows.push({ capture: b - a, upload: r.t_upload, queue: r.t_queue, gpu: r.t_gpu, post: r.t_post, total: c - a });
      if (sums.get(i % frames.length) !== checksum(r)) mismatches++;
      r.free();
      pending = next;
    }
    (await pending).free();
    const fps = n / ((now() - t0) / 1000);
    const s = summary(rows, keys);
    log(`pipelined (2 in flight): ${n} frames, ${fps.toFixed(1)} frames/s, mean ms per loop:\n  ${fmt(s)}`);
    if (tracer) log(`WebGPU calls (pipelined):\n  ${tracer.report(n)}`);
    log(`pipelined results vs sequential (probability map checksums): ${mismatches} of ${n} differ ${mismatches ? 'FAIL' : 'OK'}`);
    result.pipelined = { fps, mismatches, ...s };
  }
  if (ok && seg.runImage) {
    // Zero-copy capture: the <video>'s current frame copied on the GPU (runImage), against
    // getImageData of the same frame at full resolution through run(): same pixels, so the
    // probability maps should agree up to rounding.
    seg.setSplit(false);
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const a = await seg.run(capture(video, vw, vh), vw, vh);
    const pa = a.prob.slice();
    a.free();
    const b = await seg.runImage(video);
    const pb = b.prob;
    b.free();
    let d = 0;
    for (let i = 0; i < pa.length; i++) d = Math.max(d, Math.abs(pa[i] - pb[i]));
    result.videoZeroCopyMaxDiff = d / 255;
    log(`runImage(<video>) vs run(getImageData ${vw}x${vh}): max |dp| = ${(d / 255).toFixed(3)} over ${pa.length} values ${pa.length === pb.length && d <= 3 ? 'OK' : 'FAIL'}`);

    for (let i = 0; i < 10; i++) (await seg.runImage(video)).free();
    let rows = [];
    tracer?.reset();
    let t0 = now();
    for (let i = 0; i < n; i++) {
      const a = now();
      const r = await seg.runImage(video);
      const c = now();
      rows.push({ capture: 0, upload: r.t_upload, queue: r.t_queue, gpu: r.t_gpu, post: r.t_post, total: c - a });
      r.free();
    }
    let fps = n / ((now() - t0) / 1000);
    let s = summary(rows, keys);
    log(`runImage(<video>) sequential: ${n} frames, ${fps.toFixed(1)} frames/s, mean ms:\n  ${fmt(s)}`);
    if (tracer) log(`WebGPU calls (runImage sequential):\n  ${tracer.report(n)}`);
    result.videoSequential = { fps, ...s };

    rows = [];
    tracer?.reset();
    let pending = seg.runImage(video);
    t0 = now();
    for (let i = 0; i < n; i++) {
      const a = now();
      const next = seg.runImage(video);
      const r = await pending;
      const c = now();
      rows.push({ capture: 0, upload: r.t_upload, queue: r.t_queue, gpu: r.t_gpu, post: r.t_post, total: c - a });
      r.free();
      pending = next;
    }
    (await pending).free();
    fps = n / ((now() - t0) / 1000);
    s = summary(rows, keys);
    log(`runImage(<video>) pipelined (2 in flight): ${n} frames, ${fps.toFixed(1)} frames/s, mean ms per loop:\n  ${fmt(s)}`);
    if (tracer) log(`WebGPU calls (runImage pipelined):\n  ${tracer.report(n)}`);
    result.videoPipelined = { fps, ...s };
  }
  return result;
}
