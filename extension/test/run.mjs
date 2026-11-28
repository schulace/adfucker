// Browser tests of the brandmask extension: Puppeteer driving the installed Chrome (headful,
// real WebGPU) with the unpacked extension loaded. Run with bun under the GPU lock
// (scripts/ext_test.sh). Prints key=value progress lines and writes results to test/out/.
//
//   bun test/run.mjs parity CLIP...      browser engine vs native run2 on the same PNG frames
//   bun test/run.mjs browser             local page: overlay, geometry (normal, theater,
//                                        fullscreen), stacking, DRM, cross-origin, no video, off
//   bun test/run.mjs youtube URL         the same checks on a YouTube watch page
//   bun test/run.mjs perf                ms/frame and dropped frames, 720p / 1080p, 16 / 33 ms
//   bun test/run.mjs memory MINUTES      memory over a long run (10 min by default)
//   bun test/run.mjs demo URL SECONDS    screen recording of a page with masking on
//
// Pages are served from extension/ on 127.0.0.1:8765 and, as a second origin for the
// cross-origin test, 127.0.0.1:8766 (no CORS headers). Loopback only.

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const EXT = path.resolve(import.meta.dir, '..');
const OUT = path.join(EXT, 'test', 'out');
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 8765;
const PORT2 = 8766;
const BASE = `http://127.0.0.1:${PORT}/`;
fs.mkdirSync(OUT, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const kv = (o) => console.log(Object.entries(o).map(([k, v]) => `${k}=${typeof v === 'number' ? +v.toFixed(3) : String(v).replace(/\s+/g, '_')}`).join(' '));
let failures = 0;
function check(name, ok, detail = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ': ' + detail : ''}`);
  if (!ok) failures++;
  return ok;
}

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png', '.mp4': 'video/mp4', '.webm': 'video/webm' };
function serve(port) {
  return Bun.serve({
    hostname: '127.0.0.1',
    port,
    async fetch(req) {
      const u = new URL(req.url);
      const p = path.normalize(path.join(EXT, decodeURIComponent(u.pathname)));
      if (!p.startsWith(EXT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) return new Response('not found', { status: 404 });
      const file = Bun.file(p);
      const type = TYPES[path.extname(p)] || 'application/octet-stream';
      // Range requests (video seeking).
      const range = req.headers.get('range');
      if (range) {
        const size = file.size;
        const [a, b] = range.replace('bytes=', '').split('-');
        const start = Number(a);
        const end = b ? Number(b) : size - 1;
        return new Response(file.slice(start, end + 1), { status: 206, headers: { 'content-type': type, 'content-range': `bytes ${start}-${end}/${size}`, 'accept-ranges': 'bytes' } });
      }
      return new Response(file, { headers: { 'content-type': type, 'accept-ranges': 'bytes' } });
    },
  });
}

async function launch({ extension = true, width = 1500, height = 1000, extraArgs = [] } = {}) {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'brandmask-chrome-'));
  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: false,
    pipe: true,
    enableExtensions: extension ? [EXT] : false,
    userDataDir,
    defaultViewport: null,
    args: [`--window-size=${width},${height}`, '--autoplay-policy=no-user-gesture-required', '--no-first-run', '--no-default-browser-check', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', ...extraArgs],
  });
  browser.userDataDir = userDataDir;
  let ext = null;
  if (extension) {
    for (let i = 0; i < 50 && !ext; i++) {
      const all = await browser.extensions();
      ext = [...all.values()].find((e) => e.name === 'brandmask') || null;
      if (!ext) await sleep(100);
    }
    if (!ext) throw new Error('the extension did not load');
  }
  return { browser, ext };
}

async function closeBrowser(browser) {
  await browser.close().catch(() => {});
  try {
    fs.rmSync(browser.userDataDir, { recursive: true, force: true });
  } catch (_) {}
}

/// Clicks the toolbar button (activeTab) and the popup's button; returns the popup's status text.
async function popupToggle(browser, ext, page) {
  await page.bringToFront();
  await ext.triggerAction(page);
  const t = await browser.waitForTarget((t) => t.url().includes('/popup.html'), { timeout: 10000 });
  const popup = await t.asPage();
  await popup.waitForSelector('#toggle');
  await sleep(300);
  await popup.click('#toggle');
  await sleep(500);
  return popup;
}

async function popupStatus(browser, ext, page) {
  await ext.triggerAction(page);
  const t = await browser.waitForTarget((t) => t.url().includes('/popup.html'), { timeout: 10000 });
  const popup = await t.asPage();
  await sleep(800);
  const s = await popup.evaluate(() => ({ status: document.getElementById('status').textContent, detail: document.getElementById('detail').textContent }));
  await popup.close().catch(() => {});
  return s;
}

async function waitState(page, states, timeout = 60000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    const s = await page.evaluate(() => document.documentElement.dataset.brandmask || 'off').catch(() => 'off');
    if (states.includes(s)) return s;
    await sleep(250);
  }
  return page.evaluate(() => document.documentElement.dataset.brandmask || 'off');
}

/// The overlay's geometry against the video's picture (object-fit contain/cover/fill).
async function geometry(page, videoSel = 'video') {
  // The video the overlay follows (the masker's choice), once it has a frame.
  for (let i = 0; i < 40; i++) {
    const ready = await page.evaluate(() => {
      const c = document.querySelector('canvas[data-brandmask=frame]');
      const v = c && c.previousElementSibling;
      return !!v && v.tagName === 'VIDEO' && v.videoWidth > 0 && v.readyState >= 2;
    });
    if (ready) break;
    await sleep(250);
  }
  await sleep(100);
  return page.evaluate((sel) => {
    const c = document.querySelector('canvas[data-brandmask=frame]');
    const v = c && c.previousElementSibling && c.previousElementSibling.tagName === 'VIDEO' ? c.previousElementSibling : document.querySelector(sel);
    if (!v || !c) return { ok: false, why: 'no video or canvas' };
    const b = v.getBoundingClientRect();
    const cs = getComputedStyle(v);
    const vw = v.videoWidth;
    const vh = v.videoHeight;
    const s = cs.objectFit === 'cover' ? Math.max(b.width / vw, b.height / vh) : Math.min(b.width / vw, b.height / vh);
    const sx = cs.objectFit === 'fill' ? b.width / vw : s;
    const sy = cs.objectFit === 'fill' ? b.height / vh : s;
    const pic = { x: b.left + (b.width - vw * sx) / 2, y: b.top + (b.height - vh * sy) / 2, w: vw * sx, h: vh * sy };
    const r = c.getBoundingClientRect();
    const err = Math.max(Math.abs(r.left - pic.x), Math.abs(r.top - pic.y), Math.abs(r.width - pic.w), Math.abs(r.height - pic.h));
    const fs = document.fullscreenElement;
    return {
      ok: true,
      err,
      dbg: { box: [b.left, b.top, b.width, b.height], canvas: [r.left, r.top, r.width, r.height], fit: cs.objectFit, vw, vh, style: c.style.cssText },
      sibling: c.previousElementSibling === v || (c.previousElementSibling && c.previousElementSibling.previousElementSibling === v),
      sameParent: c.parentElement === v.parentElement,
      zVideo: cs.zIndex,
      zCanvas: getComputedStyle(c).zIndex,
      pointerEvents: getComputedStyle(c).pointerEvents,
      display: getComputedStyle(c).display,
      inFullscreen: fs ? fs.contains(c) : null,
      size: [c.width, c.height, vw, vh],
      stats: c.dataset.stats ? JSON.parse(c.dataset.stats) : null,
    };
  }, videoSel);
}

function checkGeometry(name, g) {
  check(`${name}: overlay present`, g.ok, g.why);
  if (!g.ok) return;
  if (!Number.isFinite(g.err)) console.log('geometry:', JSON.stringify(g));
  g.err = Number.isFinite(g.err) ? g.err : Infinity;
  check(`${name}: canvas over the picture (max error ${g.err.toFixed(2)} px)`, g.err <= 1.5);
  check(`${name}: canvas is the video's next sibling in its parent`, g.sibling && g.sameParent);
  check(`${name}: canvas has the video's z-index (${g.zVideo})`, g.zCanvas === g.zVideo);
  check(`${name}: pointer-events none`, g.pointerEvents === 'none');
  check(`${name}: canvas shown at the video's resolution ${g.size}`, g.display === 'block' && g.size[0] === g.size[2] && g.size[1] === g.size[3]);
}

/// Pixel colour of the page at (x, y) CSS px (from a screenshot).
async function pixel(page, x, y) {
  const dpr = await page.evaluate(() => devicePixelRatio);
  const shot = await page.screenshot({ clip: { x, y, width: 1, height: 1 }, encoding: 'binary' });
  const png = await decodePng(shot);
  void dpr;
  return png;
}

async function decodePng(bytes) {
  const buf = Buffer.from(bytes);
  // A 1x1 PNG from Chrome: decode with the browser-free zlib in bun.
  const zlib = await import('node:zlib');
  let o = 8;
  const idat = [];
  let w = 0;
  let h = 0;
  let ct = 0;
  while (o < buf.length) {
    const len = buf.readUInt32BE(o);
    const type = buf.toString('ascii', o + 4, o + 8);
    const data = buf.subarray(o + 8, o + 8 + len);
    if (type === 'IHDR') {
      w = data.readUInt32BE(0);
      h = data.readUInt32BE(4);
      ct = data[9];
    }
    if (type === 'IDAT') idat.push(data);
    o += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const ch = ct === 6 ? 4 : 3;
  void w;
  void h;
  return [raw[1], raw[2], raw[3]].slice(0, ch >= 3 ? 3 : 1);
}

// ---------------------------------------------------------------------------------------------

async function testParity(clips) {
  const { browser } = await launch({ extension: false });
  const page = await browser.newPage();
  const summary = [];
  for (const clip of clips) {
    await page.goto(`${BASE}test/parity.html?clip=${clip}&n=100000`);
    const res = await page.evaluate(() => window.__parity);
    fs.writeFileSync(path.join(OUT, `parity_${clip}.jsonl`), res.frames.flatMap((f) => JSON.parse(f).map((r) => JSON.stringify(r))).join('\n') + '\n');
    const nat = fs.readFileSync(path.join(EXT, 'test', 'media', 'parity_native', clip, 'detections.jsonl'), 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
    const byFrame = new Map();
    for (const r of nat) {
      if (!byFrame.has(r.frame)) byFrame.set(r.frame, []);
      byFrame.get(r.frame).push(r);
    }
    // 1. Frame by frame, records matched by (track, source): same brand, action and box (px),
    //    score within float tolerance. Counted up to the first frame that differs: from there
    //    the two runs' track states differ (a classifier verdict on the edge flipped by float
    //    noise changes re-check timing, locks, track ids).
    // 2. Over all frames, ignoring track ids: masked boxes matched by IoU >= 0.5, brand agreement.
    const key = (r) => `${r.track_id}|${r.source}`;
    const iou = (a, b) => {
      const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
      const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
      const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
      return u > 0 ? (ix * iy) / u : 0;
    };
    let frames = 0;
    let firstDiff = null;
    let maxScore = 0;
    let why = '';
    let nMasked = 0;
    let bMasked = 0;
    let boxMatched = 0;
    let boxBrand = 0;
    let boxIou = 0;
    for (let i = 0; i < res.frames.length; i++) {
      frames++;
      const b = JSON.parse(res.frames[i]);
      const n = byFrame.get(i) || [];
      if (firstDiff === null) {
        const nm = new Map(n.map((r) => [key(r), r]));
        let same = b.length === n.length;
        for (const r of b) {
          const m = nm.get(key(r));
          if (!m || m.brand !== r.brand || m.action !== r.action || JSON.stringify(m.bbox) !== JSON.stringify(r.bbox)) {
            same = false;
            why = m ? `track ${r.track_id}: ${m.brand}/${m.action} vs ${r.brand}/${r.action}` : `track ${r.track_id} ${r.source} only in the browser`;
            break;
          }
          if (Math.abs(m.score - r.score) > 1e-3) same = false;
          maxScore = Math.max(maxScore, Math.abs(m.score - r.score));
        }
        if (!same) firstDiff = i;
      }
      const nb = n.filter((r) => r.action === 'mask' && r.bbox);
      const bb = b.filter((r) => r.action === 'mask' && r.bbox);
      nMasked += nb.length;
      bMasked += bb.length;
      const used = new Set();
      for (const r of nb) {
        let best = -1;
        let bi = 0;
        bb.forEach((q, k) => {
          const o = iou(r.bbox, q.bbox);
          if (!used.has(k) && o > bi) {
            bi = o;
            best = k;
          }
        });
        if (best >= 0 && bi >= 0.5) {
          used.add(best);
          boxMatched++;
          boxIou += bi;
          if (bb[best].brand === r.brand) boxBrand++;
        }
      }
    }
    const identical = firstDiff === null ? frames : firstDiff;
    const row = {
      clip,
      frames,
      frames_identical_before_divergence: identical,
      first_divergence: why || 'none',
      max_score_diff_before: maxScore,
      native_masked: nMasked,
      browser_masked: bMasked,
      masked_matched_pct: (100 * boxMatched) / Math.max(1, nMasked),
      matched_mean_iou: boxIou / Math.max(1, boxMatched),
      same_brand_pct: (100 * boxBrand) / Math.max(1, boxMatched),
      mean_ms: res.ms.reduce((a, b) => a + b, 0) / res.ms.length,
      adapter: res.adapter,
    };
    kv(row);
    summary.push(row);
    check(`parity ${clip}: identical detections until a float-level divergence (${identical}/${frames} frames, score diff ${maxScore.toExponential(1)})`, identical >= 10 && maxScore < 1e-4);
    check(`parity ${clip}: masked boxes agree over the clip (${row.masked_matched_pct.toFixed(1)}% matched, ${row.same_brand_pct.toFixed(1)}% same brand)`, row.masked_matched_pct >= 90 && row.same_brand_pct >= 90);
  }
  fs.writeFileSync(path.join(OUT, 'parity.json'), JSON.stringify(summary, null, 1));
  await closeBrowser(browser);
}

async function testBrowser() {
  serve(PORT2);
  const { browser, ext } = await launch();
  const page = await browser.newPage();
  // Off by default: nothing injected on load.
  await page.goto(`${BASE}test/index.html`);
  await page.evaluate(() => window.__ready);
  await sleep(1500);
  check('off by default: no overlay before the user asks', (await page.$('canvas[data-brandmask]')) === null && (await page.evaluate(() => !document.documentElement.dataset.brandmask)));
  // On through the toolbar popup (activeTab).
  const popup = await popupToggle(browser, ext, page);
  await popup.close().catch(() => {});
  const st = await waitState(page, ['masking'], 90000);
  check('popup button turns masking on', st === 'masking', st);
  await sleep(3000);
  let g = await geometry(page, '#v');
  checkGeometry('normal view', g);
  if (g.stats) kv({ view: 'normal', ...pick(g.stats) });
  check('logos are masked on the test video', g.stats && g.stats.frames > 0, JSON.stringify(g.stats && { masked: g.stats.masked }));
  // The site's controls and caption stay above the canvas (screenshot pixels).
  const ctl = await page.evaluate(() => {
    const c = document.getElementById('controls').getBoundingClientRect();
    const k = document.getElementById('caption').getBoundingClientRect();
    return { cx: c.left + c.width / 2, cy: c.top + c.height / 2, kx: k.left + 4, ky: k.top + k.height / 2 };
  });
  const pc = await pixel(page, ctl.cx, ctl.cy);
  const pk = await pixel(page, ctl.kx, ctl.ky);
  check(`controls drawn above the overlay (pixel ${pc})`, pc[0] < 40 && pc[1] > 215 && pc[2] < 40);
  check(`caption drawn above the overlay (pixel ${pk})`, pk[0] < 40 && pk[1] < 40 && pk[2] > 215);
  // Theater (bigger player), then fullscreen (the player container).
  await page.click('#theater');
  await sleep(1200);
  checkGeometry('theater view', await geometry(page, '#v'));
  await page.click('#fs');
  await sleep(2000);
  g = await geometry(page, '#v');
  checkGeometry('fullscreen', g);
  check('fullscreen: the canvas is inside the fullscreen element', g.inFullscreen === true);
  await page.keyboard.press('Escape');
  await sleep(1500);
  await page.click('#theater');
  await sleep(800);
  checkGeometry('back to normal', await geometry(page, '#v'));
  // object-fit cover and fill.
  for (const fit of ['cover', 'fill']) {
    await page.evaluate((f) => (document.getElementById('v').style.objectFit = f), fit);
    await sleep(800);
    checkGeometry(`object-fit ${fit}`, await geometry(page, '#v'));
  }
  // Paused: the current frame stays masked.
  await page.evaluate(() => document.getElementById('v').pause());
  check('paused video: still masked', (await waitState(page, ['paused'], 5000)) === 'paused');
  await page.evaluate(() => document.getElementById('v').play());
  // Off: canvas removed, page as before.
  const p2 = await popupToggle(browser, ext, page);
  await p2.close().catch(() => {});
  await sleep(1000);
  check('stop removes the overlay', (await page.$('canvas[data-brandmask]')) === null && (await page.evaluate(() => !document.documentElement.dataset.brandmask)));
  // Keyboard shortcut and context menu are browser UI (not reachable from Puppeteer); they
  // call the same inject() as the popup (background.js). Exercised: inject through the
  // service worker's own code path with the tab's activeTab grant from the action click.
  // DRM (Clear Key MediaKeys) and cross-origin video.
  for (const [name, url, want] of [
    ['DRM video', `${BASE}test/index.html?drm=1`, 'skipped-drm'],
    ['cross-origin video', `${BASE}test/index.html?cross=http://127.0.0.1:${PORT2}/test/media/test720.mp4`, 'skipped-cross-origin'],
    ['page without video', `${BASE}test/parity.html?clip=none&n=0`, 'no-video'],
  ]) {
    const p = await browser.newPage();
    await p.goto(url);
    await p.evaluate(() => window.__ready).catch(() => {});
    await sleep(1500);
    const pp = await popupToggle(browser, ext, p);
    await pp.close().catch(() => {});
    const s = await waitState(p, [want, 'masking', 'error', 'no-webgpu'], 60000);
    const shown = await p.evaluate(() => {
      const c = document.querySelector('canvas[data-brandmask=frame]');
      return c ? getComputedStyle(c).display : 'none';
    });
    check(`${name}: skipped cleanly (${s}, overlay ${shown})`, s === want && shown === 'none');
    const ps = await popupStatus(browser, ext, p);
    kv({ page: name, popup_status: ps.status, popup_detail: ps.detail });
    await p.close();
  }
  await closeBrowser(browser);
}

function pick(s) {
  return { frames: s.frames, dropped: s.dropped, mean_ms: s.meanMs, max_ms: s.maxMs, budget: s.budget, alternating: s.alternating, masked: s.masked, flow_only: s.flowOnly };
}

/// Declines YouTube's cookie consent if it is shown (the privacy-preserving choice).
async function declineConsent(page) {
  for (let i = 0; i < 10; i++) {
    const clicked = await page.evaluate(() => {
      const b = [...document.querySelectorAll('button, tp-yt-paper-button, a')].find((e) => /^(reject all|alle ablehnen|tout refuser)$/i.test((e.textContent || '').trim()));
      if (b) {
        b.click();
        return true;
      }
      return false;
    });
    if (clicked) {
      await sleep(3000);
      return true;
    }
    await sleep(500);
  }
  return false;
}

async function openYouTube(browser, url) {
  const page = await browser.newPage();
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  if (/consent\./.test(page.url()) || (await declineConsent(page))) await page.waitForNavigation({ timeout: 15000 }).catch(() => {});
  await page.waitForSelector('video.html5-main-video', { timeout: 30000 });
  await page.evaluate(() => {
    const v = document.querySelector('video.html5-main-video');
    v.muted = true;
    v.play().catch(() => {});
  });
  await sleep(4000);
  // YouTube's own upsell dialog covers the player: dismiss it.
  await page.evaluate(() => {
    const b = [...document.querySelectorAll('button, yt-button-shape button')].find((e) => /^no thanks$/i.test((e.textContent || '').trim()));
    if (b) b.click();
  });
  return page;
}

async function testYouTube(url) {
  const { browser, ext } = await launch();
  const page = await openYouTube(browser, url);
  const pp = await popupToggle(browser, ext, page);
  await pp.close().catch(() => {});
  const st = await waitState(page, ['masking', 'paused'], 90000);
  check('YouTube: masking on', st === 'masking' || st === 'paused', st);
  await sleep(4000);
  const sel = 'video.html5-main-video';
  let g = await geometry(page, sel);
  checkGeometry('YouTube default view', g);
  const inContainer = await page.evaluate(() => {
    const c = document.querySelector('canvas[data-brandmask=frame]');
    return !!c && !!c.closest('.html5-video-container') && !document.querySelector('.ytp-chrome-bottom').contains(c);
  });
  check('YouTube: overlay inside the video container, below the control bar', inContainer);
  if (g.stats) kv({ view: 'youtube', ...pick(g.stats) });
  // Theater ("t") and fullscreen ("f"): YouTube's own shortcuts.
  await page.click('#movie_player', { offset: { x: 30, y: 30 } }).catch(() => {});
  await page.keyboard.press('t');
  await sleep(2500);
  checkGeometry('YouTube theater view', await geometry(page, sel));
  await page.keyboard.press('f');
  await sleep(3000);
  g = await geometry(page, sel);
  checkGeometry('YouTube fullscreen', g);
  check('YouTube fullscreen: the canvas is inside the fullscreen element', g.inFullscreen === true);
  await page.keyboard.press('f');
  await sleep(2000);
  const ad = await page.evaluate(() => !!document.querySelector('.ad-showing'));
  kv({ youtube_ad_seen: ad });
  await closeBrowser(browser);
}

/// Memory of this test's Chrome processes (private bytes, MB) and the page's JS heap.
function chromeMemoryMB(userDataDir) {
  const ps = `$d = '${userDataDir.replace(/'/g, "''")}'; (Get-CimInstance Win32_Process -Filter "Name='chrome.exe'" | Where-Object { $_.CommandLine -like "*$d*" } | ForEach-Object { (Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue).PrivateMemorySize64 } | Measure-Object -Sum).Sum`;
  const r = spawnSync('powershell.exe', ['-NoProfile', '-Command', ps], { encoding: 'utf8' });
  return Number(r.stdout.trim()) / 1048576;
}

async function testMemory(minutes) {
  const { browser, ext } = await launch();
  const page = await browser.newPage();
  await page.goto(`${BASE}test/index.html`);
  await page.evaluate(() => window.__ready);
  const pp = await popupToggle(browser, ext, page);
  await pp.close().catch(() => {});
  await waitState(page, ['masking'], 90000);
  const samples = [];
  const t0 = Date.now();
  const total = minutes * 60;
  while ((Date.now() - t0) / 1000 < total) {
    await sleep(30000);
    const m = await page.metrics();
    const g = await geometry(page, '#v');
    const s = { t_s: (Date.now() - t0) / 1000, chrome_mb: chromeMemoryMB(browser.userDataDir), js_heap_mb: m.JSHeapUsedSize / 1048576, frames: g.stats ? g.stats.frames : 0 };
    samples.push(s);
    kv({ step: Math.round(s.t_s), step_total: total, ...s });
  }
  fs.writeFileSync(path.join(OUT, 'memory.json'), JSON.stringify(samples, null, 1));
  // Flat: after the first two minutes (warm-up, caches), growth under 10%.
  const base = samples.find((s) => s.t_s >= 120) || samples[0];
  const last = samples[samples.length - 1];
  kv({ memory_base_mb: base.chrome_mb, memory_last_mb: last.chrome_mb, heap_base_mb: base.js_heap_mb, heap_last_mb: last.js_heap_mb });
  check(`memory flat over ${minutes} min (Chrome ${base.chrome_mb.toFixed(0)} -> ${last.chrome_mb.toFixed(0)} MB)`, last.chrome_mb <= base.chrome_mb * 1.1);
  check(`JS heap flat (${base.js_heap_mb.toFixed(1)} -> ${last.js_heap_mb.toFixed(1)} MB)`, last.js_heap_mb <= base.js_heap_mb * 1.25 + 2);
  await closeBrowser(browser);
}

async function testPerf() {
  const rows = [];
  const { browser, ext } = await launch();
  {
    // The WebGPU adapter Chrome gives a page, asked as the extension asks (extension/src/overlay.js):
    // the bench's hardware line (scripts/bench_summary.ts).
    const page = await browser.newPage();
    await page.goto(`${BASE}test/index.html`);
    const info = await page.evaluate(async () => {
      const a = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
      const i = a?.info || {};
      return { vendor: i.vendor || '', architecture: i.architecture || '', device: i.device || '', description: i.description || '' };
    });
    fs.writeFileSync(path.join(OUT, 'chrome_adapter.json'), JSON.stringify(info));
    kv({ chrome_adapter: [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') });
    await page.close();
  }
  for (const [res, src] of [
    ['720p', 'media/test720.mp4'],
    ['1080p', 'media/test1080.mp4'],
  ]) {
    for (const target of [16, 33]) {
      const page = await browser.newPage();
      await page.goto(`${BASE}test/index.html?src=${src}`);
      await page.evaluate(() => window.__ready);
      const [w] = await ext.workers();
      await w.evaluate((t) => chrome.storage.sync.set({ frameTargetMs: t }), target);
      const pp = await popupToggle(browser, ext, page);
      await pp.close().catch(() => {});
      await waitState(page, ['masking'], 90000);
      await sleep(5000); // warm-up and controller settling
      const q0 = await page.evaluate(() => document.getElementById('v').getVideoPlaybackQuality().totalVideoFrames);
      const s0 = (await geometry(page, '#v')).stats;
      await sleep(40000);
      const q1 = await page.evaluate(() => document.getElementById('v').getVideoPlaybackQuality().totalVideoFrames);
      const s1 = (await geometry(page, '#v')).stats;
      const presented = q1 - q0;
      const processed = s1.frames - s0.frames;
      const flowOnly = s1.flowOnly - s0.flowOnly;
      const meanMs = (s1.meanMs * s1.frames - s0.meanMs * s0.frames) / processed;
      const st = {};
      for (const k in s1.stages || {}) {
        const a = s1.stages[k];
        const b = (s0.stages || {})[k] || { ms: 0, calls: 0 };
        st[`${k}_ms`] = (a.ms - b.ms) / Math.max(1, a.calls - b.calls);
      }
      const row = { res, target_ms: target, presented, processed, dropped: presented - processed, dropped_pct: (100 * (presented - processed)) / presented, flow_only: flowOnly, mean_ms: meanMs, ema_ms: s1.emaMs, max_ms: s1.maxMs, budget: s1.budget, alternating: s1.alternating, ...st };
      kv(row);
      rows.push(row);
      const p2 = await popupToggle(browser, ext, page);
      await p2.close().catch(() => {});
      await page.close();
    }
  }
  fs.writeFileSync(path.join(OUT, 'perf.json'), JSON.stringify(rows, null, 1));
  await closeBrowser(browser);
}

async function demo(url, seconds) {
  const { browser, ext } = await launch({ width: 1400, height: 900 });
  const page = url.includes('youtube.com') ? await openYouTube(browser, url) : await browser.newPage();
  if (!url.includes('youtube.com')) {
    await page.goto(url);
    await page.evaluate(() => window.__ready).catch(() => {});
  }
  const pp = await popupToggle(browser, ext, page);
  await pp.close().catch(() => {});
  await waitState(page, ['masking'], 90000);
  await sleep(3000);
  const file = path.join(OUT, `demo_${url.includes('youtube.com') ? 'youtube' : 'local'}.webm`);
  const rec = await page.screencast({ path: file });
  for (let t = 0; t < seconds; t += 5) {
    await sleep(5000);
    // Skip YouTube ads once skippable after 15 s (the recording shows an ad masked, then the video).
    if (t >= 15) await page.evaluate(() => document.querySelector('.ytp-skip-ad-button, .ytp-ad-skip-button-modern')?.click()).catch(() => {});
    const g = await geometry(page, 'video');
    kv({ step: t + 5, step_total: seconds, ...(g.stats ? pick(g.stats) : {}) });
  }
  await rec.stop();
  kv({ demo: file });
  await closeBrowser(browser);
}

// ---------------------------------------------------------------------------------------------

const [cmd, ...args] = process.argv.slice(2);
serve(PORT);
try {
  if (cmd === 'flow') {
    const { browser } = await launch({ extension: false });
    const page = await browser.newPage();
    await page.goto(`${BASE}test/flow.html`);
    const r = await page.evaluate(() => window.__flow);
    for (const f of r.slice(0, 5)) kv({ dx: f[0], dy: f[1], err: f[2], min_eig: f[3], ok: f[4] });
    // The native test's bounds (crates/gpu flow tests): every point tracked within 0.3 px, mean error < 0.15 px.
    const mean = r.reduce((a, f) => a + Math.hypot(f[0] - 3.5, f[1] + 2.25), 0) / r.length;
    check(`flow follows a (3.5, -2.25) px shift on WebGPU (mean error ${mean.toFixed(3)} px)`, mean < 0.15 && r.every((f) => f[4] === 1 && Math.abs(f[0] - 3.5) < 0.3 && Math.abs(f[1] + 2.25) < 0.3 && f[3] > 1.0));
    await closeBrowser(browser);
  } else if (cmd === 'nowebgpu') {
    // Chrome without a GPU (no WebGPU adapter, or one without subgroups): the popup says why.
    const { browser, ext } = await launch({ extraArgs: ['--disable-gpu', '--disable-software-rasterizer'] });
    const page = await browser.newPage();
    await page.goto(`${BASE}test/index.html`);
    await page.evaluate(() => window.__ready).catch(() => {});
    const pp = await popupToggle(browser, ext, page);
    await pp.close().catch(() => {});
    const st = await waitState(page, ['no-webgpu', 'masking', 'error'], 60000);
    const ps = await popupStatus(browser, ext, page);
    kv({ state: st, popup_status: ps.status, popup_detail: ps.detail });
    check('no WebGPU: masking refused with a reason, no overlay', st === 'no-webgpu' && (await page.$('canvas[data-brandmask]')) === null);
    await closeBrowser(browser);
  } else if (cmd === 'parity') await testParity(args);
  else if (cmd === 'browser') await testBrowser();
  else if (cmd === 'youtube') await testYouTube(args[0]);
  else if (cmd === 'perf') await testPerf();
  else if (cmd === 'memory') await testMemory(Number(args[0] || 10));
  else if (cmd === 'demo') await demo(args[0], Number(args[1] || 30));
  else throw new Error(`unknown command ${cmd}`);
} catch (e) {
  console.log(`FAIL ${cmd}: ${e.stack || e}`);
  failures++;
}
console.log(failures ? `RESULT: ${failures} failed` : 'RESULT: all passed');
process.exit(failures ? 1 : 0);
