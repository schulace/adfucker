// Content script (classic script): loads the shared overlay module (also used by
// test/index.html) from the extension and starts it. The module loads the wasm segmenter
// lazily, when the first playable <video> shows up.
(async () => {
  try {
    const { start } = await import(chrome.runtime.getURL('src/overlay.js'));
    await start({ pkgUrl: chrome.runtime.getURL('pkg/') });
  } catch (e) {
    console.warn('[brandmask] failed to start:', e);
  }
})();
