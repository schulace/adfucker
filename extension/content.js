// Injected on request only (popup button, context menu on a video, keyboard shortcut) by
// chrome.scripting.executeScript under activeTab: nothing of brandmask runs in a page before
// that (extension/DESIGN.md §3.3). Loads the shared overlay module (src/overlay.js) and
// answers the popup / service worker: {cmd: "start" | "stop" | "toggle" | "status"}.
// Injecting it again is harmless: the first injection's listener stays the only one.
(() => {
  if (globalThis.__brandmask) return;
  const api = (globalThis.__brandmask = { masker: null, loading: null });
  const base = chrome.runtime.getURL('');

  async function masker() {
    if (api.masker) return api.masker;
    if (!api.loading) {
      api.loading = (async () => {
        const { Masker, DEFAULT_SETTINGS } = await import(chrome.runtime.getURL('src/overlay.js'));
        const settings = { ...DEFAULT_SETTINGS, ...(await chrome.storage.sync.get(DEFAULT_SETTINGS)) };
        api.masker = new Masker({ baseUrl: base, settings, onStatus: (s) => chrome.runtime.sendMessage({ type: 'status', status: s }).catch(() => {}) });
        chrome.storage.onChanged.addListener((changes, area) => {
          if (area !== 'sync') return;
          const next = { ...api.masker.settings };
          for (const k in changes) next[k] = changes[k].newValue;
          api.masker.applySettings(next);
        });
        return api.masker;
      })();
    }
    return api.loading;
  }

  chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
    if (!msg || !msg.cmd) return false;
    (async () => {
      const m = await masker();
      if (msg.cmd === 'start') return m.start();
      if (msg.cmd === 'stop') return m.stop();
      if (msg.cmd === 'toggle') return m.alive ? m.stop() : m.start();
      return m.status();
    })().then(
      (s) => reply({ ok: true, status: s }),
      (e) => reply({ ok: false, error: String(e) }),
    );
    return true; // async reply
  });
})();
