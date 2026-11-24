// Toolbar popup: turns masking on / off in the current tab and shows its live status. Opening
// the popup grants activeTab, so the popup injects content.js itself (no host permissions).

const $ = (id) => document.getElementById(id);
const LABELS = {
  off: ['Off', ''],
  loading: ['Loading…', 'Starting the GPU engine and models.'],
  masking: ['Masking', ''],
  paused: ['Masking (paused)', ''],
  'no-video': ['No video', 'No playing, visible video on this page.'],
  'skipped-drm': ['Skipped (DRM)', 'Protected video can’t be masked.'],
  'skipped-cross-origin': ['Skipped (cross-origin)', 'The page does not allow reading this video’s pixels.'],
  'no-webgpu': ['Not supported', ''],
  error: ['Error', ''],
};

let tab = null;

async function send(cmd) {
  try {
    const r = await chrome.tabs.sendMessage(tab.id, { cmd }, { frameId: 0 });
    return r && r.ok ? r.status : null;
  } catch (_) {
    return null; // not injected yet
  }
}

function show(s) {
  const state = s ? s.state : 'off';
  const [label, text] = LABELS[state] || [state, ''];
  $('status').textContent = label;
  $('detail').textContent = (s && s.detail) || text;
  const on = ['masking', 'paused', 'loading'].includes(state);
  $('toggle').textContent = on ? 'Stop masking' : 'Mask brands in this video';
  $('toggle').className = on ? 'stop' : '';
  const nums = s && s.frames > 0 && on;
  $('numbers').hidden = !nums;
  if (nums) {
    $('ms').textContent = `${s.lastMs.toFixed(1)} ms (avg ${s.meanMs.toFixed(1)})`;
    $('budget').textContent = `${s.budget} crops${s.alternating ? ', every other frame' : ''}`;
    $('frames').textContent = `${s.frames} (${s.dropped})`;
  }
}

async function main() {
  [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  $('options').addEventListener('click', (e) => {
    e.preventDefault();
    chrome.runtime.openOptionsPage();
  });
  const restricted = !tab || !/^(https?|file):/.test(tab.url || 'https:');
  if (restricted) {
    $('toggle').disabled = true;
    show({ state: 'off', detail: 'brandmask can’t run on this page.' });
    return;
  }
  show(await send('status'));
  $('toggle').addEventListener('click', async () => {
    $('toggle').disabled = true;
    try {
      const cur = await send('status');
      const on = cur && ['masking', 'paused', 'loading'].includes(cur.state);
      if (on) {
        show(await send('stop'));
      } else {
        await chrome.scripting.executeScript({ target: { tabId: tab.id, frameIds: [0] }, files: ['content.js'] });
        show({ state: 'loading' });
        // start resolves once the engine is up; the poll below shows progress meanwhile.
        send('start').then(show);
      }
    } catch (e) {
      show({ state: 'error', detail: String(e.message || e) });
    } finally {
      $('toggle').disabled = false;
    }
  });
  setInterval(async () => {
    const s = await send('status');
    if (s) show(s);
  }, 500);
}

main();
