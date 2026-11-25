// Options page: the settings in chrome.storage.sync (src/overlay.js DEFAULT_SETTINGS). A masked
// tab picks changes up at once (content.js listens to storage changes). The brand list is the
// classifier's own (models/classifier/head.json), so it always matches the installed model.

import { DEFAULT_SETTINGS } from './src/overlay.js';

const $ = (id) => document.getElementById(id);
let settings = { ...DEFAULT_SETTINGS };
let brands = [];

async function save(patch) {
  settings = { ...settings, ...patch };
  await chrome.storage.sync.set(patch);
  $('saved').textContent = 'saved';
  clearTimeout(save.t);
  save.t = setTimeout(() => ($('saved').textContent = ''), 1200);
}

function renderBrands() {
  const q = $('search').value.trim().toLowerCase();
  const allow = new Set(settings.allow);
  const box = $('brands');
  box.textContent = '';
  for (const b of brands) {
    if (q && !b.includes(q)) continue;
    const label = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = allow.has(b);
    cb.dataset.brand = b;
    cb.addEventListener('change', () => {
      const next = new Set(settings.allow);
      if (cb.checked) next.add(b);
      else next.delete(b);
      save({ allow: [...next].sort() });
      renderAllowed();
    });
    label.append(cb, ' ', b);
    box.append(label);
  }
}

function renderAllowed() {
  $('allowed').textContent = settings.allow.length ? `Visible: ${settings.allow.join(', ')}` : 'All brands are masked.';
}

async function main() {
  settings = { ...DEFAULT_SETTINGS, ...(await chrome.storage.sync.get(DEFAULT_SETTINGS)) };
  const head = await (await fetch(chrome.runtime.getURL('models/classifier/head.json'))).json();
  brands = [...head.brands].sort();
  $('search').addEventListener('input', renderBrands);
  renderBrands();
  renderAllowed();
  $('unknown').checked = settings.unknown;
  $('unknown').addEventListener('change', () => save({ unknown: $('unknown').checked }));
  for (const r of document.querySelectorAll('input[name=fill]')) {
    r.checked = r.value === settings.fill;
    r.addEventListener('change', () => save({ fill: r.value }));
  }
  $('target').value = settings.frameTargetMs;
  $('targetv').textContent = settings.frameTargetMs;
  $('target').addEventListener('input', () => ($('targetv').textContent = $('target').value));
  $('target').addEventListener('change', () => save({ frameTargetMs: Number($('target').value) }));
  $('debug').checked = settings.debug;
  $('debug').addEventListener('change', () => save({ debug: $('debug').checked }));
}

main();
