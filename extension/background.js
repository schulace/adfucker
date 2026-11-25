// Service worker: the right-click entry on videos and the keyboard shortcut. Both inject
// content.js into the current tab under activeTab (the user's gesture grants it; no host
// permissions) and toggle masking there. The popup injects on its own (popup.js). The toolbar
// badge shows ON while a tab is masked.

const MENU_ID = 'brandmask-video';

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: MENU_ID, title: 'Mask brands in this video', contexts: ['video'] });
});

/// Injects content.js into `frameId` of the tab (top frame by default) and sends it `cmd`.
export async function inject(tabId, cmd, frameId = 0) {
  await chrome.scripting.executeScript({ target: { tabId, frameIds: [frameId] }, files: ['content.js'] });
  return chrome.tabs.sendMessage(tabId, { cmd }, { frameId });
}

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === MENU_ID && tab && tab.id !== undefined) {
    inject(tab.id, 'toggle', info.frameId || 0).catch((e) => console.warn('[brandmask]', e));
  }
});

chrome.commands.onCommand.addListener((command, tab) => {
  if (command === 'toggle-masking' && tab && tab.id !== undefined) {
    inject(tab.id, 'toggle').catch((e) => console.warn('[brandmask]', e));
  }
});

chrome.runtime.onMessage.addListener((msg, sender) => {
  if (msg && msg.type === 'status' && sender.tab) {
    const on = ['masking', 'paused', 'loading'].includes(msg.status.state);
    chrome.action.setBadgeText({ tabId: sender.tab.id, text: on ? 'ON' : '' });
    chrome.action.setBadgeBackgroundColor({ tabId: sender.tab.id, color: '#c2185b' });
  }
  return false;
});
