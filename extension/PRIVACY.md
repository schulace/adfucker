# brandmask privacy note

- **Everything runs on your computer.** The video frames are processed by your GPU, inside the
  browser tab, by code and models that ship with the extension.
- **Nothing is sent anywhere.** The extension makes no network requests of its own: no
  analytics, no telemetry, no accounts, no remote models. It only loads its own files.
- **Off until you ask.** No code of the extension runs in a page until you click "Mask brands
  in this video", use the right-click entry on a video, or press the shortcut, and then only
  in that tab (Chrome's `activeTab` permission; the extension has no access to other sites).
- **What is stored:** your options (brands left visible, unknown branding on/off, fill style,
  frame-time target, debug overlay) in Chrome's sync storage. Nothing about the videos you
  watch is stored.
