# Latent Focus extension (optional)

A web page cannot see which sites you visit in other tabs. This small extension applies your block list
while a Latent study session is running: blocked pages are replaced by a **"Lock in."** screen, and the
session page is told whether you're on a blocked page so it can count that time as idle.

Rules can be a whole site (`reddit.com`) or just part of one (`youtube.com/shorts`, `instagram.com/reels`).
Blocking only happens while the session page is open and running; closing it lifts the block.

- Works in Chrome, Edge and Brave. Not packaged for the Chrome Web Store.
- It asks for the "tabs" permission, which Chrome describes as "read your browsing history".
  It compares page addresses to your block list on your device and stores nothing. The session page only
  learns "blocked or not" and which rule matched. It never receives the addresses of other pages.

## Install

1. Open `chrome://extensions` (or `edge://extensions`) and turn on **Developer mode**.
2. Click **Load unpacked** and choose this `extension` folder.
3. Reload the session page. It should say "Site tracking: connected".

## If your site isn't on github.io

Edit `matches` in `manifest.json` to your site's address (for example `https://yourdomain.com/*`),
then click the reload icon for the extension on `chrome://extensions`.

## Popup controls\n\nClick the Latent toolbar icon to see whether a study session is connected, how many block rules are active, and how many redirects have been triggered. You can temporarily pause or resume blocking from the popup. Blocking only runs while a Latent session is connected.\n\n## Updating

After replacing these files, click the reload icon on the extension's card at `chrome://extensions`, then reload the session page.
