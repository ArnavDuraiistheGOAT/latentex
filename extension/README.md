# Latent Focus extension

Latent Focus connects to **https://latentex.vercel.app/session.html** and locally redirects sites on your block list while a study session is active.

## Install

1. Download the latest ZIP from this repository and extract it.
2. Open `chrome://extensions` and enable **Developer mode**.
3. Select **Load unpacked** and choose the `extension` folder.
4. Open the Latent session page and start a session.

## Updates

The extension checks the GitHub `extension/manifest.json` version when it starts and every six hours. It also has a **Check for updates** button. When a newer version is found, the popup shows an update notice and Chrome displays a notification.

Selecting **Get latest version** downloads the repository ZIP. To apply the update to an unpacked extension, extract the ZIP, replace the installed extension folder with the new `extension` folder, then click **Reload** on its card at `chrome://extensions`.

Chrome does not permit an unpacked extension to silently replace its own code from GitHub. This checker detects and announces updates; it does not bypass Chrome's extension installation controls.

## Privacy and permissions

- Blocking and URL matching stay on your device.
- The checker makes a read-only request to GitHub for the public extension manifest.
- `alarms` schedules periodic checks, `notifications` displays update alerts, and `storage` remembers the last check and notified version.
- `tabs` supports local URL matching and redirects.
- Blocking is active only while a Latent study session is connected and running.
