# Latent Focus extension

Latent Focus connects to **https://latentex.vercel.app/session.html** and locally redirects sites on your block list while a study session is active.

## Install

1. Download the latest ZIP from this repository and extract it.
2. Open `chrome://extensions` and enable **Developer mode**.
3. Select **Load unpacked** and choose the `extension` folder.
4. Open the Latent session page and start a session.

## GitHub update checker

The extension checks the GitHub `extension/manifest.json` version when installed or started, then every six hours. The popup also has a **Check for updates** button. When a newer version is found, a **NEW** badge appears on the Latent toolbar icon and the popup displays the available version.

Choose **Get latest version** to download the repository ZIP. To apply an update to an unpacked extension, extract the ZIP, replace the installed extension folder with the new `extension` folder, then click **Reload** on its card at `chrome://extensions`.

Chrome does not permit an unpacked extension to silently replace its own code from GitHub. This checker detects and announces updates; it does not bypass Chrome's extension installation controls. A Chrome Web Store release is needed for normal automatic extension-code updates.

## Privacy and permissions

- Blocking and URL matching stay on your device.
- The checker makes a read-only request to GitHub for the public extension manifest. The `host_permissions` entry is limited to `raw.githubusercontent.com` for that check.
- `alarms` schedules periodic checks, `storage` remembers the last check and notified version, and the action badge announces new versions.
- `tabs` supports local URL matching and redirects.
- Blocking is active only while a Latent study session is connected and running.
