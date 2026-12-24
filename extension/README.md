# Latent Focus extension

The Chrome/Edge/Brave extension connects to the deployed Latent study session at **https://latentex.vercel.app/session.html**.

While a study session is running, it checks the block list stored by that session locally in your browser and redirects matching sites to the movement-break page at **https://latentex.vercel.app/exercise.html**. The session is told when a blocked page is active so that blocked time is treated correctly. Closing or stopping the study session lifts blocking.

## Install or update

1. Download the latest repository ZIP from GitHub and extract it.
2. Open `chrome://extensions` (or `edge://extensions`) and enable **Developer mode**.
3. If an older Latent Focus extension is installed, remove it.
4. Choose **Load unpacked** and select the `extension` folder from the newly extracted repository.
5. Open **https://latentex.vercel.app/session.html**, add your block-list entries, and start a study session.
6. Click the Latent toolbar icon. It should show the active session and your block-rule count.

If you already use the unpacked extension, replace its files with the latest `extension` folder, click **Reload** on its card in `chrome://extensions`, and reload the Latent session page.

## Notes

- Works in Chrome, Edge, and Brave. It is not packaged for the Chrome Web Store.
- The extension uses the `tabs` permission to compare open page URLs against your rules and redirect matching tabs.
- URL matching and the block list stay on your device. The extension does not send browsing history to a server.
- Blocking is active only while the Latent study session is connected and running.
