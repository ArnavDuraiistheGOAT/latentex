# Latent Active Focus Classifier (prototype)

![Demo on synthetic data](docs/demo.gif)

A privacy-first study companion prototype. It compares visible posture, head direction, and
approximate eye direction with a personal baseline, then smooths those observations over time.
These are behavioral estimates, not a measurement of attention, concentration, or learning.

There are two ways to use it:

1. **Study session page** (`docs/session.html`): runs entirely in the browser with your camera.
   It reports baseline-matching behavior, changed visible behavior, tracking-unavailable time,
   and blocked-site time separately. At the end you get a session estimate, graph, selected clips,
   and a time lapse. A temporary recording stays in tab memory for the review; it is not uploaded
   and is discarded when the tab is closed or reloaded.
2. **Python command line**: analyzes a saved video and renders a blurred demo.

## Study session page

Publish it with GitHub Pages: repo **Settings, Pages, Build and deployment, Deploy from a branch**,
choose `main` and the `/docs` folder. Your session page is then at
`https://YOURNAME.github.io/REPO/session.html`.

**Block list.** A web page can't see other tabs, so the block list needs the small browser
extension in `extension/` (Chrome, Edge, Brave). Install steps are in `extension/README.md`.
If your site isn't on `github.io`, edit `matches` in `extension/manifest.json`.

To test locally: `python3 -m http.server -d docs`, then open http://localhost:8000/session.html.

## Python quick start

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py --mock                                # synthetic demo, no video needed
python main.py --video study.mp4 --output output_demo.mp4
```

The first run on a real video downloads MediaPipe's small pose model (needs internet once).
`mediapipe` is pinned to `<=0.10.21` because newer releases removed the `mediapipe.solutions` API.

## Files

| Path | Purpose |
|------|---------|
| `docs/index.html` | Landing page |
| `docs/session.html`, `docs/session.js` | In-browser study session |
| `docs/math.js` | Shared math used by the browser code |
| `extension/` | Optional browser extension that reports the active tab's domain |
| `config.py` | Constants: sampling interval, ROI, HMM matrix, dummy weights |
| `extractors.py` | Video sampling, optical flow, MediaPipe landmarks, desk mask |
| `math_core.py` | Motion energy, head angle, emission probability, HMM step |
| `visualize.py` | Blurred two-panel demo renderer (MP4, GIF fallback) |
| `main.py` | CLI, with `--mock` mode |

## Privacy

The Python pipeline never writes frames to disk or keeps an image history, and its demo output is
blurred. The session page keeps its temporary recording only in the tab's memory, never uploads it, and
erases it when the page is closed or reloaded. Aggregate session summaries and 30-second timeline
buckets are saved locally for the analytics page; camera frames and video are not stored there.
