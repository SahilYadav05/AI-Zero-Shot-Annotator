# Live demo website

One page, served by a local FastAPI server: choose an example or upload an image or video, type or speak a prompt,
and get masks, tracks, the self-correction log and a ZIP of labels. API docs are at `/api/docs`.

## Run it

```powershell
.\.venv\Scripts\python.exe web\server.py
```

On Windows you can instead double-click `run_demo.bat` in the project folder, which starts the server and opens the
page. Open http://127.0.0.1:8000. The first annotation loads the models onto the GPU (about 30 s); later images take
2–4 s. Video runs as a background job with live progress. One job uses the GPU at a time; others wait in a queue.
The models stay on the GPU until the server is stopped (Ctrl+C in its terminal).

Options: `--port 8000`, `--host 0.0.0.0` (to open it from a phone on the same Wi‑Fi at `http://<laptop-ip>:8000`).

VS Code's Live Server is not enough: it only serves static files and cannot run the models.

## Live mode (camera)

Choose **Live**, press **Start camera**, and type what to look for ("pen", "cup", "white fish"); the prompt can be
changed while it runs. The browser sends one frame at a time (at most 640 px wide) to `POST /api/live/frame`, which
annotates it in memory and returns outlines; the next frame goes as soon as the answer arrives. On the RTX 3050 this
gives about 1 update per second (about 0.85 s of GPU time per frame). IDs are kept between frames by matching boxes
(overlap, then centre distance), with a short memory for objects missed in a frame; this is per-frame detection, not
the SAM 2 video tracker used in Video mode, so fast objects can change ID.

- **Example video** as the source plays a demo clip as a simulated camera, useful as a fallback or without a webcam.
- **Show the analysed frame** puts the exact frame that was analysed under the outlines, so they line up even on fast
  motion; turned off, outlines are drawn on the smooth live video and trail moving objects slightly.
- Browsers open the camera only on `localhost` or `https`. From a phone on the same Wi‑Fi (`http://<laptop-ip>`) the
  camera is blocked; the Cloudflare tunnel link below is `https`, so it works there.
- While an image or video job is running, live frames are refused (409) and the page shows "GPU busy" until it ends;
  its "Stop the other job" link cancels it (`POST /api/jobs/cancel`). A running video job also has a Cancel button,
  and closing or reloading the page cancels its own job.

## Showing it to others

| Option | How |
|---|---|
| Laptop + projector (recommended) | run as above |
| Phones on the same Wi‑Fi | `--host 0.0.0.0`, allow Python through Windows Firewall |
| Temporary public link | install `cloudflared`, run `cloudflared tunnel --url http://localhost:8000` while the server runs |

## Files

| File | What it is |
|---|---|
| `server.py` | FastAPI app: REST API (incl. live frames), GPU job queue, static files |
| `static/index.html`, `static/js/demo.js`, `static/css/demo.css` | The demo page |
| `static/css/site.css`, `static/js/site.js` | Shared styles and light/dark theme |
| `examples/`, `make_examples.py` | The 12 example images and their tested prompts; the script re-creates the MUOT-3M frames (not committed) |

Uploads and results go to `outputs/site/` (not part of the repository).
