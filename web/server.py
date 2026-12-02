"""Web server for the AI Zero-Shot Annotator live demo (page + REST API).

    .\\.venv\\Scripts\\python.exe web\\server.py            ->  http://127.0.0.1:8000
    .\\.venv\\Scripts\\python.exe web\\server.py --host 0.0.0.0 --port 8000   (other devices on your network)

Design
  * One GPU worker thread runs every model job (image, video, transcription) from a queue, so jobs never compete
    for GPU memory; models load once, on first use.
  * Images are answered when their job finishes; videos return a job id at once and report progress
    (GET /api/jobs/{id}).
  * Uploads get random names under outputs/site/uploads and are deleted when their job ends (the run folder keeps
    what it needs). Only run folders and the example media are served as files. API docs: /api/docs.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import json
import queue
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.cli_common import configure_runtime, HUB, WHISPER  # noqa: E402

configure_runtime()

import uvicorn                                                          # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile     # noqa: E402
from fastapi.exceptions import RequestValidationError                  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles                            # noqa: E402
from pydantic import BaseModel                                         # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

STATIC = Path(__file__).with_name('static')
OUTPUT = ROOT / 'outputs' / 'site'
UPLOADS = OUTPUT / 'uploads'
RUNS = OUTPUT / 'runs'
MEDIA = {'images': Path(__file__).with_name('examples'), 'videos': ROOT / 'demo_videos'}
IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
VIDEO_TYPES = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
AUDIO_TYPES = {'.wav', '.webm', '.ogg', '.mp3', '.m4a', '.flac'}
LIMITS = {'image': 25 << 20, 'video': 300 << 20, 'audio': 20 << 20}
LIVE_MAX_BYTES = 4 << 20                    # one camera frame (JPEG)
LIVE_MAX_SIDE = 960

app = FastAPI(title='AI Zero-Shot Annotator', docs_url='/api/docs', redoc_url=None)


# ====================================================================== GPU worker
class JobCancelled(Exception):
    """Raised inside a job's progress callback once the job has been cancelled."""


class Job:
    def __init__(self, kind, fn):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.fn = kind, fn
        self.state, self.progress, self.message = 'queued', 0.0, 'Waiting for the GPU'
        self.result, self.error = None, None
        self.created, self.started, self.finished = time.time(), None, None
        self.done = threading.Event()
        self.cleanup = []
        self.cancelled = False

    def update(self, fraction, message=None):
        # Progress reports double as cancellation points: a video job stops at its next frame. (The
        # self-correction pass reports no progress, so a job cancelled there ends when that pass ends.)
        if self.cancelled:
            raise JobCancelled()
        self.progress = max(0.0, min(1.0, float(fraction)))
        if message:
            self.message = message

    def public(self):
        return {'id': self.id, 'kind': self.kind, 'state': self.state, 'progress': round(self.progress, 3),
                'message': self.message, 'result': self.result, 'error': self.error,
                'queued_seconds': round((self.started or time.time()) - self.created, 1),
                'elapsed_seconds': round((self.finished or time.time()) - self.started, 1) if self.started else 0}


JOBS, WORK = {}, queue.Queue()
MODELS = {}
LOCK = threading.Lock()                     # guards JOBS (request threads) and the worker start
WORKER = None


def worker():
    while True:
        job = WORK.get()
        job.state, job.started, job.message = 'running', time.time(), 'Starting'
        try:
            if job.cancelled:                                        # cancelled while it waited in the queue
                raise JobCancelled()
            job.result = job.fn(job)
            job.state, job.progress, job.message = 'done', 1.0, 'Done'
        except JobCancelled:
            job.state, job.message = 'cancelled', 'Cancelled'
        except Exception as error:                                   # report, keep the worker alive
            job.state, job.error = 'failed', f'{type(error).__name__}: {error}'
            job.message = 'Failed'
            traceback.print_exc()
        finally:
            job.finished = time.time()
            for path in job.cleanup:                                 # uploaded input, no longer needed
                Path(path).unlink(missing_ok=True)
            job.done.set()


def submit(kind, fn, cleanup=()):
    """Queue a job for the GPU worker (started on first use, so any ASGI launcher works)."""
    global WORKER
    job = Job(kind, fn)
    job.cleanup = list(cleanup)
    with LOCK:
        if WORKER is None or not WORKER.is_alive():
            WORKER = threading.Thread(target=worker, daemon=True, name='gpu-worker')
            WORKER.start()
        now = time.time()
        for old in [j for j in JOBS.values() if j.finished and (now - j.finished > 3600 or j.kind == 'live')]:
            JOBS.pop(old.id, None)                                   # forget jobs older than an hour
        JOBS[job.id] = job
    WORK.put(job)
    return job


def engine(detector='tiny'):
    from btp_voice.annotation import Annotator
    key = ('engine', detector)
    if key not in MODELS:
        MODELS[key] = Annotator(HUB, 'auto', False, detector, 'tiny')
    return MODELS[key]


def tracker():
    from btp_voice.video import SamVideoTracker
    if 'tracker' not in MODELS:
        MODELS['tracker'] = SamVideoTracker(HUB, engine().device, False, 'tiny')
    return MODELS['tracker']


def speech():
    from btp_voice.speech import SpeechInput
    if 'speech' not in MODELS:
        MODELS['speech'] = SpeechInput('small.en', WHISPER)
    return MODELS['speech']


# ====================================================================== helpers
def understood(text):
    """Parsed requests for the UI; raises HTTP 422 with the parser's explanation."""
    from btp_voice.prompts import parse_commands
    from btp_voice.species import species_of
    try:
        queries = parse_commands(text)
    except ValueError as error:
        raise HTTPException(422, str(error))
    rows = []
    for q in queries:
        species = species_of(q)
        rows.append({'label': q.label, 'object': q.object_name, 'colors': q.colors, 'color_mode': q.color_mode,
                     'quantity': q.quantity, 'selection': q.selection,
                     'species': species[0] if species else None, 'tracked_as': species[1] if species else None})
    return queries, rows


def save_upload(upload, kind, allowed):
    suffix = Path(upload.filename or '').suffix.lower()
    if suffix not in allowed:
        raise HTTPException(415, f'Unsupported {kind} type "{suffix or "?"}". Use: {", ".join(sorted(allowed))}')
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f'{uuid.uuid4().hex}{suffix}'
    size = 0
    with open(path, 'wb') as handle:
        while chunk := upload.file.read(1 << 20):
            size += len(chunk)
            if size > LIMITS[kind]:
                handle.close()
                path.unlink(missing_ok=True)
                raise HTTPException(413, f'{kind.capitalize()} is larger than {LIMITS[kind] >> 20} MB.')
            handle.write(chunk)
    return path


def media_path(kind, name):
    folder = MEDIA[kind]
    path = (folder / name).resolve()
    if path.parent != folder.resolve() or not path.is_file():
        raise HTTPException(404, f'No {kind[:-1]} called "{name}".')
    return path


def input_file(upload, example, kind, allowed):
    """(path, uploaded?) for an uploaded file or a named example."""
    if upload is not None and upload.filename:
        return save_upload(upload, kind, allowed), True
    if example:
        return media_path(kind + 's', example), False
    raise HTTPException(400, f'Upload a {kind} or choose an example.')


def url(path):
    return '/runs/' + Path(path).resolve().relative_to(RUNS.resolve()).as_posix()


def new_run(prefix):
    folder = RUNS / f"{time.strftime('%Y%m%d_%H%M%S')}_{prefix}_{uuid.uuid4().hex[:6]}"
    folder.mkdir(parents=True)
    return folder


# ====================================================================== API
@app.get('/api/status')
def status():
    import torch
    cuda = torch.cuda.is_available()
    return {'device': 'cuda' if cuda else 'cpu', 'gpu': torch.cuda.get_device_name(0) if cuda else None,
            'models_loaded': sorted({k if isinstance(k, str) else k[0] for k in list(MODELS)}),
            'queue': WORK.qsize(), 'running': sum(j.state == 'running' for j in list(JOBS.values()))}


@app.get('/api/examples')
def examples():
    out = {}
    for kind, folder in MEDIA.items():
        items = []
        try:
            sources = json.loads((folder / 'sources.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            sources = []
        for s in sources:
            if (folder / s['file']).exists():
                items.append({'file': s['file'], 'url': f'/media/{kind}/{s["file"]}', 'prompts': s.get('suggested_prompts', []),
                              'note': s.get('note', ''), 'license': s.get('license', ''),
                              'showcase': s.get('showcase', ''),
                              'seconds': s.get('demo_seconds'), 'stride': s.get('demo_stride')})
        out[kind] = items
    return out


class ParseRequest(BaseModel):
    prompt: str


@app.post('/api/parse')
def parse(request: ParseRequest):
    _, rows = understood(request.prompt)
    return {'requests': rows}


@app.post('/api/transcribe')
def transcribe(audio: UploadFile = File(...)):
    path = save_upload(audio, 'audio', AUDIO_TYPES)

    def run(job):
        job.update(0.2, 'Transcribing with Whisper')
        text = speech().transcribe(str(path))
        info = speech().last_result or {}
        return {'text': text, 'avg_logprob': info.get('avg_logprob')}

    job = submit('transcribe', run, cleanup=[path])
    job.done.wait()
    if job.state == 'failed':
        raise HTTPException(500, job.error)
    if job.state == 'cancelled':
        raise HTTPException(409, 'The job was cancelled.')
    return job.result


@app.post('/api/annotate/image')
def annotate_image(prompt: str = Form(...), example: str = Form(''), detector: str = Form('tiny'),
                   box_threshold: float = Form(0.25), file: UploadFile | None = File(None)):
    queries, rows = understood(prompt)
    if detector not in ('tiny', 'base'):
        raise HTTPException(422, 'detector must be tiny or base')
    source, uploaded = input_file(file, example, 'image', IMAGE_TYPES)

    def run(job):
        from btp_voice.annotation import annotate_requests, combined_query
        from btp_voice.exports import export_result, zip_folder
        from PIL import Image
        job.update(0.1, 'Loading models' if ('engine', detector) not in MODELS else 'Detecting')
        model = engine(detector)
        job.update(0.4, 'Detecting, segmenting and checking colours')
        started = time.perf_counter()
        image, instances, metrics = annotate_requests(model, source, queries,
                                                      box_threshold=min(0.6, max(0.1, box_threshold)))
        seconds = time.perf_counter() - started
        folder = new_run('image')
        metrics['parsed_requests'] = [asdict(q) for q in queries]
        preview = export_result(folder, image, instances, combined_query(queries, prompt), metrics,
                                Path(source).name, queries)
        Image.open(source).convert('RGB').save(folder / 'input.jpg', quality=92)
        archive = zip_folder(folder)
        objects = [{'n': i + 1, 'label': it['label'], 'score': round(it['score'], 3),
                    'box': [round(v) for v in it['box']], 'area': int(it['area']),
                    'colour_evidence': {c: d['evidence'] for c, d in it.get('color_check', {}).items()
                                        if not c.startswith('_')}}
                   for i, it in enumerate(instances)]
        return {'understood': rows, 'objects': objects, 'requests': metrics['requests'],
                'image_url': url(preview), 'input_url': url(folder / 'input.jpg'), 'zip_url': url(archive),
                'seconds': round(seconds, 2), 'device': model.device, 'size': metrics['image_size']}

    job = submit('image', run, cleanup=[source] if uploaded else [])
    job.done.wait()
    if job.state == 'failed':
        raise HTTPException(500, job.error)
    if job.state == 'cancelled':
        raise HTTPException(409, 'The job was cancelled.')
    return job.result


def mask_polygons(mask, epsilon=1.5, min_area=12):
    """Outer contours of a boolean mask as [[x, y], ...] lists (simplified) for drawing in the browser."""
    import cv2
    import numpy as np
    contours, _ = cv2.findContours(np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(points) >= 3:
            polygons.append(points.tolist())
    return polygons


@app.post('/api/live/frame')
def live_frame(prompt: str = Form(...), box_threshold: float = Form(0.3), frame: UploadFile = File(...)):
    """Annotate one camera frame in memory (nothing is saved) and return outlines for an overlay.

    Live frames share the GPU worker with the other jobs. While a video job is queued or running the request is
    refused with 409 at once, so the camera loop never stalls behind a job that takes minutes."""
    import io
    from PIL import Image, UnidentifiedImageError
    queries, rows = understood(prompt)
    with LOCK:
        busy = any(j.kind != 'live' and (j.state == 'running' or (j.state == 'queued' and not j.cancelled))
                   for j in JOBS.values())
    if busy:
        raise HTTPException(409, 'The GPU is busy with another job; live mode resumes when it finishes.')
    data = frame.file.read(LIVE_MAX_BYTES + 1)
    if len(data) > LIVE_MAX_BYTES:
        raise HTTPException(413, 'Frame is too large.')
    try:
        image = Image.open(io.BytesIO(data)).convert('RGB')
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, 'The frame is not an image.')
    image.thumbnail((LIVE_MAX_SIDE, LIVE_MAX_SIDE))

    def run(job):
        from btp_voice.annotation import annotate_requests
        model = engine('tiny')
        started = time.perf_counter()
        _, instances, metrics = annotate_requests(model, image, queries, box_threshold=min(0.6, max(0.1, box_threshold)))
        objects = [{'label': it['label'], 'score': round(it['score'], 3), 'box': [round(v, 1) for v in it['box']],
                    'polygons': mask_polygons(it['mask'])} for it in instances]
        return {'objects': objects, 'size': list(image.size), 'understood': rows,
                'shortfalls': [r['quantity_shortfall'] for r in metrics['requests']],
                'ms': round((time.perf_counter() - started) * 1000)}

    job = submit('live', run)
    job.done.wait()
    if job.state == 'failed':
        raise HTTPException(500, job.error)
    if job.state == 'cancelled':
        raise HTTPException(409, 'The job was cancelled.')
    return job.result


@app.post('/api/annotate/video')
def annotate_video(prompt: str = Form(...), example: str = Form(''), seconds: float = Form(4.0),
                   stride: int = Form(2), self_correct: bool = Form(True), file: UploadFile | None = File(None)):
    queries, rows = understood(prompt)
    source, uploaded = input_file(file, example, 'video', VIDEO_TYPES)
    seconds = min(30.0, max(1.0, seconds))
    stride = min(10, max(1, stride))
    species = any(r['species'] for r in rows)
    corrected = self_correct or species

    def run(job):
        from btp_voice.exports import zip_folder
        from btp_voice.video import annotate_video as plain_video, inspect_video
        info = inspect_video(source)
        job.update(0.02, 'Loading models' if 'tracker' not in MODELS else 'Tracking')
        model, sam = engine(), tracker()
        folder = new_run('video')
        settings = dict(stride=stride, duration=seconds, max_side=960, detect_every=10, max_tracks=40,
                        save_masks=False, save_frames=False,
                        progress=lambda f, m: job.update(0.05 + (0.8 if corrected else 0.9) * f, 'Tracking: ' + m))
        started = time.perf_counter()
        if corrected:
            from btp_voice.selfcorrect import annotate_video_corrected
            # Pass 2 has no fine-grained progress: show the stage.
            original = settings['progress']

            def progress(f, m):
                original(f, m)
                if f >= 1.0:
                    job.update(0.88, 'Self-correcting whole tracks')
            settings['progress'] = progress
            path, report = annotate_video_corrected(source, folder, queries, model, sam, **settings)
        else:
            path, report = plain_video(source, folder, queries, model, sam, **settings)
        job.update(0.97, 'Packaging results')
        archive = zip_folder(folder)
        sc = report.get('self_correction', {})
        log = [{k: v for k, v in e.items() if k in ('type', 'track', 'reason', 'request', 'frames_added', 'kept',
                                                       'merged', 'object_score', 'median_rank', 'vote')}
               for e in sc.get('log', [])][:200]
        raw_path, raw_tracks = folder / 'raw_annotated.mp4', None
        if corrected and (folder / 'raw_video.json').exists():
            raw_tracks = len(json.loads((folder / 'raw_video.json').read_text(encoding='utf-8')).get('tracks', []))
        return {'understood': rows, 'self_corrected': corrected,
                'raw_video_url': url(raw_path) if corrected and raw_path.exists() else None, 'raw_tracks': raw_tracks,
                'video_url': url(path), 'poster_url': url(folder / 'first_frame.jpg') if (folder / 'first_frame.jpg').exists() else None,
                'zip_url': url(archive),
                'tracks': [{'id': t['track_id'], 'label': t['label'], 'visible_frames': t.get('visible_frames', 0)}
                           for t in report['tracks']],
                'processed_frames': report['processed_frames'], 'source': {k: info[k] for k in ('width', 'height', 'fps')},
                'seconds': round(time.perf_counter() - started, 1), 'stride': stride,
                'correction_summary': sc.get('summary', {}), 'correction_log': log,
                'shortfalls': report.get('quantity_shortfalls', {})}

    job = submit('video', run, cleanup=[source] if uploaded else [])
    return {'job': job.id}


@app.get('/api/jobs/{job_id}')
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, 'Unknown job (finished jobs are kept for an hour).')
    return job.public()


@app.post('/api/jobs/cancel')
def cancel_jobs(job: str = Form('')):
    """Cancel one job by id, or with no id every queued or running image/video job (frees the GPU for live mode)."""
    with LOCK:
        targets = [JOBS[job]] if job in JOBS else [] if job else \
            [j for j in JOBS.values() if j.kind != 'live' and j.state in ('queued', 'running')]
    for j in targets:
        if j.state in ('queued', 'running'):
            j.cancelled, j.message = True, 'Cancelling'
    return {'cancelled': len(targets)}


@app.get('/runs/{path:path}')
def run_file(path: str):
    target = (RUNS / path).resolve()
    if RUNS.resolve() not in target.parents or not target.is_file():
        raise HTTPException(404)
    return FileResponse(target)


@app.get('/media/{kind}/{name}')
def media(kind: str, name: str):
    if kind not in MEDIA:
        raise HTTPException(404)
    return FileResponse(media_path(kind, name))


@app.get('/demo')
def demo_page():
    return RedirectResponse('/')


@app.exception_handler(StarletteHTTPException)                      # also covers static-file 404s
def http_error(request, error):
    return JSONResponse({'error': error.detail}, status_code=error.status_code)


@app.exception_handler(RequestValidationError)
def validation_error(request, error):
    problems = '; '.join(f"{'.'.join(str(p) for p in e['loc'][1:]) or 'request'}: {e['msg']}" for e in error.errors())
    return JSONResponse({'error': f'Invalid request - {problems}'}, status_code=422)


class SiteFiles(StaticFiles):
    """The page's own files: browsers must re-check them on every load (no-cache still allows a quick 304),
    so an updated script or stylesheet is never replaced by a stale cached copy."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers['Cache-Control'] = 'no-cache'
        return response


app.mount('/', SiteFiles(directory=STATIC, html=True), name='site')


def main():
    parser = argparse.ArgumentParser(description='Live demo of the annotator.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    for folder in (UPLOADS, RUNS):
        folder.mkdir(parents=True, exist_ok=True)
    print(f'AI Zero-Shot Annotator site: http://{"127.0.0.1" if args.host == "0.0.0.0" else args.host}:{args.port}')
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    main()
