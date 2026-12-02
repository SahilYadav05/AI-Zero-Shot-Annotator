"""Local speech-to-text with Faster-Whisper plus a microphone recorder."""
from pathlib import Path
import json
import re
import sys
import time

import numpy as np

from .cli_common import ROOT
from .prompts import COLORS, parse_commands

SAMPLE_RATE = 16000
SETTINGS = ROOT / 'voice-settings.json'
BASE_VOCABULARY = ('fish, white fish, orange fish, yellow fish, goldfish, clownfish, koi, coral, car, cars, '
                   'person, zebra, hippopotamus, bed, ' + ', '.join(COLORS) +
                   ', one, two, three, four, five, leftmost, rightmost, largest, smallest')


def load_audio(path):
    """Read any audio file as mono float32 at 16 kHz."""
    path = Path(path)
    try:
        import soundfile as sf
        samples, rate = sf.read(str(path), dtype='float32', always_2d=True)
        samples = samples.mean(axis=1)
    except Exception:
        return decode_compressed(path)   # webm / ogg from the browser microphone, mp3, m4a
    return resample(samples, rate)


def decode_compressed(path):
    """Decode a compressed audio file to mono float32 at 16 kHz with PyAV.

    faster-whisper's own decode_audio passes av.open(metadata_errors=...), which PyAV 16+ no longer accepts, so
    every browser recording (webm/opus) failed. This works with PyAV 14-19."""
    import av
    chunks = []
    try:
        with av.open(str(path), mode='r') as container:
            stream = next(s for s in container.streams if s.type == 'audio')
            resampler = av.AudioResampler(format='s16', layout='mono', rate=SAMPLE_RATE)
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):        # flush the resampler
                chunks.append(out.to_ndarray().reshape(-1))
    except StopIteration:
        raise ValueError(f'No audio track in {Path(path).name}')
    except Exception:
        from faster_whisper.audio import decode_audio   # older PyAV versions
        return decode_audio(str(path), sampling_rate=SAMPLE_RATE).astype(np.float32)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return (np.concatenate(chunks).astype(np.float32) / 32768.0)


def resample(samples, rate):
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if not rate or rate <= 0:
        raise ValueError(f'Invalid audio sample rate: {rate}')
    if rate != SAMPLE_RATE and len(samples):
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(rate), SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // g, int(rate) // g).astype(np.float32)
    return samples


def normalize(samples):
    """Remove DC offset and bring quiet recordings to a usable level (no clipping)."""
    samples = np.asarray(samples, dtype=np.float32)
    if not len(samples):
        return samples
    samples = samples - float(np.mean(samples))
    peak = float(np.max(np.abs(samples)))
    if peak > 1e-4:
        samples = samples * min(0.9 / peak, 30.0)
    return samples


def whisper_path(model_name, cache_dir, offline=False):
    """Plain local folder for a Faster-Whisper model (no symlinks, so the project can be zipped)."""
    if Path(model_name).is_dir():
        return str(model_name)
    folder = Path(cache_dir) / model_name
    if (folder / 'model.bin').is_file():
        return str(folder)
    if offline:
        raise RuntimeError(f'Whisper model {model_name} is not downloaded. Run: python voice_annotator.py prepare')
    from faster_whisper.utils import download_model
    print(f'[speech] Downloading Whisper {model_name} (first run only)...', flush=True)
    return download_model(model_name, output_dir=str(folder))


class SpeechInput:
    def __init__(self, model_name='small.en', cache_dir=None, offline=False, vocabulary='', device='auto'):
        from faster_whisper import WhisperModel
        cache_dir = Path(cache_dir or ROOT / '.models' / 'whisper')
        cache_dir.mkdir(parents=True, exist_ok=True)
        if device == 'auto':
            try:
                import torch
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            except ImportError:
                device = 'cpu'
        compute = 'float16' if device == 'cuda' else 'int8'
        print(f'[speech] Loading Whisper {model_name} on {device}...', flush=True)
        path = self.path = whisper_path(model_name, cache_dir, offline)
        try:
            self.model = WhisperModel(path, device=device, compute_type=compute)
        except Exception as error:   # e.g. CUDA visible to PyTorch but cuBLAS/cuDNN missing for CTranslate2
            if device == 'cpu':
                raise
            print(f'[speech] GPU speech model unavailable ({error}); using CPU.', flush=True)
            self.model = WhisperModel(path, device='cpu', compute_type='int8')
        self.model_name = model_name
        self.english_only = model_name.endswith('.en')
        self.vocabulary = ', '.join(v for v in [BASE_VOCABULARY, vocabulary.strip()] if v)
        self.last_result = {}

    def transcribe(self, audio):
        """Transcribe a path or a (rate, samples) tuple / float array at 16 kHz."""
        if isinstance(audio, (str, Path)):
            samples = load_audio(audio)
            source = str(audio)
        elif isinstance(audio, tuple):
            rate, samples = audio
            samples = np.asarray(samples)
            if samples.dtype.kind == 'i':
                samples = samples.astype(np.float32) / np.iinfo(samples.dtype).max
            samples = resample(samples, rate)
            source = 'array'
        else:
            samples, source = np.asarray(audio, dtype=np.float32), 'array'
        duration = len(samples) / SAMPLE_RATE
        if duration < 0.3:
            raise ValueError('The recording is too short. Speak for at least half a second.')
        rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
        samples = normalize(samples)
        options = dict(beam_size=5, best_of=5, temperature=[0.0, 0.2, 0.4], vad_filter=True,
                       vad_parameters={'min_silence_duration_ms': 500}, condition_on_previous_text=False,
                       initial_prompt='Annotation commands such as: ' + self.vocabulary + '.')
        if not self.english_only:
            options['language'] = 'en'
        started = time.perf_counter()
        try:
            segments, info = self.model.transcribe(samples, **options)
            segments = list(segments)
        except RuntimeError as error:   # missing CUDA libraries often only show up at the first inference
            if not any(word in str(error).lower() for word in ('cublas', 'cudnn', 'cuda')):
                raise
            print(f'[speech] GPU speech failed ({error}); switching to CPU.', flush=True)
            from faster_whisper import WhisperModel
            self.model = WhisperModel(self.path, device='cpu', compute_type='int8')
            segments, info = self.model.transcribe(samples, **options)
            segments = list(segments)
        if not segments:   # VAD can discard very quiet speech; retry without it
            options['vad_filter'] = False
            segments = list(self.model.transcribe(samples, **options)[0])
        text = ' '.join(s.text.strip() for s in segments).strip()
        text = re.sub(r'^Annotation commands such as:.*$', '', text).strip()
        logprob = float(np.mean([s.avg_logprob for s in segments])) if segments else None
        no_speech = float(np.max([s.no_speech_prob for s in segments])) if segments else 1.0
        suggestions = []
        if re.search(r'\b(?:pieces|peaces|fees|fist|phish)\b', text, re.I):
            suggestions.append(re.sub(r'\b(?:pieces|peaces|fees|fist|phish)\b', 'fish', text, flags=re.I))
        needs_review = not text or (logprob is not None and logprob < -0.8) or no_speech > 0.6
        try:
            parse_commands(text)
            parsed_ok = True
        except ValueError:
            parsed_ok, needs_review = False, True
        self.last_result = {
            'text': text, 'model': self.model_name, 'source': source, 'audio_seconds': round(duration, 2),
            'input_rms': round(rms, 5), 'avg_logprob': logprob, 'no_speech_prob': no_speech,
            'parsed_ok': parsed_ok, 'needs_review': needs_review, 'suggestions': suggestions,
            'alternatives': [], 'seconds': round(time.perf_counter() - started, 2),
        }
        if not text:
            raise ValueError('No speech was recognised. Check the microphone level and speak closer.')
        return text


def _settings():
    try:
        return json.loads(SETTINGS.read_text(encoding='utf-8'))
    except Exception:
        return {}


def _choose_device(sd, mic):
    devices = sd.query_devices()
    if mic is not None:
        if not 0 <= mic < len(devices) or devices[mic]['max_input_channels'] < 1:
            raise ValueError(f'--mic {mic} is not an input device. Run: python voice_annotator.py doctor')
        try:
            SETTINGS.write_text(json.dumps({'mic_name': devices[mic]['name']}), encoding='utf-8')
        except OSError:
            pass
        return mic
    remembered = _settings().get('mic_name')
    if remembered:
        for index, device in enumerate(devices):
            if device['name'] == remembered and device['max_input_channels'] > 0:
                return index
    default = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    if default is not None and default >= 0:
        name = devices[default]['name'].lower()
        if not any(word in name for word in ('stereo mix', 'loopback', 'what u hear', 'virtual')):
            return default
    for index, device in enumerate(devices):
        if device['max_input_channels'] > 0 and 'stereo mix' not in device['name'].lower():
            return index
    raise RuntimeError('No microphone found. Type the prompt instead, or pass --audio FILE.')


def record_audio(path, seconds=8.0, mic=None):
    """Record from the microphone with a live level meter; saves a 16 kHz WAV and returns its path."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as error:
        raise RuntimeError(f'Microphone support unavailable ({error}). Type the prompt or use --audio.')
    import soundfile as sf
    if not 1 <= seconds <= 30:
        raise ValueError('Recording length must be 1-30 seconds.')
    device = _choose_device(sd, mic)
    info = sd.query_devices(device)
    rate = int(info['default_samplerate']) or SAMPLE_RATE
    chunks = []

    def callback(data, frames, timing, status):
        chunks.append(data.copy())

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sd.InputStream(device=device, channels=1, samplerate=rate, dtype='float32', callback=callback):
        time.sleep(0.15)
        chunks.clear()
        print(f'[microphone] {info["name"]}\n RECORDING {seconds:.0f}s - speak now (Ctrl+C to stop)', flush=True)
        started = time.time()
        try:
            while time.time() - started < seconds:
                time.sleep(0.1)
                level = float(np.sqrt(np.mean(np.square(chunks[-1])))) if chunks else 0.0
                bar = '#' * min(30, int(level * 300))
                sys.stdout.write(f'\r  level |{bar:<30}| {seconds - (time.time() - started):4.1f}s left ')
                sys.stdout.flush()
        except KeyboardInterrupt:
            print('\n[microphone] Stopped early.')
    print()
    samples = np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.float32)
    if not len(samples) or float(np.max(np.abs(samples))) < 0.003:
        print('[microphone] Very low input level - check the microphone/volume (python voice_annotator.py doctor).')
    samples = resample(samples, rate)
    sf.write(str(path), samples, SAMPLE_RATE)
    return path
