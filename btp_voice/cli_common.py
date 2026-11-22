"""Shared terminal helpers: runtime setup and the unified text/voice prompt."""
from pathlib import Path
import os
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / '.models'
HUB = MODELS / 'hub'
WHISPER = MODELS / 'whisper'

PROMPT_HELP = ('Type what to annotate (e.g. "two white fish") and press ENTER,\n'
               '  or enter a number (1) to speak the prompt with the microphone.\n'
               '  q = quit')


def configure_runtime(offline=False):
    """Set cache paths/environment before heavy libraries are imported."""
    os.environ.setdefault('HF_HOME', str(MODELS / 'hf_home'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
    os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')     # hide harmless "slow processor" notices
    os.environ.setdefault('TRANSFORMERS_NO_ADVISORY_WARNINGS', '1')
    if offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except (AttributeError, ValueError):
            pass


def classify_prompt(answer):
    """Classify one line typed at the unified prompt.

    Returns ('quit', None), ('voice', None), ('text', prompt) or ('empty', None).
    A bare number (1, 2, 9 ...) always means "use the microphone"; anything else
    is the typed annotation prompt itself.
    """
    answer = (answer or '').strip()
    if not answer:
        return 'empty', None
    lowered = answer.lower()
    if lowered in ('q', 'quit', 'exit', 'stop'):
        return 'quit', None
    if re.fullmatch(r'\d+', answer) or lowered in ('v', 'voice', 'mic', 'microphone', 'speak'):
        return 'voice', None
    return 'text', answer


def ask_prompt(first=True):
    """Ask once on the terminal. Returns ('quit'|'voice'|'text', text_or_None)."""
    if first:
        print('\nHow to give the prompt:\n  ' + PROMPT_HELP)
    while True:
        try:
            answer = input('\nPrompt (text) or 1 for voice > ')
        except EOFError:
            return 'quit', None
        kind, value = classify_prompt(answer)
        if kind == 'empty':
            print('  Nothing entered. Type the objects to annotate, 1 for voice, or q to quit.')
            continue
        if kind == 'text':
            from .prompts import parse_commands
            try:
                parse_commands(value)
            except ValueError as error:
                print(f'  {error}')
                continue
        return kind, value


def choose_prompt_input(args):
    """Backward-compatible entry: decide text vs voice when no --text/--audio/--voice was given.

    Sets args.text or args.voice in place. Returns False if the user quit.
    """
    if getattr(args, 'text', None) is not None or getattr(args, 'audio', None) is not None \
            or getattr(args, 'voice', False):
        return True
    kind, value = ask_prompt()
    if kind == 'quit':
        return False
    if kind == 'voice':
        args.voice = True
    else:
        args.text = value
    return True


def review_transcript(transcript, speech=None):
    """Let the user accept, re-record, or correct a live transcript.

    Returns the final command text, or None to record again.
    """
    for suggestion in (speech.last_result.get('suggestions', []) if speech else []):
        print(f'[speech] Did you mean: "{suggestion}"?')
    try:
        answer = input('ENTER = accept | r = record again | or type a corrected prompt > ').strip()
    except EOFError:
        return transcript
    if answer.lower() in ('r', 'retry', 'again', 'record'):
        return None
    if answer:
        return answer
    return transcript


def open_file(path):
    path = str(Path(path).resolve())
    try:
        if sys.platform == 'win32':
            os.startfile(path)
        else:
            import subprocess
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as error:  # headless servers have no viewer
        print(f'[open] Could not open automatically ({error}). File: {path}')
