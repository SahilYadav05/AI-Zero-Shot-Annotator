"""Wait until the NVIDIA GPU has cooled down (used between long evaluation runs).

    python scripts/wait_cool.py --below 70 --max-wait 900
"""
import argparse
import shutil
import subprocess
import time


def temperature():
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    try:
        out = subprocess.run([exe, '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True,
                             text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--below', type=int, default=70)
    parser.add_argument('--max-wait', type=int, default=900, help='Give up waiting after this many seconds.')
    args = parser.parse_args()
    started = time.time()
    while True:
        temp = temperature()
        if temp is None or temp < args.below:
            print(f'[cool] GPU {temp} C - continuing', flush=True)
            return
        if time.time() - started > args.max_wait:
            print(f'[cool] still {temp} C after {args.max_wait}s - continuing anyway', flush=True)
            return
        print(f'[cool] GPU {temp} C, waiting...', flush=True)
        time.sleep(30)


if __name__ == '__main__':
    main()
