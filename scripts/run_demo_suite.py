"""Run every demo image with its suggested prompts and build one overview sheet.

    python scripts/run_demo_suite.py                 # all images, first two prompts each
    python scripts/run_demo_suite.py --all-prompts   # every suggested prompt

Output: outputs/demo_suite/<timestamp>/ with one folder per run, summary.json and overview.jpg.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.cli_common import configure_runtime, HUB  # noqa: E402

configure_runtime()

from PIL import Image, ImageDraw  # noqa: E402
from btp_voice.annotation import Annotator, annotate_requests, combined_query  # noqa: E402
from btp_voice.exports import export_result, _font  # noqa: E402
from btp_voice.prompts import parse_commands  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--all-prompts', action='store_true')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    sources = json.loads((ROOT / 'demo_images' / 'sources.json').read_text())
    out = ROOT / 'outputs' / 'demo_suite' / time.strftime('%Y%m%d_%H%M%S')
    engine = Annotator(HUB, args.device)
    results, tiles = [], []
    for source in sources:
        image_path = ROOT / 'demo_images' / source['file']
        prompts = source['suggested_prompts'] if args.all_prompts else source['suggested_prompts'][:2]
        cache = {}
        for prompt in prompts:
            queries = parse_commands(prompt)
            started = time.perf_counter()
            image, instances, metrics = annotate_requests(engine, image_path, queries, cache=cache)
            seconds = time.perf_counter() - started
            folder = out / f'{image_path.stem}__{prompt.replace(" ", "_")}'
            preview = export_result(folder, image, instances, combined_query(queries, prompt), metrics, image_path,
                                    queries)
            print(f'{source["file"]:34} {prompt:28} -> {len(instances):2d} object(s)  {seconds:5.1f}s')
            results.append({'image': source['file'], 'prompt': prompt, 'objects': len(instances),
                            'seconds': round(seconds, 2), 'folder': str(folder.relative_to(ROOT))})
            tile = Image.open(preview).convert('RGB')
            tile.thumbnail((480, 360))
            canvas = Image.new('RGB', (480, 390), (20, 20, 20))
            canvas.paste(tile, ((480 - tile.width) // 2, 30))
            ImageDraw.Draw(canvas).text((6, 6), f'"{prompt}" -> {len(instances)}  ({source["file"]})',
                                        fill=(255, 255, 255), font=_font(14))
            tiles.append(canvas)
    columns = 4
    sheet = Image.new('RGB', (480 * columns, 390 * ((len(tiles) + columns - 1) // columns)), (20, 20, 20))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 480, (index // columns) * 390))
    sheet.save(out / 'overview.jpg', quality=88)
    (out / 'summary.json').write_text(json.dumps(results, indent=2))
    print(f'\nOverview: {out / "overview.jpg"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
