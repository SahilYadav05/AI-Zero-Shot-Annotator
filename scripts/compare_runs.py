"""Before/after tables from saved evaluation runs (no models).

    python scripts/compare_runs.py --baseline outputs/eval/<run> [...] --corrected outputs/eval/<run> [...] \
        --out docs/RESULTS_TABLES.md

Rows are joined on (clip, prompt). Each clip's split (dev / test) comes from scripts/evaluate.py.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from btp_voice.evaluation import summarize   # noqa: E402
from evaluate import SPLITS                   # noqa: E402

METRICS = ['precision', 'recall', 'f1', 'mean_iou', 'mota', 'idf1', 'id_switches']


def load(runs):
    rows = {}
    for run in runs:
        for row in json.loads((Path(run) / 'results.json').read_text(encoding='utf-8'))['rows']:
            rows[(row['clip'], row['prompt'])] = row
    return rows


def split_of(clip):
    return next((name for name, clips in SPLITS.items() if clip in clips), 'other')


def fmt(value):
    return f'{value:.3f}' if isinstance(value, float) else str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', nargs='+', required=True)
    parser.add_argument('--corrected', nargs='+', required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    before, after = load(args.baseline), load(args.corrected)
    keys = sorted(set(before) & set(after), key=lambda k: (split_of(k[0]) != 'test', k))
    lines = ['| split | clip | prompt | F1 before | F1 after | Δ F1 | precision | recall | IDF1 | ID sw. |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for key in keys:
        b, a = before[key], after[key]
        lines.append(f"| {split_of(key[0])} | {key[0]} | {key[1]} | {fmt(b['f1'])} | {fmt(a['f1'])} | "
                     f"{a['f1'] - b['f1']:+.3f} | {fmt(b['precision'])} → {fmt(a['precision'])} | "
                     f"{fmt(b['recall'])} → {fmt(a['recall'])} | {fmt(b['idf1'])} → {fmt(a['idf1'])} | "
                     f"{b['id_switches']} → {a['id_switches']} |")
    lines += ['', '| split | runs | F1 before | F1 after | precision | recall | mean IoU | MOTA | ID switches |',
              '|---|---|---|---|---|---|---|---|---|']
    for split in ('dev', 'test'):
        group = [k for k in keys if split_of(k[0]) == split]
        if not group:
            continue
        for label, subset in ((split, group),
                              (split + ' (own clips)', [k for k in group if not k[0].startswith('fraunhofer')]),
                              (split + ' (Fraunhofer)', [k for k in group if k[0].startswith('fraunhofer')])):
            if not subset:
                continue
            sb, sa = summarize([before[k] for k in subset]), summarize([after[k] for k in subset])
            lines.append(f"| {label} | {len(subset)} | {fmt(sb['f1'])} | {fmt(sa['f1'])} | "
                         f"{fmt(sb['precision'])} → {fmt(sa['precision'])} | {fmt(sb['recall'])} → {fmt(sa['recall'])} | "
                         f"{fmt(sb['mean_iou'])} → {fmt(sa['mean_iou'])} | {fmt(sb['mota'])} → {fmt(sa['mota'])} | "
                         f"{sb['id_switches']} → {sa['id_switches']} |")
    text = '\n'.join(lines) + '\n'
    print(text)
    if args.out:
        args.out.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
