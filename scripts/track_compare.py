"""Tabulate run2 tracking variants (scripts/track_e2e.sh): per set and variant, instance recall,
leaked share of logo pixels, over-masked pixels, false positives, mask flicker and frame time.

Usage: python scripts/track_compare.py data/runs/track-NAME [--rows all,curved,...] [--md OUT]
"""
import argparse
import json
import statistics
from pathlib import Path


def frame_times(run: Path):
    ms = []
    for t in sorted(run.glob('clip_*/timing.json')):
        ms += json.loads(t.read_text())['per_frame_ms']
    return ms


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--rows', default='all')
    ap.add_argument('--md', type=Path)
    a = ap.parse_args()
    variants = sorted(p for p in a.root.iterdir() if p.is_dir())
    sets = sorted({s.name for v in variants for s in v.iterdir() if s.is_dir() and not s.name.endswith('-eval')})
    out = []
    for row in a.rows.split(','):
        for s in sets:
            out.append(f'\n### {s} ({row})\n')
            out.append('| variant | recall | leaked px | over px / logo px | FP | flicker IoU | ms/frame mean | p90 | p99 |')
            out.append('|---|---|---|---|---|---|---|---|---|')
            for v in variants:
                m = v / f'{s}-eval' / 'metrics.json'
                if not m.exists():
                    continue
                r = json.loads(m.read_text())['rows'].get(row)
                if not r:
                    continue
                ms = frame_times(v / s)
                rec = r['tp'] / max(1, r['tp'] + r['fn_'])
                leak = r['leaked_px'] / max(1, r['sil_px'])
                over = r['over_px'] / max(1, r['sil_px'])
                fl = r['flicker_iou_sum'] / max(1, r['flicker_n'])
                out.append(f"| {v.name} | {rec:.1%} | {leak:.1%} | {over:.2f} | {r['fp']} | {fl:.3f} | "
                           f"{statistics.mean(ms) if ms else float('nan'):.1f} | {pct(ms, .9):.1f} | {pct(ms, .99):.1f} |")
    text = '\n'.join(out)
    print(text)
    if a.md:
        a.md.write_text(text + '\n')


if __name__ == '__main__':
    main()
