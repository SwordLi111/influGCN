#!/usr/bin/env python
"""Aggregate results/<tag>/seed*.json into mean ± std tables (markdown).

    python summarize_crossvar.py            # all tags
    python summarize_crossvar.py --last     # report last victim epoch instead of the val-selected one
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

METRICS = ['clean_mae', 'clean_rmse', 'atk_mae', 'drift_mae']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    ap.add_argument('--last', action='store_true')
    ap.add_argument('--filter', default='', help='substring the tag must contain')
    args = ap.parse_args()
    which = 'last' if args.last else 'selected'

    rows = defaultdict(lambda: defaultdict(list))  # (victim, tag, kind) -> metric -> values
    seeds = defaultdict(set)
    for path in sorted(glob.glob(os.path.join(args.root, '*', 'seed*.json'))):
        r = json.load(open(path))
        if args.filter not in r['tag'] or r['tag'].startswith('smoke'):
            continue
        for key, res in r['stage2'].items():
            victim, kind = key.split('/')
            for m in METRICS:
                if m in res[which]:
                    rows[(victim, r['tag'], kind)][m].append(res[which][m])
            seeds[(victim, r['tag'], kind)].add(r['seed'])

    print(f'Victim epoch: {which} ({"min clean val MAE" if which == "selected" else "final"}); units: z-score σ\n')
    for victim in sorted({k[0] for k in rows}):
        print(f'### Victim: {victim}\n')
        print('| setting | victim data | n | ' + ' | '.join(METRICS) + ' |')
        print('|---|---|---|' + '---|' * len(METRICS))
        for (v, tag, kind) in sorted(k for k in rows if k[0] == victim):
            cells = []
            for m in METRICS:
                x = np.array(rows[(v, tag, kind)][m])
                cells.append(f'{x.mean():.4f} ± {x.std():.4f}' if len(x) else '-')
            print(f'| {tag} | {kind} | {len(seeds[(v, tag, kind)])} | ' + ' | '.join(cells) + ' |')
        print()


if __name__ == '__main__':
    main()
