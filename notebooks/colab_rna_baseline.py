#!/usr/bin/env python3
"""
Colab-friendly baseline for Stanford RNA 3D Folding competitions.

Usage in Colab:
1. Upload `test_sequences.csv` to working directory (or use sample provided).
2. Run this script to produce `submission.csv`.

This baseline: for sequences without templates, generates simple helical coordinates
and produces 5 slightly different noisy variants per sequence to satisfy
best-of-5 evaluation. Template retrieval and ML refinement hooks are provided
as placeholders for later extension.
"""
import os
import csv
import math
import random
import argparse
from typing import List, Tuple

import pandas as pd
import numpy as np

# optional refinement hooks
from refinement import refine_with_ribonanza, refine_with_e3nn


def parse_test_sequences(path: str):
    df = pd.read_csv(path)
    records = []  # list of (seq_id, resnames:list[str], resids:list[int])

    if 'sequence' in df.columns:
        for _, row in df.iterrows():
            seq_id = str(row['ID']) if 'ID' in row else str(row.get('id', 'seq'))
            seq = str(row['sequence']).strip()
            resnames = list(seq)
            resids = list(range(1, len(seq) + 1))
            records.append((seq_id, resnames, resids))
    elif {'resname', 'resid', 'ID'}.issubset(set(df.columns)):
        for seq_id, g in df.groupby('ID'):
            res = g.sort_values('resid')
            resnames = list(res['resname'].astype(str))
            resids = list(res['resid'].astype(int))
            records.append((seq_id, resnames, resids))
    else:
        raise ValueError('Unrecognized test_sequences.csv format. Expect column `sequence` or columns `ID,resname,resid`.')

    return records


def helix_coords(n: int, radius: float = 4.0, rise: float = 3.2, twist: float = 2*math.pi/10.5) -> List[Tuple[float,float,float]]:
    coords = []
    for i in range(n):
        theta = i * twist
        x = radius * math.cos(theta)
        y = radius * math.sin(theta)
        z = i * rise
        coords.append((x, y, z))
    return coords


def jitter_coords(coords: List[Tuple[float,float,float]], sigma: float = 0.5, seed: int = None):
    if seed is not None:
        random.seed(seed)
    noisy = []
    for (x,y,z) in coords:
        nx = x + random.gauss(0, sigma)
        ny = y + random.gauss(0, sigma)
        nz = z + random.gauss(0, sigma)
        noisy.append((nx, ny, nz))
    return noisy


def write_submission(records, out_path='submission.csv'):
    # header: ID,resname,resid,x_1,y_1,z_1,...x_5,y_5,z_5
    n_preds = 5
    header = ['ID', 'resname', 'resid']
    for k in range(1, n_preds+1):
        header += [f'x_{k}', f'y_{k}', f'z_{k}']

    with open(out_path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)

        for seq_id, resnames, resids in records:
            n = len(resnames)
            # baseline coords
            base = helix_coords(n)
            preds = [jitter_coords(base, sigma=0.6, seed=random.randint(0, 1<<30)) for _ in range(n_preds)]

            for i in range(n):
                row = [f"{seq_id}_{i+1}", resnames[i], resids[i]]
                for p in preds:
                    x,y,z = p[i]
                    row += [f"{x:.3f}", f"{y:.3f}", f"{z:.3f}"]
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='test_sequences.csv')
    parser.add_argument('--output', default='submission.csv')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input {args.input} not found. Creating a small sample test file 'sample_test_sequences.csv'.")
        sample = pd.DataFrame({'ID':['R1','R2'], 'sequence':['GCUAUGC', 'GGGAAACCCUUU']})
        sample.to_csv('sample_test_sequences.csv', index=False)
        input_path = 'sample_test_sequences.csv'
    else:
        input_path = args.input

    records = parse_test_sequences(input_path)

    # prepare outputs; allow optional refinement
    if args.use_ribonanza or args.use_e3nn:
        # apply refinement per-sequence per-prediction
        refined_records = []
        n_preds = 5
        for seq_id, resnames, resids in records:
            n = len(resnames)
            base = helix_coords(n)
            preds = [jitter_coords(base, sigma=0.6, seed=random.randint(0, 1<<30)) for _ in range(n_preds)]

            final_preds = []
            for p_idx, coords in enumerate(preds):
                coords_np = np.array(coords)
                if args.use_ribonanza:
                    coords_np = refine_with_ribonanza(coords_np, resnames, seq_id)
                if args.use_e3nn:
                    coords_np = refine_with_e3nn(coords_np, resnames, seq_id)
                final_preds.append([tuple(x) for x in coords_np.tolist()])

            # store as if parsed from input
            refined_records.append((seq_id, resnames, resids, final_preds))

        # write using refined_records format
        # custom writer for refined_records
        with open(args.output, 'w', newline='') as fh:
            import csv
            writer = csv.writer(fh)
            header = ['ID', 'resname', 'resid']
            for k in range(1, 6):
                header += [f'x_{k}', f'y_{k}', f'z_{k}']
            writer.writerow(header)
            for seq_id, resnames, resids, preds in refined_records:
                for i in range(len(resnames)):
                    row = [f"{seq_id}_{i+1}", resnames[i], resids[i]]
                    for p in preds:
                        x,y,z = p[i]
                        row += [f"{x:.3f}", f"{y:.3f}", f"{z:.3f}"]
                    writer.writerow(row)
        print(f'Wrote refined submission to {args.output} ({len(refined_records)} sequences).')
    else:
        write_submission(records, out_path=args.output)
    


if __name__ == '__main__':
    main()
