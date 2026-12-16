#!/usr/bin/env python3
"""Convert ADT sequences to TUM format and list successful exports in seq_list.txt."""

import os
import glob
import argparse
import traceback

from adt_to_tum import convert_sequence


def looks_like_adt_sequence(path):
    """Check for a VRS file or a recognized ADT metadata file."""
    if not os.path.isdir(path):
        return False
    if glob.glob(os.path.join(path, "*.vrs")):
        return True
    for f in ("instances.json", "aria_trajectory.csv",
              "metadata.json", "aria_transform.csv"):
        if os.path.exists(os.path.join(path, f)):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adt_root", required=True, help="Directory containing ADT sequence folders.")
    ap.add_argument("--out", required=True, help="Output directory for TUM sequences.")
    ap.add_argument("--subsample", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=1000)
    ap.add_argument("--focal", type=float, default=350.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--with_depth", action="store_true")
    ap.add_argument("--prefix", default="", help="Prefix for output sequence names, e.g. 'adt_'.")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    candidates = sorted(
        d for d in glob.glob(os.path.join(args.adt_root, "*"))
        if looks_like_adt_sequence(d)
    )
    if not candidates:
        raise SystemExit(f"No ADT sequences found in {args.adt_root}. Check --adt_root.")

    print(f"Found {len(candidates)} candidate sequences.")
    seq_names, summary = [], []
    for seq_path in candidates:
        base = os.path.basename(os.path.normpath(seq_path))
        name = args.prefix + base
        try:
            n = convert_sequence(
                adt_seq=seq_path, out=args.out, name=name,
                subsample=args.subsample, max_frames=args.max_frames,
                focal=args.focal, size=args.size, with_depth=args.with_depth,
            )
            if n == 0:
                print(f"  [skip] {base}: 0 valid frames")
                continue
            seq_names.append(name)
            summary.append((name, n))
            print(f"  [ok]   {base} -> {name}  ({n} frames)")
        except Exception as e:
            print(f"  [fail] {base}: {e}")
            traceback.print_exc()

    with open(os.path.join(args.out, "seq_list.txt"), "w") as f:
        f.write("\n".join(seq_names) + "\n")

    print("\nSummary")
    for name, n in summary:
        print(f"  {name}: {n} frames")
    print(f"\nOutput directory: {args.out}")
    print(f"Sequence list: {os.path.join(args.out, 'seq_list.txt')}")


if __name__ == "__main__":
    main()
