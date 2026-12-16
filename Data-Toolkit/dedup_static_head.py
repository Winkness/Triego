#!/usr/bin/env python3
"""Keep the last frame of each initial run of identical poses and remove earlier frames."""

import os
import argparse


def is_comment_or_blank(line):
    s = line.strip()
    return (not s) or s.startswith('#')


def read_lines(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.readlines()


def write_lines(path, lines):
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(lines)


def ts_key(ts_str, ndigits=6):
    """Round timestamps to a common precision for matching across files."""
    return round(float(ts_str), ndigits)


def find_leading_static_timestamps(gt_path):
    """Return timestamps to remove, original trajectory lines, and line indices to remove."""
    lines = read_lines(gt_path)
    data_idx = [i for i, l in enumerate(lines) if not is_comment_or_blank(l)]
    if len(data_idx) < 2:
        return set(), lines, []

    def pose(i):
        parts = lines[i].split()
        return tuple(parts[1:8])

    def ts_of(i):
        return lines[i].split()[0]

    first_pose = pose(data_idx[0])

    run_last_k = 0
    for k, di in enumerate(data_idx):
        if pose(di) == first_pose:
            run_last_k = k
        else:
            break

    delete_line_idx = data_idx[0:run_last_k]
    deleted_ts_keys = set(ts_key(ts_of(i)) for i in delete_line_idx)
    return deleted_ts_keys, lines, delete_line_idx


def filter_txt_by_timestamp(txt_path, deleted_ts_keys):
    """Return the retained index lines and the image paths associated with removed timestamps."""
    lines = read_lines(txt_path)
    new_lines = []
    removed_files = []
    for l in lines:
        if is_comment_or_blank(l):
            new_lines.append(l)
            continue
        parts = l.split()
        try:
            key = ts_key(parts[0])
        except (ValueError, IndexError):
            new_lines.append(l)
            continue
        if key in deleted_ts_keys:
            if len(parts) >= 2:
                removed_files.append(parts[1])
        else:
            new_lines.append(l)
    return new_lines, removed_files


def filter_gt_lines(lines, delete_line_idx):
    del_set = set(delete_line_idx)
    return [l for i, l in enumerate(lines) if i not in del_set]


def process_sequence(seq_dir, dry_run=True, backup=False):
    gt_path = os.path.join(seq_dir, 'groundtruth.txt')
    if not os.path.isfile(gt_path):
        return None

    deleted_ts_keys, gt_lines, delete_line_idx = find_leading_static_timestamps(gt_path)

    stats = {
        'seq': os.path.basename(seq_dir),
        'gt_removed': len(delete_line_idx),
        'depth_removed': 0,
        'rgb_removed': 0,
        'imgs_deleted': 0,
        'imgs_missing': 0,
    }

    if not deleted_ts_keys:
        return stats

    files_to_delete = []
    txt_plans = []

    for name, key in (('depth.txt', 'depth_removed'), ('rgb.txt', 'rgb_removed')):
        txt_path = os.path.join(seq_dir, name)
        if os.path.isfile(txt_path):
            new_lines, removed_files = filter_txt_by_timestamp(txt_path, deleted_ts_keys)
            stats[key] = len(removed_files)
            txt_plans.append((txt_path, new_lines))
            for rel in removed_files:
                files_to_delete.append(os.path.join(seq_dir, rel))

    new_gt_lines = filter_gt_lines(gt_lines, delete_line_idx)
    txt_plans.append((gt_path, new_gt_lines))

    if dry_run:
        return stats

    for path, new_lines in txt_plans:
        if backup:
            bak = path + '.bak'
            if not os.path.exists(bak):
                write_lines(bak, read_lines(path))
        write_lines(path, new_lines)

    for fpath in files_to_delete:
        if os.path.isfile(fpath):
            os.remove(fpath)
            stats['imgs_deleted'] += 1
        else:
            stats['imgs_missing'] += 1

    return stats


def main():
    ap = argparse.ArgumentParser(
        description='Remove leading duplicate poses and the corresponding RGB and depth entries and images.')
    ap.add_argument('root', nargs='?', default='adt_tum',
                    help='Directory containing sequence folders (default: adt_tum).')
    ap.add_argument('--apply', action='store_true',
                    help='Update index files and delete images. The default is a dry run.')
    ap.add_argument('--backup', action='store_true',
                    help='Back up modified text files as .bak files. Images are not backed up.')
    args = ap.parse_args()

    dry_run = not args.apply
    mode = 'DRY RUN (no files changed)' if dry_run else 'APPLY'
    print(f'Root directory: {os.path.abspath(args.root)}')
    print(f'Mode: {mode}\n')

    if not os.path.isdir(args.root):
        print('Error: root directory does not exist.')
        return

    subdirs = sorted(
        os.path.join(args.root, d) for d in os.listdir(args.root)
        if os.path.isdir(os.path.join(args.root, d))
    )

    total = {'gt': 0, 'depth': 0, 'rgb': 0, 'imgs': 0}
    processed = 0
    for seq_dir in subdirs:
        stats = process_sequence(seq_dir, dry_run=dry_run, backup=args.backup)
        if stats is None:
            continue
        processed += 1
        total['gt'] += stats['gt_removed']
        total['depth'] += stats['depth_removed']
        total['rgb'] += stats['rgb_removed']
        total['imgs'] += stats['imgs_deleted']
        if stats['gt_removed'] > 0:
            msg = (f"[{stats['seq']}] groundtruth.txt: {stats['gt_removed']} rows, "
                   f"depth.txt: {stats['depth_removed']} rows, rgb.txt: {stats['rgb_removed']} rows")
            if not dry_run:
                msg += f", images deleted: {stats['imgs_deleted']}"
                if stats['imgs_missing']:
                    msg += f" ({stats['imgs_missing']} missing)"
            print(msg)
        else:
            print(f"[{stats['seq']}] No leading duplicate poses. Skipping.")

    print(f'\nProcessed {processed} sequences.')
    print(f"Total: groundtruth.txt: {total['gt']} rows, "
          f"depth.txt: {total['depth']} rows, rgb.txt: {total['rgb']} rows"
          + (f", images deleted: {total['imgs']}" if not dry_run else ''))
    if dry_run:
        print('\nDry run complete. To apply changes and back up the text files, run')
        print(f'  python dedup_static_head.py {args.root} --apply --backup')


if __name__ == '__main__':
    main()
