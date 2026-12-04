#!/usr/bin/env python
"""Cut a validation index down to chosen episodes, without rescanning them.

Copies an index.sqlite and keeps only the first N episode ids (sorted), or the
ids in --ids. Records keep their original paths, so this also works for scenes
that only exist as symlinks, which the index scanner skips.

Usage:
    python tools/subset_index.py --src data/seg10k_mg/train/index.sqlite \
        --ids splits/seg10k_seen200_ids.txt --first 50 \
        --out data/seg10k_mg/seen50/index.sqlite
"""
import argparse
import hashlib
import os
import shutil
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--ids", default=None, help="text file of candidate ids, one per line")
    args = parser.parse_args()

    if os.path.exists(args.out):
        raise SystemExit(f"ERROR: {args.out} already exists")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shutil.copyfile(args.src, args.out)
    conn = sqlite3.connect(args.out)
    known = {r[0] for r in conn.execute("select clean_name from records where scan_error is null")}
    if args.ids:
        with open(args.ids) as f:
            candidates = [line.strip() for line in f if line.strip()]
        missing = [i for i in candidates if i not in known]
        if missing:
            raise SystemExit(f"ERROR: {len(missing)} ids not in {args.src}, e.g. {missing[0]}")
    else:
        candidates = known
    keep = sorted(candidates)[: args.first]
    if len(keep) != args.first:
        raise SystemExit(f"ERROR: asked for {args.first} episodes, found {len(keep)}")

    conn.execute("create temp table keep(id text primary key)")
    conn.executemany("insert into keep values (?)", [(i,) for i in keep])
    conn.execute("delete from records where clean_name not in (select id from keep)")
    # kept in step with the records, and the hash so caches can't mix up indexes
    conn.executemany("update meta set value = ? where key = ?", [
        (str(len(keep)), "kept_count"),
        (str(len(keep)), "record_count"),
        ("0", "rejected_count"),
        (hashlib.sha1("\n".join(keep).encode()).hexdigest(), "content_sha1"),
    ])
    conn.commit()
    conn.execute("vacuum")
    n = conn.execute("select count(*) from records where scan_error is null").fetchone()[0]
    conn.close()
    print(f"[subset] {args.out}: {n} episodes from {args.src}")


if __name__ == "__main__":
    main()
