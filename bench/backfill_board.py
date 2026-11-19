"""Add the `board` column to a chunk_bench CSV written before that column existed.

Why this exists. `results/chunk_bench.csv` accumulated AGX Orin rows from October and
November and then 136 Orin Nano rows on 18 Nov (commit f6c63b6) with nothing in the file
saying which board a row came from. That is not a cosmetic gap:

  * `p_mw` is read from a different rail on each board. On the AGX it is AGX_MODULE, the
    module rail. On the Nano it is VDD_IN, the whole carrier board. VDD_IN includes draw
    that AGX_MODULE excludes, so the two are not comparable even at the same tag, K and Ta.
  * `analysis/join_table.py` classifies a switchable power state with
    `tag.str.match(r"^(MAXN|MODE_50W)")`, and the Nano's tags are `MAXN_SUPER_gpu*`, which
    match `^MAXN`. Without a board column the next join silently adopts 136 Nano rows as
    AGX live states.

How a row's board is recovered. The rail is the primary key, because chunk_bench picks it
from what the board exposes (`--rail auto` -> VDD_IN if present, else AGX_MODULE), so it is
a property of the hardware rather than of how the run was labelled:

    power_source == tegrastats:VDD_IN      -> orin_nano
    power_source == tegrastats:AGX_MODULE  -> agx_orin
    anything else                          -> unknown

That inference is then cross-checked against two independent signals that should agree with
it -- the `MAXN_SUPER_` tag prefix, which only the Nano's power mode uses, and the run date,
since the two boards were measured in disjoint windows. The script refuses to write if any
row disagrees, because a disagreement means the rail is not the discriminator it is assumed
to be here and the mapping has to be worked out by hand.

Idempotent: a file that already has a `board` column is left alone unless --force is passed,
and then only blank values are filled.

    python bench/backfill_board.py results/chunk_bench.csv            # in place, with a .bak
    python bench/backfill_board.py results/chunk_bench.csv --dry-run  # report only
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIL_TO_BOARD = {
    "tegrastats:VDD_IN": "orin_nano",
    "tegrastats:AGX_MODULE": "agx_orin",
}

# Independent corroboration. A tag prefix only one board's power modes use, and the date
# windows the two boards were measured in. These are checks, not the inference itself.
TAG_PREFIX_BOARD = {"MAXN_SUPER_": "orin_nano"}
DATE_BOARD = {"20261118": "orin_nano"}


def board_of(row: dict) -> str:
    return RAIL_TO_BOARD.get(row.get("power_source", ""), "unknown")


def corroborate(rows: list[dict]) -> list[str]:
    """Complaints about rows where the rail disagrees with tag prefix or date. Empty is good."""
    bad = []
    for r in rows:
        inferred = board_of(r)
        for prefix, expect in TAG_PREFIX_BOARD.items():
            if r["tag"].startswith(prefix) and inferred != expect:
                bad.append(f"  {r['run_id']} {r['tag']}: tag says {expect}, rail says {inferred}")
        for day, expect in DATE_BOARD.items():
            if r["run_id"].startswith(day) and inferred != expect:
                bad.append(f"  {r['run_id']} {r['tag']}: date says {expect}, rail says {inferred}")
        # and the converse: a row the rail calls nano but nothing else does
        if inferred == "orin_nano":
            by_tag = any(r["tag"].startswith(p) for p in TAG_PREFIX_BOARD)
            by_date = any(r["run_id"].startswith(d) for d in DATE_BOARD)
            if not (by_tag or by_date):
                bad.append(f"  {r['run_id']} {r['tag']}: rail says orin_nano, tag and date do not agree")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="results/chunk_bench.csv")
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    ap.add_argument("--force", action="store_true", help="also fill blank board values in a file that has the column")
    args = ap.parse_args()

    path = Path(args.csv)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise SystemExit(f"{path} has no data rows")

    if "board" in header and not args.force:
        filled = sum(1 for r in rows if (r.get("board") or "").strip())
        print(f"{path} already has a board column ({filled}/{len(rows)} rows populated). "
              f"Nothing to do; pass --force to fill blanks.")
        return

    problems = corroborate(rows)
    if problems:
        print(f"REFUSING TO WRITE: {len(problems)} row(s) where the rail disagrees with the tag "
              f"prefix or the run date.\n" + "\n".join(problems[:20]), file=sys.stderr)
        raise SystemExit(1)

    assigned = Counter()
    per_board_tags = defaultdict(set)
    for r in rows:
        b = (r.get("board") or "").strip() or board_of(r)
        r["board"] = b
        assigned[b] += 1
        per_board_tags[b].add(r["tag"])

    print(f"{path}: {len(rows)} rows")
    for b, n in assigned.most_common():
        print(f"  {b:<12} {n:>5} rows, {len(per_board_tags[b])} distinct tags")
    overlap = set.intersection(*per_board_tags.values()) if len(per_board_tags) > 1 else set()
    print(f"  tags appearing on more than one board: {sorted(overlap) or 'none'}")
    if assigned["unknown"]:
        print(f"  WARNING: {assigned['unknown']} rows could not be resolved and are marked unknown.")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    # Put board right after run_id, which is where chunk_bench.py now writes it.
    out_header = [h for h in header if h != "board"]
    out_header.insert(out_header.index("run_id") + 1 if "run_id" in out_header else 0, "board")

    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_header)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    print(f"\nwrote {path} with the board column ({out_header[:3]}...); original kept at {backup}")


if __name__ == "__main__":
    main()
