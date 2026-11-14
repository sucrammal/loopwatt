"""Two known defects in results/chunk_bench.csv, and the filters that drop them.

The CSV keeps every row the board wrote, including rows we know are wrong: raw
measurements are the provenance record, so corrections live here instead of
being edited into the data. Both defects below were established from the data,
not from a kernel read-back, and both tests are cheap to re-run.

1. MISLABELLED EMC POINTS. bench/set_power_state.sh at e616bdb wrote the
   "_emccapNNNN" tag suffix without checking that the cap had taken. On the
   night of 2026-11-13 it tagged nine MAXN clocks (plus two PyTorch points)
   "_emccap2133" while memory in fact ran uncapped. The evidence: paired
   against the uncapped point at the same clock, all 108 TensorRT cells sit
   within 0.3% on latency and 0.06 W on power. A cap that takes is obvious by
   comparison -- October's hand-run 2133 MHz cap at MAXN/1300 cost +36%
   latency and saved 0.68 W, and the 665 MHz cap cost +245%.

   These rows are good measurements of the uncapped state, so they are kept
   and the false suffix is stripped: they become extra replicates of the
   MAXN clock axis rather than nine fictitious memory points.

2. A CONTENDED POINT. The first point of the first replicate pass
   (MAXN_gpu612, run_id 20261113_010533) ran while something else held the
   GPU: 92 ms at K=4 where the other two passes agree on 39 ms, power pinned
   near 19.5 W instead of 8.5, 42 stalls, and 5 C hotter. The interference
   stopped before the K=32 cells, so the point is wrong in part and not
   usefully salvageable. It was re-measured cleanly in pass 2, so the whole
   point is dropped.
"""

# Tagged "_emccap2133" on 2026-11-13 but measured with memory uncapped.
# Listed one by one rather than matched by time window: an explicit set cannot
# quietly swallow a future run that happens to fall in the same minutes.
MISLABELLED_EMC = frozenset({
    "20261113_000327", "20261113_000731", "20261113_001135", "20261113_001539",
    "20261113_001943", "20261113_002347", "20261113_002752", "20261113_003159",
    "20261113_003606", "20261113_004434", "20261113_004755",
})

# (run_id, tag) pairs to drop outright.
CONTENDED = frozenset({("20261113_010533", "MAXN_gpu612")})

_SUFFIX = "_emccap2133"


def fix_tag(run_id, tag):
    """The tag this row should have carried. Returns None if the row must be dropped."""
    if (run_id, tag) in CONTENDED:
        return None
    if run_id in MISLABELLED_EMC and tag.endswith(_SUFFIX):
        return tag[: -len(_SUFFIX)]
    return tag


def clean_rows(rows):
    """csv.DictReader rows -> the same rows, corrected, with defects dropped."""
    out = []
    for r in rows:
        tag = fix_tag(r["run_id"], r["tag"])
        if tag is None:
            continue
        if tag != r["tag"]:
            r = dict(r, tag=tag)
        out.append(r)
    return out


def clean_df(df):
    """Same, for a pandas DataFrame with run_id and tag columns."""
    keep = ~df.apply(lambda r: (r.run_id, r.tag) in CONTENDED, axis=1)
    df = df[keep].copy()
    mis = df.run_id.isin(MISLABELLED_EMC) & df.tag.str.endswith(_SUFFIX)
    df.loc[mis, "tag"] = df.loc[mis, "tag"].str.replace(_SUFFIX, "", regex=False)
    return df
