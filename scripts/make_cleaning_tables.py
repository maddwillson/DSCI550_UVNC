"""Build the two cleaning tables for the paper from the raw station files.

Run from the repo root:

    python scripts/make_cleaning_tables.py --data-dir data/South_African_Real_Acoustics

Prints both tables (Markdown) and saves them to reports/cleaning_tables/:
    rows_failing_each_check.csv / .tex
    windows_per_site.csv / .tex

A row can fail more than one check, so the check counts add up to more than
"Removed in total". "Rows in no window" counts kept rows that are not inside
any 15-minute window, mostly because a gap or a removed row broke the run of
consecutive minutes before it reached 15. "Longest run" is the longest stretch
of consecutive kept minutes from one recorder: a site under 15 gives 0 windows.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uvnc.cleaning import (  # noqa: E402
    GAP_RANGE_S, N_MINUTES, clean_background_windows, load_site, qc_row_flags,
)

CHECKS = [
    ("duration_ok", "Duration between 55 and 65 seconds"),
    ("finite_25_bands", "All 25 bands have a value"),
    ("spread_ok", "Loudest band at least 6 dB above quietest"),
    ("level_ok", "Quietest band at least 20 dB"),
    ("not_frozen", "Not a repeat of the previous row"),
]

# Display names for stations whose folder name is misspelled in the raw data.
# The raw ``site`` labels are left alone; only the tables use these.
STATION_NAMES = {
    "Saldhana Bay": "Saldanha Bay",
}

CHECK_NOTE = "A row can fail more than one check, so the checks add up to more than the total removed."


def station_name(raw_name):
    """Readable station name: underscores to spaces, known misspellings fixed."""
    name = raw_name.replace("_", " ").strip()
    return STATION_NAMES.get(name, name)


def run_lengths(raw, flags):
    """Lengths of the runs of consecutive kept minutes, one recorder at a time.

    Uses the same rule as ``clean_background_windows``: a run breaks when the
    recorder changes or when two kept rows are not one minute apart.
    """
    good = raw.reset_index(drop=True).loc[flags["row_ok"].to_numpy()]
    good = good.sort_values(["recorder", "t"]).drop_duplicates(["recorder", "t"])
    if good.empty:
        return pd.Series(dtype=int)
    gap = good["t"].diff().dt.total_seconds()
    new_run = good["recorder"].ne(good["recorder"].shift()) | ~gap.between(*GAP_RANGE_S)
    return good.groupby(new_run.cumsum().to_numpy()).size()


def build_tables(data_dir):
    files = sorted((Path(data_dir) / "acoustics").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files in {Path(data_dir) / 'acoustics'}")
    fails = {name: 0 for _, name in CHECKS}
    sites = []
    for path in files:
        raw = load_site(path)
        flags = qc_row_flags(raw)
        for column, name in CHECKS:
            fails[name] += int((~flags[column]).sum())
        label = raw["site"].iloc[0]
        site_id, station = re.match(r"\s*(\d+)\s*(.*)", label).groups()
        kept = int(flags["row_ok"].sum())
        n_windows = len(clean_background_windows(raw))
        runs = run_lengths(raw, flags)
        sites.append({
            "Site": int(site_id),
            "Station": station_name(station),
            "Raw rows": len(raw),
            "Rows kept": kept,
            "Rows in no window": kept - n_windows * N_MINUTES,
            "Longest run (min)": int(runs.max()) if len(runs) else 0,
            "Windows": n_windows,
        })
        print(f"done {site_id} {station_name(station)}", file=sys.stderr)

    site_table = pd.DataFrame(sites).sort_values("Site").reset_index(drop=True)
    total_raw = int(site_table["Raw rows"].sum())
    total_kept = int(site_table["Rows kept"].sum())
    check_table = pd.DataFrame({"Check": list(fails), "Rows that fail": list(fails.values())})
    check_table = pd.concat([check_table, pd.DataFrame({
        "Check": ["Removed in total", "Raw rows"],
        "Rows that fail": [total_raw - total_kept, total_raw]})], ignore_index=True)
    total = pd.DataFrame([{"Site": "", "Station": "Total", "Raw rows": total_raw,
                           "Rows kept": total_kept,
                           "Rows in no window": int(site_table["Rows in no window"].sum()),
                           "Longest run (min)": "",
                           "Windows": int(site_table["Windows"].sum())}])
    return check_table, pd.concat([site_table, total], ignore_index=True)


def fmt(value):
    return f"{value:,}" if isinstance(value, (int,)) or hasattr(value, "item") and isinstance(value.item(), int) else str(value)


def markdown(table):
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def latex(table, note=None):
    cols = list(table.columns)
    align = "".join("l" if c in ("Check", "Station") else "r" for c in cols)
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\hline", " & ".join(cols) + " \\\\", "\\hline"]
    for _, row in table.iterrows():
        lines.append(" & ".join(fmt(row[c]) for c in cols) + " \\\\")
    lines.append("\\hline")
    if note:
        lines.append(f"\\multicolumn{{{len(cols)}}}{{l}}{{\\footnotesize {note}}} \\\\")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "reports" / "cleaning_tables"))
    args = parser.parse_args()
    checks, sites = build_tables(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table, note in (("rows_failing_each_check", checks, CHECK_NOTE),
                              ("windows_per_site", sites, None)):
        table.to_csv(out / f"{name}.csv", index=False)
        (out / f"{name}.tex").write_text(latex(table, note) + "\n")
        print(f"\n{name}\n{markdown(table)}")
        if note:
            print(f"\n{note}")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()