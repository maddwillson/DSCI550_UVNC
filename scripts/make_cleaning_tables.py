"""Build the two cleaning tables for the paper from the raw station files.

Run from the repo root:

    python scripts/make_cleaning_tables.py --data-dir data/South_African_Real_Acoustics

Prints both tables (Markdown) and saves them to reports/cleaning_tables/:
    rows_failing_each_check.csv / .tex
    windows_per_site.csv / .tex
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uvnc.cleaning import clean_background_windows, load_site, qc_row_flags  # noqa: E402

CHECKS = [
    ("duration_ok", "Duration between 55 and 65 seconds"),
    ("finite_25_bands", "All 25 bands have a value"),
    ("spread_ok", "Loudest band at least 6 dB above quietest"),
    ("level_ok", "Quietest band at least 20 dB"),
    ("not_frozen", "Not a repeat of the previous row"),
]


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
        sites.append({
            "Site": int(site_id),
            "Station": station.replace("_", " "),
            "Raw rows": len(raw),
            "Rows kept": int(flags["row_ok"].sum()),
            "Windows": len(clean_background_windows(raw)),
        })
        print(f"done {label}", file=sys.stderr)

    site_table = pd.DataFrame(sites).sort_values("Site").reset_index(drop=True)
    total_raw = int(site_table["Raw rows"].sum())
    total_kept = int(site_table["Rows kept"].sum())
    check_table = pd.DataFrame({"Check": list(fails), "Rows that fail": list(fails.values())})
    check_table = pd.concat([check_table, pd.DataFrame({
        "Check": ["Removed in total", "Raw rows"],
        "Rows that fail": [total_raw - total_kept, total_raw]})], ignore_index=True)
    total = pd.DataFrame([{"Site": "", "Station": "Total", "Raw rows": total_raw,
                           "Rows kept": total_kept, "Windows": int(site_table["Windows"].sum())}])
    return check_table, pd.concat([site_table, total], ignore_index=True)


def fmt(value):
    return f"{value:,}" if isinstance(value, (int,)) or hasattr(value, "item") and isinstance(value.item(), int) else str(value)


def markdown(table):
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def latex(table):
    cols = list(table.columns)
    align = "".join("l" if c in ("Check", "Station") else "r" for c in cols)
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\hline", " & ".join(cols) + " \\\\", "\\hline"]
    for _, row in table.iterrows():
        lines.append(" & ".join(fmt(row[c]) for c in cols) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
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
    for name, table in (("rows_failing_each_check", checks), ("windows_per_site", sites)):
        table.to_csv(out / f"{name}.csv", index=False)
        (out / f"{name}.tex").write_text(latex(table) + "\n")
        print(f"\n{name}\n{markdown(table)}")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()