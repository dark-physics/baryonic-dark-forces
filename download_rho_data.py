#!/usr/bin/env python3
"""
download_rho_data.py
====================

Downloads every HEPData record/table needed for the exclusive rho-meson
photo- and electro-production dataset, using the official `hepdata-cli`
package (https://github.com/HEPData/hepdata-cli), then zips everything
into a single archive.

Each record is fetched by its INSPIRE id (the `insNNNNN` numbers from the
collection list). Only the specific tables requested are downloaded where a
table list is given; if `tables` is None, the whole record is downloaded.

Requirements
------------
    pip install --user hepdata-cli

Usage
-----
    python download_rho_data.py
    python download_rho_data.py --out-dir mydata --zip-name rho_data.zip
    python download_rho_data.py --format yaml      # csv (default), yaml, json, root, ...

Notes
-----
* hepdata-cli talks to https://www.hepdata.net. The machine running this
  script must be able to reach that host. (Some sandboxed environments block
  it; run on a normal network if you hit "host_not_allowed" / connection
  errors.)
* CSV/YAML/ROOT formats arrive as a .tar.gz that the CLI unpacks into a
  folder of per-table files. JSON arrives as a single .json file.
* The script is resilient: a failure on one record is logged and the script
  continues with the rest. A manifest.csv summarising successes/failures is
  written into the output directory and included in the zip.
"""

import argparse
import csv
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# The collection: (inspire_id, short_label, [table names] or None for all)
# Table names use HEPData's "Table N" convention. Adjust if a record's table
# is named differently (use --list to print a record's real table names).
# ---------------------------------------------------------------------------
RECORDS = [
    # inspire_id   label                tables
    ("108749",  "Joos_1976",        ["Table 2"]),
    ("73602",   "Ballam_1973",      ["Table 7", "Table 8", "Table 9", "Table 10"]),
    ("495311",  "Adloff_2001",      ["Table 9", "Table 10", "Table 11",
                                     "Table 12", "Table 13", "Table 14",
                                     "Table 15"]),
    ("166020",  "Cassel_1981",      ["Table 3"]),
    ("141059",  "Egloff_1979",      ["Table 1"]),
    ("177583",  "Aston_1982",       ["Table 1", "Table 2"]),
    ("423078",  "Derrick_1997",     ["Table 3"]),
    ("397423",  "Derrick_1995",     ["Table 2", "Table 3"]),
    ("757991",  "Chekanov_2007",    ["Table 21", "Table 22"]),
    ("67692",   "Eisenberg_1971",   ["Table 6"]),
    ("152921",  "Cohen_1982",       ["Table 4", "Table 5"]),
    ("415281",  "Aid_1996a",        ["Table 5"]),
    ("678798",  "Wu_1998",          ["Table 17", "Table 18", "Table 19",
                                     "Table 20", "Table 21", "Table 22"]),
    ("452353",  "Breitweg_1998",    ["Table 4"]),
    ("416228",  "Aid_1996b",        ["Table 6"]),
    ("508770",  "Breitweg_2000",    ["Table 2"]),
    ("835609",  "Aaron_2010",       ["Table 9", "Table 10", "Table 11",
                                     "Table 12", "Table 13"]),
]


def get_client(verbose=True):
    """Import hepdata-cli and build a Client (this also pings hepdata.net)."""
    try:
        from hepdata_cli.api import Client
    except ImportError:
        sys.exit("hepdata-cli is not installed. Run:  pip install --user hepdata-cli")
    try:
        return Client(verbose=verbose)
    except Exception as e:
        sys.exit(f"Could not reach HEPData (www.hepdata.net): {e}\n"
                 "Check your network connection / allowed hosts and try again.")


def list_table_names(client, inspire_id):
    """Print the real table names for a record (handy if 'Table N' is wrong)."""
    names = client.fetch_names([inspire_id], ids="inspire")
    print(f"ins{inspire_id} tables:")
    for n in (names[0] if names else []):
        print(f"   {n!r}")


def download_record(client, inspire_id, label, tables, fmt, out_dir):
    """Download one record (all requested tables) into out_dir/label/.

    Returns a list of manifest rows: (label, inspire_id, table, status, detail).
    """
    rows = []
    dest = os.path.join(out_dir, label)
    os.makedirs(dest, exist_ok=True)

    targets = tables if tables else [""]   # "" means whole record
    for table in targets:
        try:
            result = client.download(
                [inspire_id],
                file_format=fmt,
                ids="inspire",
                table_name=table,          # "" -> entire record
                download_dir=dest,
            )
            files = result.get(inspire_id, []) if isinstance(result, dict) else []
            n = len(files)
            label_table = table if table else "(all tables)"
            rows.append((label, f"ins{inspire_id}", label_table, "OK",
                         f"{n} file(s)"))
            print(f"  [ok]   {label}  {label_table}  -> {n} file(s)")
        except Exception as e:
            label_table = table if table else "(all tables)"
            rows.append((label, f"ins{inspire_id}", label_table, "FAILED",
                         str(e).replace("\n", " ")))
            print(f"  [FAIL] {label}  {label_table}  -> {e}")
    return rows


def write_manifest(out_dir, manifest_rows):
    path = os.path.join(out_dir, "manifest.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "inspire_id", "table", "status", "detail"])
        w.writerows(manifest_rows)
    return path


def zip_dir(src_dir, zip_path):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _dirs, files in os.walk(src_dir):
            for name in files:
                full = os.path.join(root, name)
                arc = os.path.relpath(full, os.path.dirname(src_dir))
                zf.write(full, arc)
    return zip_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="rho_hepdata",
                    help="directory to download into (default: rho_hepdata)")
    ap.add_argument("--zip-name", default="rho_hepdata.zip",
                    help="name of the output zip (default: rho_hepdata.zip)")
    ap.add_argument("--format", default="csv",
                    choices=["csv", "yaml", "json", "root", "yoda", "yoda1", "yoda.h5"],
                    help="download format (default: csv)")
    ap.add_argument("--quiet", action="store_true", help="less verbose output")
    ap.add_argument("--list", metavar="INSPIRE_ID",
                    help="just print the table names for one record and exit")
    args = ap.parse_args()

    client = get_client(verbose=not args.quiet)

    # --list mode: inspect a single record's table names, then exit.
    if args.list:
        list_table_names(client, args.list)
        return

    # fresh output dir
    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Downloading {len(RECORDS)} records as '{args.format}' into "
          f"'{args.out_dir}/' ...\n")

    manifest = []
    for inspire_id, label, tables in RECORDS:
        print(f"== {label} (ins{inspire_id}) ==")
        manifest += download_record(client, inspire_id, label, tables,
                                    args.format, args.out_dir)
        print()

    # README + manifest inside the archive
    n_ok = sum(1 for r in manifest if r[3] == "OK")
    n_fail = sum(1 for r in manifest if r[3] == "FAILED")
    write_manifest(args.out_dir, manifest)
    with open(os.path.join(args.out_dir, "README.txt"), "w") as f:
        f.write("Exclusive rho-meson photo/electro-production data from HEPData\n")
        f.write(f"Downloaded: {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"Format: {args.format}\n")
        f.write(f"Records OK: {n_ok}   Tables failed: {n_fail}\n")
        f.write("See manifest.csv for the per-table status.\n")

    zip_path = zip_dir(args.out_dir, args.zip_name)

    print("-" * 60)
    print(f"Done. {n_ok} table(s) downloaded, {n_fail} failed.")
    print(f"Folder: {args.out_dir}/")
    print(f"Zip:    {zip_path}")
    if n_fail:
        print("\nSome tables failed. If a record's tables are named differently\n"
              "from 'Table N', find the real names with, e.g.:\n"
              "    python download_rho_data.py --list 757991")


if __name__ == "__main__":
    main()
