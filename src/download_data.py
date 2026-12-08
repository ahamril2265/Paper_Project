"""Download the full UCI Individual Household Electric Power Consumption dataset.

Source: https://archive.ics.uci.edu/dataset/235 (DOI 10.24432/C58K54).
Writes datasets/raw/household_power_consumption.txt and prints its SHA-256.
"""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
RAW = Path(__file__).resolve().parent.parent / "datasets" / "raw"
TXT = RAW / "household_power_consumption.txt"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "household_power_consumption.zip"
    if not TXT.exists():
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            if names != ["household_power_consumption.txt"]:
                raise RuntimeError(f"Unexpected archive contents: {names}")
            z.extract(names[0], RAW)
        zpath.unlink()
    sha = hashlib.sha256(TXT.read_bytes()).hexdigest()
    with TXT.open() as f:
        n = sum(1 for _ in f) - 1
    print(f"{TXT}: {n:,} data rows, sha256 {sha}")


if __name__ == "__main__":
    main()
