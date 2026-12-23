"""p01: Download Amit Goyal's PredictorData2025.xlsx into files/ (not committed to git).

Usage: python pipeline/p01_download_data.py [--force]

Tries, in order:
  1. the Google Sheets export of the copy shared for this project,
  2. direct links on Amit Goyal's website (https://sites.google.com/view/agoyal145).
If both fail, download PredictorData2025.xlsx manually from
https://sites.google.com/view/agoyal145 and save it as files/PredictorData2025.xlsx.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "files" / "PredictorData2025.xlsx"

SHEETS_EXPORT = (
    "https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/export?format=xlsx"
)
GOYAL_PAGES = [
    "https://sites.google.com/view/agoyal145",
    "https://sites.google.com/view/agoyal145/data",
]
UA = {"User-Agent": "Mozilla/5.0 (equity-premium-prediction data downloader)"}


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def is_predictor_workbook(blob: bytes) -> bool:
    """True if blob is an xlsx containing a Quarterly sheet with Goyal columns."""
    if not blob.startswith(b"PK"):
        return False
    try:
        import pandas as pd

        xl = pd.ExcelFile(io.BytesIO(blob))
        if "Quarterly" not in xl.sheet_names:
            return False
        cols = set(map(str, pd.read_excel(xl, "Quarterly", nrows=1).columns))
        return {"yyyyq", "Index", "D12", "E12", "CRSP_SPvw", "Rfree"}.issubset(cols)
    except Exception:
        return False


def goyal_links() -> list[str]:
    links: list[str] = []
    for page in GOYAL_PAGES:
        try:
            html = fetch(page).decode("utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            print(f"  could not read {page}: {exc}")
            continue
        for m in re.findall(r'href="([^"]+)"', html):
            if ("PredictorData" in m or "drive.google.com" in m) and m not in links:
                links.append(m)
    # turn Google Drive viewer links into direct downloads
    out = []
    for m in links:
        g = re.search(r"drive\.google\.com/(?:file/d/|open\?id=)([\w-]+)", m)
        out.append(f"https://drive.google.com/uc?export=download&id={g.group(1)}" if g else m)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = ap.parse_args()
    if DEST.exists() and not args.force:
        print(f"{DEST} already exists (use --force to re-download).")
        return 0

    candidates = [SHEETS_EXPORT]
    for url in candidates:
        print(f"Trying {url}")
        try:
            blob = fetch(url)
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}")
            continue
        if is_predictor_workbook(blob):
            DEST.parent.mkdir(parents=True, exist_ok=True)
            DEST.write_bytes(blob)
            print(f"Saved {DEST} ({len(blob):,} bytes)")
            return 0
        print("  response is not the PredictorData workbook")

    print("Trying Amit Goyal's website")
    for url in goyal_links():
        if not url.startswith("http"):
            continue
        print(f"Trying {url}")
        try:
            blob = fetch(url)
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}")
            continue
        if is_predictor_workbook(blob):
            DEST.parent.mkdir(parents=True, exist_ok=True)
            DEST.write_bytes(blob)
            print(f"Saved {DEST} ({len(blob):,} bytes)")
            return 0

    print("Download failed. Please download PredictorData2025.xlsx manually from "
          "https://sites.google.com/view/agoyal145 and save it as files/PredictorData2025.xlsx.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
