"""
download_new9.py - Step 2 of adding DO and pronouns (copy of expansion_100/download_new75.py, new paths only).

Downloads ONLY the videos listed in expansion_more/selected_asl_citizen_new9.csv from the
ASL Citizen zip (HTTP range requests; the 46 GB zip itself is never downloaded) into
expansion_more/videos/. The original videos/ folder is never touched.

Safe to stop (Ctrl + C) and start again: finished files are skipped.

Usage (from C:\\asl_citizen_download):
    .\\venv\\Scripts\\python.exe expansion_more\\download_new9.py
"""
import csv
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from remotezip import RemoteZip

ZIP_URL = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "selected_asl_citizen_new9.csv"
VIDEO_DIR = HERE / "videos"
REPORT_PATH = HERE / "download_report_new9.csv"
WORKERS = 4
MAX_TRIES = 4

_local = threading.local()


def _archive(reset=False):
    if reset or getattr(_local, "zip", None) is None:
        try:
            if getattr(_local, "zip", None) is not None:
                _local.zip.close()
        except Exception:
            pass
        # The server rejects suffix ranges ("bytes=-N"), so use explicit ranges.
        _local.zip = RemoteZip(ZIP_URL, support_suffix_range=False)
    return _local.zip


def fetch(row):
    name = row["video_file"]
    target = VIDEO_DIR / name
    if target.exists() and target.stat().st_size > 1000:
        return row, "ok", "already downloaded"
    message = ""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            data = _archive(reset=attempt > 1).read(f"ASL_Citizen/videos/{name}")
            tmp = target.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(target)
            return row, "ok", f"{len(data) // 1024} KB"
        except Exception as error:
            message = str(error)[:120]
            time.sleep(2 * attempt)
    return row, "failed", message


def main():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    VIDEO_DIR.mkdir(exist_ok=True)
    print(f"{len(rows)} videos for {len({r['sign'] for r in rows})} signs -> {VIDEO_DIR}", flush=True)

    report, done, start = [], 0, time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for fut in as_completed([pool.submit(fetch, r) for r in rows]):
            row, status, message = fut.result()
            done += 1
            report.append([row["sign"], row["split"], row["video_file"], status, message])
            if status != "ok" or done % 50 == 0 or done == len(rows):
                rate = done / max(1e-6, time.time() - start)
                print(f"[{done}/{len(rows)}] {row['sign']:10} {status}: {message}  ({rate:.1f}/s)", flush=True)

    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sign", "split", "video_file", "status", "message"])
        w.writerows(report)
    print("\nDone:", dict(Counter(r[3] for r in report)), flush=True)


if __name__ == "__main__":
    main()
