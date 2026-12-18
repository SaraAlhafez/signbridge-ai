"""
download_selected.py - Downloads ONLY the 25 chosen signs from the ASL Citizen zip.

It reads selected_asl_citizen_25.csv (about 800 videos) and, for each video,
asks the Microsoft server for just that part of the 42 GB zip (HTTP Range request).

Result: a folder "videos" with the video files, e.g. videos/1234-HELLO.mp4.
You can stop it (Ctrl + C) and start it again: existing files are skipped.

Usage (from inside this folder):
    python download_selected.py --dry-run   # just count, download nothing
    python download_selected.py             # download
"""

import csv
import sys
import time
from collections import Counter
from pathlib import Path

ZIP_URL = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "selected_asl_citizen_25.csv"
VIDEO_DIR = HERE / "videos"
REPORT_PATH = HERE / "download_report.csv"
MAX_TRIES = 3


def main():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} videos to download for {len({r['sign'] for r in rows})} signs")
    print("Split sizes:", dict(Counter(r["split"] for r in rows)))

    if "--dry-run" in sys.argv:
        print("Dry run: nothing downloaded.")
        return

    from remotezip import RemoteZip   # imported here so --dry-run works without it

    VIDEO_DIR.mkdir(exist_ok=True)
    report = []
    archive = RemoteZip(ZIP_URL)

    for number, row in enumerate(rows, start=1):
        name = row["video_file"]
        target = VIDEO_DIR / name
        status, message = "ok", "already downloaded"

        if not (target.exists() and target.stat().st_size > 1000):
            status, message = "failed", ""
            for attempt in range(1, MAX_TRIES + 1):
                try:
                    with archive.open(f"ASL_Citizen/videos/{name}") as source:
                        data = source.read()
                    target.write_bytes(data)
                    status, message = "ok", f"{len(data) // 1024} KB"
                    break
                except Exception as error:          # network problems etc.
                    message = str(error)[:100]
                    time.sleep(2)
                    try:                            # open a fresh connection and retry
                        archive.close()
                        archive = RemoteZip(ZIP_URL)
                    except Exception:
                        pass

        print(f"[{number}/{len(rows)}] {row['sign']:10} {status}: {message}")
        report.append([row["sign"], row["split"], name, status, message])

    archive.close()
    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sign", "split", "video_file", "status", "message"])
        writer.writerows(report)

    print("\nDone:", dict(Counter(r[3] for r in report)))
    print(f"Report saved to {REPORT_PATH.name}. Send me the last line above.")


if __name__ == "__main__":
    main()
