"""
fetch_splits.py - Step 1 of the 100-sign expansion.

Reads ONLY the small metadata files (official train/val/test split CSVs) from the
ASL Citizen zip on Microsoft's server, using HTTP range requests. No videos are
downloaded here. Output goes to expansion_100/meta/. The original 25-sign files
in the parent folder are never touched.

Usage (from C:\\asl_citizen_download):
    .\\venv\\Scripts\\python.exe expansion_100\\fetch_splits.py
"""
from pathlib import Path
from remotezip import RemoteZip

ZIP_URL = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
OUT = Path(__file__).resolve().parent / "meta"


def main():
    OUT.mkdir(exist_ok=True)
    # The server now rejects suffix ranges ("bytes=-N"), so ask for explicit ranges.
    with RemoteZip(ZIP_URL, support_suffix_range=False) as rz:
        names = rz.namelist()
        videos = [n for n in names if n.lower().endswith(".mp4")]
        others = [n for n in names if not n.lower().endswith(".mp4") and not n.endswith("/")]
        print(f"zip entries: {len(names)}  videos: {len(videos)}")
        print("non-video files:")
        for n in others:
            print("  ", n, rz.getinfo(n).file_size, "bytes")
        for n in others:
            if n.lower().endswith((".csv", ".txt", ".md", ".json")) and rz.getinfo(n).file_size < 50_000_000:
                target = OUT / Path(n).name
                target.write_bytes(rz.read(n))
                print("saved", target)
        (OUT / "zip_video_list.txt").write_text("\n".join(videos), encoding="utf-8")


if __name__ == "__main__":
    main()
