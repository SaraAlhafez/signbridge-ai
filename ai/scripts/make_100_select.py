import csv, json, os, sys
from pathlib import Path
from remotezip import RemoteZip

ZIP_URL = (
    "https://download.microsoft.com/download/b/8/8/"
    "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)

def list_sign_videos():
    """Return a dict mapping sign name -> list of video file names inside the zip"""
    with RemoteZip(ZIP_URL) as rz:
        all_names = rz.namelist()
    # video files are under ASL_Citizen/videos/<filename>
    sign_dict = {}
    for name in all_names:
        if not name.startswith('ASL_Citizen/videos/'):
            continue
        if not name.lower().endswith('.mp4'):
            continue
        filename = Path(name).name  # e.g. 1234-HELLO.mp4
        # sign is the part after the first '-' and before .mp4
        if '-' in filename:
            sign = filename.split('-')[1].rsplit('.mp4', 1)[0]
        else:
            # fallback: use whole name without extension
            sign = filename.rsplit('.mp4', 1)[0]
        sign_dict.setdefault(sign.upper(), []).append(filename)
    return sign_dict

def load_existing(csv_path: Path):
    existing = set()
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            existing.add(row['sign'].upper())
    return existing

def write_selection(csv_path: Path, rows):
    fieldnames = ['sign','source_gloss','split','participant','video_file','asl_lex_code']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Create a CSV selecting 100 signs (25 existing + N new)')
    parser.add_argument('--existing-csv', required=True, help='Path to the 25‑sign CSV')
    parser.add_argument('--output-csv', required=True, help='Path where the new 100‑sign CSV will be written')
    parser.add_argument('--num-add', type=int, default=75, help='How many new signs to add')
    args = parser.parse_args()

    existing_csv = Path(args.existing_csv)
    output_csv = Path(args.output_csv)

    existing_signs = load_existing(existing_csv)
    print(f"Existing signs: {len(existing_signs)}")

    sign_videos = list_sign_videos()
    # Filter out signs we already have
    candidate_signs = {s: vids for s, vids in sign_videos.items() if s not in existing_signs}
    print(f"Candidate new signs found in remote zip: {len(candidate_signs)}")

    # Sort candidates by number of videos (descending) and pick the requested amount
    sorted_candidates = sorted(candidate_signs.items(), key=lambda kv: len(kv[1]), reverse=True)
    selected = sorted_candidates[:args.num_add]
    if len(selected) < args.num_add:
        print(f"Warning: only found {len(selected)} new signs with videos.")

    # Build rows for the new CSV. We'll reuse the metadata from the first video of each sign.
    new_rows = []
    # Load the original rows to copy metadata where possible
    orig_rows = []
    with open(existing_csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            orig_rows.append(row)
    # Build a lookup for sign -> first original row (to copy source_gloss etc.)
    orig_lookup = {r['sign'].upper(): r for r in orig_rows}

    for sign, vids in selected:
        # Prefer to copy metadata from any existing sign if similar (unlikely). Use placeholder values.
        meta = orig_lookup.get(sign, None)
        if meta is None:
            # Use generic placeholder values
            source_gloss = sign
            split = 'train'
            participant = 'P0'
            asl_lex_code = ''
        else:
            source_gloss = meta['source_gloss']
            split = meta['split']
            participant = meta['participant']
            asl_lex_code = meta['asl_lex_code']
        for video_file in vids:
            new_rows.append({
                'sign': sign,
                'source_gloss': source_gloss,
                'split': split,
                'participant': participant,
                'video_file': video_file,
                'asl_lex_code': asl_lex_code,
            })
    # Combine original rows and new rows
    combined = orig_rows + new_rows
    # Write out
    write_selection(output_csv, combined)
    print(f"Wrote {len(combined)} rows (25 existing + {len(new_rows)} new) to {output_csv}")

if __name__ == '__main__':
    main()
