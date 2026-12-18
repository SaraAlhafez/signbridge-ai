import json, csv, pathlib
from collections import defaultdict

BASE = pathlib.Path(r"C:\\asl_citizen_download")
TRAIN = BASE / "MSASL_train.json"
VAL = BASE / "MSASL_val.json"
TEST = BASE / "MSASL_test.json"
EXISTING_CSV = BASE / "selected_asl_citizen_25.csv"
OUT_CSV = BASE / "selected_msasl_100.csv"

# Load existing sign set (upper case)
existing_signs = set()
with open(EXISTING_CSV, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        existing_signs.add(row['sign'].upper())

# Helper to read JSONL (each line a JSON object)
def load_json(path):
    # Some MS-ASL files are a single JSON array, others are newline‑delimited JSON (JSONL).
    with open(path, encoding='utf-8') as f:
        content = f.read().strip()
        if not content:
            return []
        # If the file starts with '[' treat it as a JSON array.
        if content[0] == '[':
            return json.loads(content)
        # Otherwise assume JSONL – one object per line.
        entries = []
        for line in content.splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

entries = []
for p in (TRAIN, VAL, TEST):
    entries.extend(load_json(p))

# Build sign -> list of entries
sign_to_items = defaultdict(list)
for e in entries:
    gloss = e.get('gloss') or e.get('label')
    if not gloss:
        continue
    sign = gloss.upper()
    if sign in existing_signs:
        continue
    sign_to_items[sign].append(e)

# Choose top 75 signs with most entries
sorted_signs = sorted(sign_to_items.items(), key=lambda kv: len(kv[1]), reverse=True)[:75]
selected_signs = {sign: items for sign, items in sorted_signs}

fieldnames = ['sign','source_gloss','split','participant','video_file','asl_lex_code','url','start','end']
with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for sign, items in selected_signs.items():
        for e in items:
            writer.writerow({
                'sign': sign,
                'source_gloss': e.get('gloss', ''),
                'split': e.get('split', 'train'),
                'participant': e.get('signer', ''),
                'video_file': e.get('id', ''),
                'asl_lex_code': e.get('asl_lex_code', ''),
                'url': e['url'],
                'start': e.get('start_time', 0),
                'end': e.get('end_time', 0)
            })
print(f"Wrote {OUT_CSV} with {sum(len(v) for v in selected_signs.values())} rows for {len(selected_signs)} signs.")
