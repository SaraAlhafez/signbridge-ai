import json, csv, pathlib, os
from collections import defaultdict

BASE = pathlib.Path(r"C:\asl_citizen_download")
TRAIN = BASE / "MSASL_train.json"
VAL   = BASE / "MSASL_val.json"
TEST  = BASE / "MSASL_test.json"
EXISTING_CSV = BASE / "selected_asl_citizen_25.csv"
OUT_CSV = BASE / "selected_msasl_100.csv"

# Load existing signs (upper case)
existing_signs = set()
with open(EXISTING_CSV, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        existing_signs.add(row['sign'].upper())

# Load JSON entries
entries = []
for p in (TRAIN, VAL, TEST):
    with open(p, encoding='utf-8') as f:
        entries.extend(json.load(f))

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

# Write CSV with required columns (match your existing schema)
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
                'video_file': e.get('id', ''),  # we will use YouTube ID as filename placeholder
                'asl_lex_code': e.get('asl_lex_code', ''),
                'url': e['url'],
                'start': e.get('start_time', 0),
                'end': e.get('end_time', 0)
            })
print(f"Wrote {OUT_CSV} with {sum(len(v) for v in selected_signs.values())} rows for {len(selected_signs)} signs.")