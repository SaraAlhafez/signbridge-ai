"""
select_new.py - Step 1 of adding DO and more pronouns (100 -> 109 signs).

Builds expansion_more/selected_asl_citizen_new9.csv from the OFFICIAL ASL Citizen splits
(../expansion_100/meta, read only), keeping each video's real split and participant so the
test set stays signer-independent. Nothing outside expansion_more/ is written.

In ASL one sign covers several English words, so the app shows a combined name:
  DO   -> "DO / DOES"        (ASL Citizen gloss DODO)
  HE   -> "HE / SHE / IT"    (pointing sign)
  HIS  -> "HIS / HER / ITS"  (flat-hand possessive)
  THEY -> "THEY / THEM"
"""
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
META = HERE.parent / "expansion_100" / "meta"
OUT = HERE / "selected_asl_citizen_new9.csv"

# display name -> exact ASL Citizen gloss
NEW_9 = {
    "DO": "DODO", "HE": "HE", "HIS": "HIS", "THEY": "THEY1", "US": "US",
    "OUR": "OUR", "MINE": "MINE", "MYSELF": "MYSELF", "YOURSELF": "YOURSELF",
}


def main():
    gloss_to_sign = {g: s for s, g in NEW_9.items()}
    rows = []
    for split in ("train", "val", "test"):
        with open(META / f"{split}.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                sign = gloss_to_sign.get(r["Gloss"])
                if sign:
                    rows.append({"sign": sign, "source_gloss": r["Gloss"], "split": split,
                                 "participant": r["Participant ID"], "video_file": r["Video file"],
                                 "asl_lex_code": r["ASL-LEX Code"]})
    missing = set(NEW_9) - {r["sign"] for r in rows}
    assert not missing, missing
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c = Counter((r["sign"], r["split"]) for r in rows)
    for s in NEW_9:
        print(f"{s:9s} train {c[(s,'train')]:3d}  val {c[(s,'val')]:2d}  test {c[(s,'test')]:3d}")
    print(f"{len(rows)} videos -> {OUT.name}")


if __name__ == "__main__":
    main()
