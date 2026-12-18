"""
select_75.py - Step 2 of the 100-sign expansion.

Builds expansion_100/selected_asl_citizen_new75.csv from the OFFICIAL ASL Citizen
splits (meta/train.csv, val.csv, test.csv). Unlike scripts/make_100_select.py it keeps
each video's real split and participant, so the test set stays signer-independent.

The 75 signs were chosen for building simple sentences with the existing 25
(pronouns, verbs, feelings, time, places). Where ASL Citizen has several variants of a
word (e.g. FINE1/FINE2) one specific variant is used; "sign" is the display name.
"""
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
META = HERE / "meta"
OUT = HERE / "selected_asl_citizen_new75.csv"

# display name -> exact ASL Citizen gloss
NEW_75 = {
    # People
    "ME": "ME", "YOU": "YOU", "MY": "MY", "YOUR": "YOUR", "WE": "WE", "FRIEND": "FRIEND",
    "FATHER": "FATHER", "BROTHER": "BROTHER", "SISTER": "SISTER", "BABY": "BABY1",
    "TEACHER": "TEACHER", "STUDENT": "STUDENT",
    # Actions
    "HAVE": "HAVE", "LOVE": "LOVE", "KNOW": "KNOW", "UNDERSTAND": "UNDERSTAND", "LEARN": "LEARN",
    "SIGN": "SIGN", "COME": "COME", "STOP": "STOP", "WAIT": "WAIT", "SEE": "SEE", "MEET": "MEET",
    "PLAY": "PLAY", "SLEEP": "SLEEP", "READ": "READ", "WRITE": "WRITE", "FEEL": "FEEL",
    "THINK": "THINK", "GIVE": "GIVE", "BUY": "BUY", "CAN": "CAN1", "TELL": "TELL", "ASK": "ASK",
    "MAKE": "MAKE", "DRIVE": "DRIVE",
    # Feelings and describing words
    "GOOD": "GOOD", "BAD": "BAD", "HAPPY": "HAPPY", "SAD": "SAD", "TIRED": "TIRED", "SICK": "SICK",
    "HOT": "HOT", "COLD": "COLD", "HUNGRY": "HUNGRY", "FINE": "FINE1", "NICE": "NICE",
    "MORE": "MORE", "AGAIN": "AGAIN", "SLOW": "SLOW", "BUSY": "BUSY", "READY": "READY",
    # Time
    "NOW": "NOW", "TODAY": "TODAY", "TOMORROW": "TOMORROW", "YESTERDAY": "YESTERDAY",
    "MORNING": "MORNING", "NIGHT": "NIGHT1", "TIME": "TIME", "LATER": "LATER", "WEEK": "WEEK",
    # Places and things
    "HOME": "HOME", "BATHROOM": "BATHROOM", "HOSPITAL": "HOSPITAL1", "CAR": "CAR", "BOOK": "BOOK",
    "MILK": "MILK1", "COFFEE": "COFFEE", "PHONE": "PHONE", "MONEY": "MONEY1", "NAME": "NAME",
    # Other
    "DEAF": "DEAF1", "HEARING": "HEARING", "WHEN": "WHEN", "NOT": "NOT",
}

CATEGORY = {}
for group, names in {
    "People": "ME YOU MY YOUR WE FRIEND FATHER BROTHER SISTER BABY TEACHER STUDENT",
    "Actions": "HAVE LOVE KNOW UNDERSTAND LEARN SIGN COME STOP WAIT SEE MEET PLAY SLEEP READ WRITE FEEL THINK GIVE BUY CAN TELL ASK MAKE DRIVE",
    "Feelings": "GOOD BAD HAPPY SAD TIRED SICK HOT COLD HUNGRY FINE NICE MORE AGAIN SLOW BUSY READY",
    "Time": "NOW TODAY TOMORROW YESTERDAY MORNING NIGHT TIME LATER WEEK",
    "Places & Things": "HOME BATHROOM HOSPITAL CAR BOOK MILK COFFEE PHONE MONEY NAME",
    "Other": "DEAF HEARING WHEN NOT",
}.items():
    for n in names.split():
        CATEGORY[n] = group


def main():
    assert len(NEW_75) == 75, len(NEW_75)
    gloss_to_sign = {g: s for s, g in NEW_75.items()}
    rows = []
    for split in ("train", "val", "test"):
        with open(META / f"{split}.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                sign = gloss_to_sign.get(r["Gloss"])
                if sign:
                    rows.append({
                        "sign": sign,
                        "source_gloss": r["Gloss"],
                        "split": split,
                        "participant": r["Participant ID"],
                        "video_file": r["Video file"],
                        "asl_lex_code": r["ASL-LEX Code"],
                    })
    found = {r["sign"] for r in rows}
    missing = set(NEW_75) - found
    assert not missing, f"not in ASL Citizen: {missing}"

    # Signer independence check: no participant in two splits
    seen = {}
    for r in rows:
        seen.setdefault(r["participant"], set()).add(r["split"])
    leaks = {p: s for p, s in seen.items() if len(s) > 1}
    assert not leaks, f"participants in several splits: {leaks}"

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {OUT.name}: {len(rows)} videos, {len(found)} signs")
    print("split sizes:", dict(Counter(r["split"] for r in rows)))
    per = Counter(r["sign"] for r in rows)
    print("videos per sign: min", min(per.values()), "max", max(per.values()))


if __name__ == "__main__":
    main()
