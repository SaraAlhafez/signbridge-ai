"""Find the sign pairs the robust model mixes up, and write a short hint for each pair that
says how the two signs differ, measured from the training videos (sign_profiles.json).

Writes models_robust_109/lookalikes.json (copy of expansion_100/lookalikes.py; run with SIGNBRIDGE_MODEL_DIR=models_robust_109):
  {"pairs": {"FATHER|MOTHER": {"score": .., "hint": "FATHER is signed at your forehead. MOTHER is signed at your chin."}},
   "by_sign": {"FATHER": ["MOTHER", ...]}}

A pair counts when, on the validation and test signers, one sign was predicted as the other or
the other was a close runner-up (probability >= 0.10). Only pairs with a clear measured
difference (height, one/two hands, open/closed hand, movement size) get a hint.
Run: venv\\Scripts\\python.exe expansion_more\\lookalikes_109.py
"""
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT), str(ROOT / "expansion_100")]
import main  # noqa: E402

OUT = ROOT / "models_robust_109" / "lookalikes.json"


def place(h):
    """Height of the signing hand (shoulder widths below the shoulder line) -> words."""
    if h < -0.45:
        return "at your forehead"
    if h < -0.15:
        return "near your eyes and nose"
    if h < 0.2:
        return "at your chin and mouth"
    if h < 0.75:
        return "in front of your chest"
    return "low, near your stomach"


def hand_shape(o):
    if o >= 1.6:
        return "an open hand"
    if o <= 1.3:
        return "a closed hand (fist)"
    return "a bent, half-closed hand"


# How each sign is made, in a few words (the common citation forms). Written by hand because the
# body measurements above cannot describe handshapes and paths reliably (e.g. they placed WE at
# the chin; WE touches one shoulder, then the other). A pair gets a hint only when BOTH signs are
# described here; otherwise it gets none rather than a wrong one.
HOW_MADE = {
    "FATHER": "open hand, thumb taps your forehead",
    "MOTHER": "open hand, thumb taps your chin",
    "FINE": "open hand, thumb taps your chest",
    "HELLO": "flat hand starts at your forehead and moves out, like a salute",
    "HELP": "both hands: a thumb-up fist rests on your flat palm and both lift up",
    "SORRY": "one fist circles on your chest",
    "PLEASE": "one flat hand circles on your chest",
    "SCHOOL": "flat hand claps twice on your other palm",
    "STOP": "edge of your flat hand chops down once onto your other palm",
    "NICE": "flat hand slides across your other palm",
    "AGAIN": "bent hand flips over into your other palm",
    "WRITE": "pinched fingers, like holding a pen, slide across your palm",
    "SAD": "both open hands move down in front of your face",
    "WAIT": "both hands held to one side, fingers wiggle",
    "NIGHT": "bent hand arcs down over your other wrist",
    "SLOW": "one hand slides slowly up the back of your other hand",
    "TIME": "index finger taps the back of your wrist",
    "ME": "point to your own chest",
    "WE": "index finger touches one shoulder, then the other",
    "YOU": "point forward at the other person",
    "HOW": "both bent hands, knuckles together, roll forward",
    "TIRED": "bent hands on your chest drop downward",
    "LEARN": "grab from your palm and bring it to your forehead",
    "STUDENT": "like LEARN, then both flat hands slide down your sides",
    "COME": "index fingers curl toward you",
    "WHY": "touch your forehead, then pull away into a Y-hand",
    "PHONE": "Y-hand (thumb and pinky out) at your ear",
    "BROTHER": "L-hand at your forehead drops onto your other hand",
    "SISTER": "L-hand at your jaw drops onto your other hand",
    "COFFEE": "one fist grinds in a circle on top of the other fist",
    "DRINK": "C-hand tips toward your mouth, like a cup",
    "EAT": "fingertips pinched together tap your mouth",
    "NEED": "bent index finger moves down twice",
    "KNOW": "fingertips tap your forehead",
    "THINK": "index finger touches your forehead",
    "LOVE": "both fists crossed over your chest",
    "WANT": "both clawed hands pull toward you",
    "UNDERSTAND": "fist near your forehead, index finger flicks up",
    "YES": "fist nods up and down",
    "NO": "index and middle finger snap onto your thumb",
    "DOCTOR": "fingertips tap the inside of your other wrist",
    "WATER": "W-hand (three fingers up) taps your chin",
    "MORE": "fingertips of both hands tap together",
    "MILK": "one hand squeezes open and closed, like milking",
    "GOOD": "flat hand moves down from your chin onto your other palm",
    "THANK YOU": "flat hand moves forward from your chin",
    "HAPPY": "flat hand brushes up your chest",
    "FEEL": "middle finger brushes up your chest",
    "MY": "flat hand on your chest",
    "YOUR": "flat palm pushes forward toward the other person",
    "WHERE": "index finger up, shakes side to side",
    "WHAT": "both open hands, palms up, shake a little",
    "DEAF": "index finger touches near your ear, then near your mouth",
    "HEARING": "index finger circles forward in front of your mouth",
    "CAR": "both fists hold and turn a steering wheel",
    "DRIVE": "both fists hold a steering wheel and move forward",
    "BOOK": "flat palms together open like a book",
    "READ": "V-fingers move down over your flat palm, like eyes reading",
    "SEE": "V-fingers move forward from your eyes",
    "SLEEP": "open hand closes as it moves down over your face",
    "HUNGRY": "C-hand moves down your chest",
    "THANK": "flat hand moves forward from your chin",
}


def contrast(a, b, P):
    if a in HOW_MADE and b in HOW_MADE:
        return f"{a}: {HOW_MADE[a]}. {b}: {HOW_MADE[b]}."
    return ""


def measured_contrast(a, b, P):
    """Not used for hints (see HOW_MADE); kept to show what the body measurements say."""
    pa, pb = P.get(a, {}), P.get(b, {})
    parts = []   # (strength, text)

    ba, bb = pa.get("both", [0, 0, 0])[1], pb.get("both", [0, 0, 0])[1]
    if abs(ba - bb) >= 0.5:
        one, two = (a, b) if ba < bb else (b, a)
        parts.append((abs(ba - bb) * 2, f"{one} uses one hand. {two} uses both hands."))

    if "height" in pa and "height" in pb:
        ha, hb = pa["height"][1], pb["height"][1]
        if abs(ha - hb) >= 0.3 and place(ha) != place(hb):
            parts.append((abs(ha - hb) * 2, f"{a} is signed {place(ha)}. {b} is signed {place(hb)}."))

    if "open_dom" in pa and "open_dom" in pb:
        oa, ob = pa["open_dom"][1], pb["open_dom"][1]
        if abs(oa - ob) >= 0.35 and hand_shape(oa) != hand_shape(ob):
            parts.append((abs(oa - ob) * 1.5, f"{a} uses {hand_shape(oa)}. {b} uses {hand_shape(ob)}."))

    if "v_range" in pa and "v_range" in pb:
        va, vb = pa["v_range"][1], pb["v_range"][1]
        big, small = (a, b) if va > vb else (b, a)
        if max(va, vb) >= 0.6 and max(va, vb) >= 2.0 * max(min(va, vb), 0.05):
            parts.append((max(va, vb) - min(va, vb), f"{big} moves up and down a lot. {small} keeps the movement small."))

    parts.sort(reverse=True)
    return " ".join(t for _, t in parts[:2])


def main_():
    main.load_ai_model()
    cls = list(main.classes)
    P = json.loads((ROOT / "models_robust_109" / "sign_profiles.json").read_text(encoding="utf-8"))
    rows = []
    for c in (ROOT / "selected_asl_citizen_25.csv", ROOT / "expansion_100" / "selected_asl_citizen_new75.csv", ROOT / "expansion_more" / "selected_asl_citizen_new9.csv"):
        rows += [r for r in csv.DictReader(open(c, encoding="utf-8")) if r["split"] in ("val", "test")]
    score = Counter()
    for r in rows:
        f = ROOT / "expansion_100" / "landmarks_raw" / f"{r['video_file']}.npy"
        if not f.exists():
            f = ROOT / "expansion_more" / "landmarks_raw" / f"{r['video_file']}.npy"
        if not f.exists():
            continue
        p = main._classify32(main.resample_sequence(np.load(f).astype(np.float32), 32))
        truth = r["sign"]
        for i in np.argsort(p)[::-1][:3]:
            other = cls[int(i)]
            if other == truth:
                continue
            if i == np.argmax(p):
                score[tuple(sorted((truth, other)))] += 2      # predicted as the other sign
            elif p[i] >= 0.10:
                score[tuple(sorted((truth, other)))] += 1      # close runner-up
    # Pairs a learner reported mixing up live (FATHER read as MOTHER, HELP read as SORRY)
    for pair in (("FATHER", "MOTHER"), ("HELP", "SORRY")):
        score[tuple(sorted(pair))] += 10

    pairs, by_sign = {}, {}
    for (a, b), s in score.most_common():
        if s < 2:
            break
        hint = contrast(a, b, P)
        if not hint:
            continue
        pairs[f"{a}|{b}"] = {"score": s, "hint": hint}
        for x, y in ((a, b), (b, a)):
            lst = by_sign.setdefault(x, [])
            if len(lst) < 3:
                lst.append(y)
    OUT.write_text(json.dumps({"pairs": pairs, "by_sign": by_sign, "how_made": HOW_MADE,
                               "made_by": "expansion_100/lookalikes.py"}, indent=1), encoding="utf-8")
    print(f"wrote {OUT}: {len(pairs)} look-alike pairs, {len(by_sign)} signs covered")
    for k, v in list(pairs.items())[:30]:
        print(f"  {k:22s} {v['score']:3d}  {v['hint']}")


if __name__ == "__main__":
    main_()
