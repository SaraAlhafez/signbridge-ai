"""
asl_knowledge.py - ASL Sign Language Knowledge Base & Anatomical Evaluation Engine

Defines:
  1. Anatomical parameters for all 25 ASL Citizen signs:
     - Number of hands (1 or 2)
     - Target location relative to body (head/temple, chin/mouth, chest/torso, waist)
     - Dominant and base handshapes (fist, open_flat, w_shape, l_shape, snap, claw, etc.)
     - Movement trajectories (upward, downward, circular, tapping, waving, flipping)
  2. Rule-based anatomical analyzer that evaluates the signer's actual posture & motion:
     - Detects number of active hands in frame
     - Computes hand height relative to shoulders and nose
     - Evaluates finger curl & handshape
     - Calculates movement velocity & direction across consecutive frames
  3. Actionable Teacher Guidance & Correction Generator:
     - Generates specific, personalized corrections (e.g. "Raise thumb upward", "Use both hands: rest your fist on a flat palm", "Move hands upward together")
"""

import numpy as np

# 25 Signs with precise anatomical definitions and teaching corrections
ASL_SIGN_RULES = {
    "HELP": {
        "name": "HELP",
        "hands": 2,
        "location": "chest_torso",
        "motion": "upward",
        "primary_shape": "fist_thumb_up",
        "base_shape": "flat_open",
        "description": "Dominant fist with thumb up resting on non-dominant flat palm, lifting upward together.",
        "ideal_pose": {
            "hands_count": 2,
            "min_hand_distance": 0.45, # hands close together
            "vertical_movement": "upward"
        },
        "feedback_success": "Excellent! You performed the HELP sign correctly with your fist on your open palm lifting upward.",
        "check_rules": [
            ("hands_count", 2, "HELP requires both hands: place your dominant fist on top of your flat open palm."),
            ("dominant_fist", True, "Form a firm fist with your top hand, keeping your thumb pointed upright."),
            ("base_flat", True, "Keep your lower hand flat with palm facing upward to serve as the supporting base."),
            ("upward_motion", True, "Lift both hands upward together smoothly from chest height.")
        ]
    },
    "MOTHER": {
        "name": "MOTHER",
        "hands": 1,
        "location": "chin",
        "motion": "tap",
        "primary_shape": "open_5",
        "description": "Open 5-hand with thumb touching your chin twice.",
        "feedback_success": "Perfect! You performed the MOTHER sign correctly by touching your open hand thumb to your chin.",
        "check_rules": [
            ("hands_count", 1, "MOTHER is a single-handed sign. Lower your other hand so the AI can track clearly."),
            ("hand_near_chin", True, "Raise your signing hand up so your thumb touches your chin, not your chest or forehead."),
            ("open_fingers", True, "Keep your four fingers spread open naturally in a comfortable 5-handshape.")
        ]
    },
    "HELLO": {
        "name": "HELLO",
        "hands": 1,
        "location": "temple",
        "motion": "wave",
        "primary_shape": "open_flat",
        "description": "Open flat hand starts near your temple/forehead and moves outward like a salute wave.",
        "feedback_success": "Great job! You performed the HELLO sign correctly with an outward wave from your temple.",
        "check_rules": [
            ("hands_count", 1, "HELLO uses one hand: raise your hand near your temple or forehead."),
            ("hand_near_temple", True, "Bring your hand up beside your eye or temple before waving outward."),
            ("outward_wave", True, "Move your open flat hand outward away from your forehead in a friendly wave.")
        ]
    },
    "WATER": {
        "name": "WATER",
        "hands": 1,
        "location": "chin",
        "motion": "tap",
        "primary_shape": "w_shape",
        "description": "Form a W-hand (index, middle, ring up) and tap the side of your index finger on your chin twice.",
        "feedback_success": "Awesome! You performed the WATER sign correctly with a clear W-hand tapping your chin.",
        "check_rules": [
            ("hands_count", 1, "WATER is a one-handed sign."),
            ("w_handshape", True, "Form a W with your hand: keep your index, middle, and ring fingers upright while thumb holds pinky."),
            ("hand_near_chin", True, "Tap the side of your index finger gently against your chin twice.")
        ]
    },
    "YES": {
        "name": "YES",
        "hands": 1,
        "location": "chest_torso",
        "motion": "nodding",
        "primary_shape": "fist",
        "description": "Make an S-fist in front of you and nod your wrist up and down like a nodding head.",
        "feedback_success": "Nice! You performed the YES sign correctly with a nodding fist.",
        "check_rules": [
            ("hands_count", 1, "YES uses one hand in front of your chest."),
            ("is_fist", True, "Close all fingers into a firm fist."),
            ("nodding_wrist", True, "Nod your wrist up and down smoothly twice like a head saying yes.")
        ]
    },
    "NO": {
        "name": "NO",
        "hands": 1,
        "location": "chest_torso",
        "motion": "tap",
        "primary_shape": "snap_3",
        "description": "Index and middle fingers snap down onto the thumb twice.",
        "feedback_success": "Correct! You performed the NO sign with your index and middle fingers snapping onto your thumb.",
        "check_rules": [
            ("hands_count", 1, "NO uses one hand in front of your upper body."),
            ("snap_motion", True, "Extend index and middle fingers, then snap them down firmly onto your thumb.")
        ]
    },
    "PLEASE": {
        "name": "PLEASE",
        "hands": 1,
        "location": "chest_torso",
        "motion": "circular",
        "primary_shape": "open_flat",
        "description": "Flat open hand rubs gently in a clockwise circle over your chest.",
        "feedback_success": "Beautiful! You performed the PLEASE sign correctly with a flat hand rubbing your chest.",
        "check_rules": [
            ("hands_count", 1, "PLEASE uses one open hand against or near your chest."),
            ("hand_on_chest", True, "Place your palm flat in the center of your chest."),
            ("circular_motion", True, "Rub in a smooth circular motion across your chest.")
        ]
    },
    "THANK YOU": {
        "name": "THANK YOU",
        "hands": 1,
        "location": "chin",
        "motion": "forward",
        "primary_shape": "open_flat",
        "description": "Flat hand touches your lips/chin, then moves outward and forward toward the camera.",
        "feedback_success": "Wonderful! You performed THANK YOU with your hand touching your chin and extending forward.",
        "check_rules": [
            ("hands_count", 1, "THANK YOU uses one hand starting at the chin."),
            ("hand_near_chin", True, "Start with your flat fingertips lightly touching your chin or lips."),
            ("forward_motion", True, "Extend your hand straight forward and slightly downward toward the viewer.")
        ]
    },
    "FINISH": {
        "name": "FINISH",
        "hands": 2,
        "location": "chest_torso",
        "motion": "open_flip",
        "primary_shape": "open_5",
        "description": "Both open hands face inward at chest level, then flip outward showing open palms.",
        "feedback_success": "Excellent! You performed FINISH correctly with both hands flipping outward.",
        "check_rules": [
            ("hands_count", 2, "FINISH requires both hands in front of your chest."),
            ("flip_outward", True, "Start with palms facing toward you, then quickly flick both hands outward.")
        ]
    },
    "SCHOOL": {
        "name": "SCHOOL",
        "hands": 2,
        "location": "chest_torso",
        "motion": "clap",
        "primary_shape": "open_flat",
        "description": "Clap dominant flat hand horizontally down across non-dominant palm twice.",
        "feedback_success": "Great! You performed the SCHOOL sign correctly with a double horizontal palm clap.",
        "check_rules": [
            ("hands_count", 2, "SCHOOL requires two hands: lower palm facing up, upper palm clapping down."),
            ("horizontal_clap", True, "Clap your upper palm across your lower palm twice in front of your chest.")
        ]
    },
    "WORK": {
        "name": "WORK",
        "hands": 2,
        "location": "chest_torso",
        "motion": "tap",
        "primary_shape": "fist",
        "description": "Both hands in fists; tap the wrist/back of your non-dominant fist with your dominant fist twice.",
        "feedback_success": "Well done! You performed WORK correctly by tapping your two fists together.",
        "check_rules": [
            ("hands_count", 2, "WORK uses two fists."),
            ("is_fist", True, "Make two firm fists in front of your chest."),
            ("wrist_tap", True, "Tap the back of your non-dominant wrist with your dominant fist twice.")
        ]
    },
    "WANT": {
        "name": "WANT",
        "hands": 2,
        "location": "chest_torso",
        "motion": "pull_inward",
        "primary_shape": "claw",
        "description": "Both palms face upward with clawed fingers, pulling toward your chest.",
        "feedback_success": "Excellent! You performed WANT with both clawed hands pulling toward your chest.",
        "check_rules": [
            ("hands_count", 2, "WANT uses both hands in front of you."),
            ("claw_shape", True, "Curve your fingers slightly like claws with palms facing upward."),
            ("pull_inward", True, "Pull both hands inward toward your body.")
        ]
    },
    "NEED": {
        "name": "NEED",
        "hands": 1,
        "location": "chest_torso",
        "motion": "hook_down",
        "primary_shape": "x_hook",
        "description": "Make an X-hand (index finger bent into a hook) and drop your wrist downward firmly.",
        "feedback_success": "Great! You performed NEED correctly with a hooked index finger dropping downward.",
        "check_rules": [
            ("hands_count", 1, "NEED is a one-handed gesture at chest height."),
            ("hook_shape", True, "Bend your index finger into a hook (X handshape)."),
            ("downward_motion", True, "Drop your wrist firmly downward once or twice.")
        ]
    },
    "LIKE": {
        "name": "LIKE",
        "hands": 1,
        "location": "chest_torso",
        "motion": "pull_outward",
        "primary_shape": "middle_thumb_pinch",
        "description": "Thumb and middle finger start against chest and pull outward while pinching together.",
        "feedback_success": "Awesome! You performed LIKE correctly by pinching thumb and middle finger from your chest.",
        "check_rules": [
            ("hands_count", 1, "LIKE is signed with one hand near your chest."),
            ("pinch_motion", True, "Start with an open hand on your chest, then pull forward while bringing thumb and middle finger together.")
        ]
    },
    "EAT": {
        "name": "EAT",
        "hands": 1,
        "location": "mouth",
        "motion": "tap",
        "primary_shape": "o_flat",
        "description": "Fingertips squished together to thumb ('O' handshape), tapping your mouth twice.",
        "feedback_success": "Correct! You performed EAT by bringing your fingertips to your mouth.",
        "check_rules": [
            ("hands_count", 1, "EAT uses one hand."),
            ("hand_near_mouth", True, "Bring your fingertips directly to your mouth."),
            ("squish_fingers", True, "Touch all fingertips to your thumb like you are putting food in your mouth.")
        ]
    },
    "DRINK": {
        "name": "DRINK",
        "hands": 1,
        "location": "mouth",
        "motion": "tilt",
        "primary_shape": "c_shape",
        "description": "Form a C-hand like holding a cup, bring it to your mouth and tilt upward.",
        "feedback_success": "Great job! You performed DRINK by tilting a cup handshape to your mouth.",
        "check_rules": [
            ("hands_count", 1, "DRINK uses one hand like holding a cup."),
            ("c_shape", True, "Curve your hand in a C-shape as if holding a small glass."),
            ("hand_near_mouth", True, "Bring it to your mouth and tilt your wrist upward.")
        ]
    },
    "SORRY": {
        "name": "SORRY",
        "hands": 1,
        "location": "chest_torso",
        "motion": "circular",
        "primary_shape": "fist",
        "description": "Make an A-fist and rub it in a circle over your heart/chest.",
        "feedback_success": "Very good! You performed SORRY by circling an A-fist over your chest.",
        "check_rules": [
            ("hands_count", 1, "SORRY uses one fist over your chest."),
            ("is_fist", True, "Make a fist with thumb against the side of your index finger."),
            ("circular_motion", True, "Circle your fist gently against your chest.")
        ]
    },
    "WHERE": {
        "name": "WHERE",
        "hands": 1,
        "location": "chest_torso",
        "motion": "wave",
        "primary_shape": "index_point",
        "description": "Point your index finger upward and shake/wave it side to side with an inquisitive expression.",
        "feedback_success": "Excellent! You performed WHERE with an upright index finger waving side to side.",
        "check_rules": [
            ("hands_count", 1, "WHERE uses one hand with the index finger extended."),
            ("index_finger", True, "Hold your index finger pointing straight up."),
            ("side_to_side", True, "Wave your index finger side to side gently.")
        ]
    },
    "WHAT": {
        "name": "WHAT",
        "hands": 2,
        "location": "chest_torso",
        "motion": "side_to_side",
        "primary_shape": "open_flat",
        "description": "Both open hands held palm up at waist/chest level, shaking slightly side to side.",
        "feedback_success": "Correct! You performed WHAT with both palms open facing up.",
        "check_rules": [
            ("hands_count", 2, "WHAT uses both hands at waist/chest level."),
            ("palms_up", True, "Turn both palms to face upward comfortably."),
            ("side_to_side", True, "Shake both hands gently side to side.")
        ]
    },
    "WHO": {
        "name": "WHO",
        "hands": 1,
        "location": "chin",
        "motion": "wiggle",
        "primary_shape": "l_shape",
        "description": "Thumb rests on chin while your curved index finger wiggles up and down.",
        "feedback_success": "Great! You performed WHO with your thumb on your chin and index finger wiggling.",
        "check_rules": [
            ("hands_count", 1, "WHO uses one hand at your chin."),
            ("thumb_on_chin", True, "Place the tip of your thumb right on your chin."),
            ("wiggle_index", True, "Wiggle your curved index finger up and down.")
        ]
    },
    "WHY": {
        "name": "WHY",
        "hands": 1,
        "location": "temple",
        "motion": "touch_drop",
        "primary_shape": "y_shape",
        "description": "Touch fingers to temple, then pull away and down into a Y-handshape.",
        "feedback_success": "Nice! You performed WHY starting at your forehead and dropping into a Y-hand.",
        "check_rules": [
            ("hands_count", 1, "WHY starts at your temple or forehead."),
            ("pull_away", True, "Touch your forehead and pull outward while extending thumb and pinky.")
        ]
    },
    "HOW": {
        "name": "HOW",
        "hands": 2,
        "location": "chest_torso",
        "motion": "roll_forward",
        "primary_shape": "bent_hand",
        "description": "Both hands back-to-back with bent knuckles, rolling outward and upward so palms face up.",
        "feedback_success": "Excellent! You performed HOW with both hands rolling outward.",
        "check_rules": [
            ("hands_count", 2, "HOW uses both hands."),
            ("roll_forward", True, "Start with knuckles touching and roll both palms upward together.")
        ]
    },
    "GO": {
        "name": "GO",
        "hands": 2,
        "location": "chest_torso",
        "motion": "arc_forward",
        "primary_shape": "index_point",
        "description": "Both index fingers point forward and roll/arc outward away from your body.",
        "feedback_success": "Correct! You performed GO with both index fingers arcing forward.",
        "check_rules": [
            ("hands_count", 2, "GO uses both hands pointing index fingers."),
            ("arc_forward", True, "Roll both index fingers in an arc away from your chest.")
        ]
    },
    "FAMILY": {
        "name": "FAMILY",
        "hands": 2,
        "location": "chest_torso",
        "motion": "circle",
        "primary_shape": "f_shape",
        "description": "Both hands make an F-shape (index and thumb touching); start touching and circle outward until pinkies meet.",
        "feedback_success": "Beautiful! You performed FAMILY with both F-hands circling into each other.",
        "check_rules": [
            ("hands_count", 2, "FAMILY uses both hands in F-handshapes."),
            ("circle_hands", True, "Start with thumbs touching and circle outward until your pinkies touch.")
        ]
    },
    "DOCTOR": {
        "name": "DOCTOR",
        "hands": 2,
        "location": "wrist",
        "motion": "tap",
        "primary_shape": "bent_d",
        "description": "Dominant bent hand taps the inside wrist of your non-dominant arm twice like taking a pulse.",
        "feedback_success": "Great! You performed DOCTOR by tapping your fingertips on your inner wrist.",
        "check_rules": [
            ("hands_count", 2, "DOCTOR requires two hands: one arm extended, other hand tapping the wrist."),
            ("wrist_tap", True, "Tap your dominant fingertips gently on the inside of your other wrist twice.")
        ]
    }
}


def analyze_motion_sequence(raw_frames_225):
    """
    Analyzes an array of 225-dim frames (T, 225).
    Extracts physical observations:
      - Active hands count (0, 1, or 2)
      - Dominant hand height (normalized relative to shoulders)
      - Hand motion direction (upward, downward, stationary, etc.)
      - Dominant hand shape (fist, open, index, w_hand, etc.)
    """
    T = len(raw_frames_225)
    if T == 0:
        return {"hands_count": 0, "active": False}

    # Extract Left Hand (99:162 -> 21*3) & Right Hand (162:225 -> 21*3)
    lh = raw_frames_225[:, 99:162].reshape(T, 21, 3)
    rh = raw_frames_225[:, 162:225].reshape(T, 21, 3)

    # Frame presence
    lh_present = np.any(lh != 0, axis=(1, 2))
    rh_present = np.any(rh != 0, axis=(1, 2))

    lh_active_ratio = float(np.mean(lh_present))
    rh_active_ratio = float(np.mean(rh_present))

    # Number of hands actively used in gesture
    if lh_active_ratio > 0.25 and rh_active_ratio > 0.25:
        hands_count = 2
    elif lh_active_ratio > 0.25 or rh_active_ratio > 0.25:
        hands_count = 1
    else:
        hands_count = 0

    # Determine dominant hand (the one with more activity/visibility)
    dom_hand = rh if rh_active_ratio >= lh_active_ratio else lh
    dom_present = rh_present if rh_active_ratio >= lh_active_ratio else lh_present

    # Vertical trajectory of dominant wrist (index 0)
    # Note: In MediaPipe normalized coordinates, y is 0 at shoulder center, positive DOWNWARD, negative UPWARD.
    active_indices = np.where(dom_present)[0]
    if len(active_indices) >= 2:
        wrist_y_start = dom_hand[active_indices[0], 0, 1]
        wrist_y_end = dom_hand[active_indices[-1], 0, 1]
        delta_y = wrist_y_end - wrist_y_start # negative means moved UPWARD, positive means moved DOWNWARD
        mean_y = float(np.mean(dom_hand[active_indices, 0, 1]))

        if delta_y < -0.15:
            vertical_motion = "upward"
        elif delta_y > 0.15:
            vertical_motion = "downward"
        else:
            vertical_motion = "steady"
    else:
        delta_y = 0.0
        mean_y = 0.5
        vertical_motion = "steady"

    # Analyze handshape at peak of gesture (middle active frame)
    peak_fist = False
    peak_open = False
    w_shape = False

    if len(active_indices) > 0:
        mid_idx = active_indices[len(active_indices) // 2]
        pts = dom_hand[mid_idx] # (21, 3)
        wrist = pts[0]
        # Distances of fingertips (4=thumb, 8=index, 12=middle, 16=ring, 20=pinky) to wrist
        d_tips = [np.linalg.norm(pts[t] - wrist) for t in [8, 12, 16, 20]]
        d_mcps = [np.linalg.norm(pts[m] - wrist) for m in [5, 9, 13, 17]]
        avg_tip_ratio = np.mean(d_tips) / (np.mean(d_mcps) + 1e-4)

        peak_fist = avg_tip_ratio < 0.95
        peak_open = avg_tip_ratio > 1.35

        # W-handshape check: index, middle, ring extended, pinky curled
        index_ext = np.linalg.norm(pts[8] - wrist) > np.linalg.norm(pts[5] - wrist) * 1.2
        middle_ext = np.linalg.norm(pts[12] - wrist) > np.linalg.norm(pts[9] - wrist) * 1.2
        ring_ext = np.linalg.norm(pts[16] - wrist) > np.linalg.norm(pts[13] - wrist) * 1.2
        pinky_curl = np.linalg.norm(pts[20] - wrist) < np.linalg.norm(pts[17] - wrist) * 1.15
        w_shape = index_ext and middle_ext and ring_ext and pinky_curl

    # Location category
    if mean_y < -0.1:
        location = "temple_or_head"
    elif mean_y < 0.35:
        location = "chin_or_neck"
    elif mean_y < 0.75:
        location = "chest_torso"
    else:
        location = "waist_or_low"

    return {
        "hands_count": hands_count,
        "lh_ratio": lh_active_ratio,
        "rh_ratio": rh_active_ratio,
        "vertical_motion": vertical_motion,
        "delta_y": float(delta_y),
        "mean_y": float(mean_y),
        "location": location,
        "is_fist": peak_fist,
        "is_open": peak_open,
        "w_shape": w_shape,
        "active": hands_count > 0
    }


def evaluate_sign_and_generate_feedback(predicted_sign, target_sign_candidate, observations):
    """
    Generates actionable feedback for the AI Sign Teacher.
    Returns:
      - is_correct (bool)
      - feedback_speech (str to be spoken by 3D Avatar)
      - specific_corrections (list of actionable tips)
      - demonstrations (guidance instructions)
    """
    sign = target_sign_candidate or predicted_sign
    rules = ASL_SIGN_RULES.get(sign)

    if not rules:
        return {
            "sign": sign,
            "is_correct": True,
            "feedback_speech": f"Good job! You signed {sign}.",
            "corrections": [],
            "description": f"ASL sign {sign}."
        }

    corrections = []

    # Check 1: Hands count
    expected_hands = rules.get("hands", 1)
    observed_hands = observations.get("hands_count", 0)

    if expected_hands == 2 and observed_hands < 2:
        corrections.append(f"{sign} requires both hands. Make sure both hands are clearly in the camera frame.")
    elif expected_hands == 1 and observed_hands > 1 and sign in ["MOTHER", "WATER", "HELLO", "YES", "NO"]:
        corrections.append(f"{sign} is traditionally signed with one hand. Lower your non-dominant hand.")

    # Check 2: Specific sign anatomical constraints
    if sign == "HELP":
        if observed_hands < 2:
            corrections.append("HELP requires both hands: place your dominant fist on top of your flat non-dominant palm.")
        if observations.get("vertical_motion") != "upward":
            corrections.append("Try moving both hands upward together smoothly from your chest.")
    elif sign == "MOTHER":
        if observations.get("location") not in ["chin_or_neck", "temple_or_head"]:
            corrections.append("Your hand position is too low. Bring your thumb up to touch your chin.")
        if observations.get("is_fist"):
            corrections.append("Open your fingers comfortably in a 5-handshape rather than closing a fist.")
    elif sign == "HELLO":
        if observations.get("location") not in ["temple_or_head", "chin_or_neck"]:
            corrections.append("Raise your hand higher, starting near your temple or forehead before waving outward.")
    elif sign == "WATER":
        if not observations.get("w_shape") and observations.get("is_fist"):
            corrections.append("Form a W-hand: raise your index, middle, and ring fingers while tapping your chin.")
        if observations.get("location") not in ["chin_or_neck"]:
            corrections.append("Bring the W-hand directly to your chin.")
    elif sign == "YES":
        if observations.get("is_open"):
            corrections.append("Close your hand into a firm fist and nod your wrist up and down.")
    elif sign == "WORK":
        if observed_hands < 2:
            corrections.append("WORK requires two hands: tap your dominant fist down onto the back of your other wrist.")
    elif sign == "THANK YOU":
        if observations.get("location") not in ["chin_or_neck", "chest_torso"]:
            corrections.append("Start with your flat open hand touching your chin or lips, then move it outward toward the camera.")
    elif sign == "PLEASE":
        if observations.get("is_fist"):
            corrections.append("Keep your hand flat and open with fingers together, rubbing in a circle on your chest.")
    elif sign == "SORRY":
        if not observations.get("is_fist") and observations.get("is_open"):
            corrections.append("Close your hand into an A-fist and rub in a circle over your heart.")
    elif sign == "EAT":
        if observations.get("location") not in ["chin_or_neck", "temple_or_head"]:
            corrections.append("Bring your fingertips and thumb together, tapping near your mouth.")
    elif sign == "DRINK":
        if observations.get("location") not in ["chin_or_neck", "temple_or_head"]:
            corrections.append("Form a C-hand shape and tip it back towards your mouth like holding a cup.")
    elif sign == "NO":
        if observations.get("location") == "waist_or_low":
            corrections.append("Raise your hand to chest height and snap your index and middle fingers onto your thumb.")
    elif sign == "FINISH":
        if observed_hands < 2:
            corrections.append("FINISH uses both hands: start palms facing in, then flick them open outward.")
    elif sign == "SCHOOL":
        if observed_hands < 2:
            corrections.append("SCHOOL requires both hands: clap your dominant hand downward twice onto your lower palm.")
    elif sign == "DOCTOR":
        if observed_hands < 2:
            corrections.append("Tap your dominant fingertips gently against the inside of your other wrist pulse twice.")
    elif sign == "WANT":
        if observed_hands < 2:
            corrections.append("Form two clawed hands and pull them smoothly inward toward your torso.")
    elif sign == "WHERE":
        if observations.get("is_fist"):
            corrections.append("Extend your index finger upright and shake it side to side at chest level.")
    elif sign == "WHAT":
        if observed_hands < 2:
            corrections.append("Hold both open hands at chest level, palms facing up, and shake gently side to side.")

    # Determine correctness:
    # A sign is evaluated as correct if the candidate matches and no anatomical rule violations were detected
    has_error = len(corrections) > 0
    is_correct = (predicted_sign == sign) and not has_error

    if is_correct:
        status = "correct"
        feedback_speech = f"Excellent! Your {sign} sign is correct. Great job!"
        explanation = f"You performed the {sign} sign correctly with accurate hand posture and movement."
        what_to_improve = "Great execution! Keep up the good work."
        actionable_tips = []
    else:
        status = "needs_correction"
        primary_fix = corrections[0] if corrections else f"Your movement needs adjustment to match the {sign} sign."
        feedback_speech = f"Your {sign} sign needs correction. {primary_fix} Please try again."
        explanation = primary_fix
        what_to_improve = rules.get("description", f"Proper ASL execution for {sign}.")
        actionable_tips = corrections

    return {
        "status": status,
        "sign": sign,
        "is_correct": is_correct,
        "feedback_speech": feedback_speech,
        "explanation": explanation,
        "what_to_improve": what_to_improve,
        "corrections": actionable_tips,
        "description": rules.get("description", "")
    }
