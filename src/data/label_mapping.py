"""Map public egocentric dataset action labels onto our 5 image classes.

v1 source = Charades-Ego. Charades ships `Charades_v1_classes.txt` mapping class
ids (c000..c156) to free-text descriptions like "Someone is reading a book".
Rather than hardcode brittle ids, we keyword-match the description text -> our
class. Tune the keyword rules below as you inspect what actually lands in each
bucket.

`other` is assigned by the extractor to frames from non-matching segments; it is
not produced here.
"""
from __future__ import annotations

# our_class -> list of (all-of) keyword groups. A description matches a class if
# ANY group matches, where a group matches if ALL its keywords are present.
KEYWORD_RULES: dict[str, list[list[str]]] = {
    "reading": [
        ["read", "book"],
        ["read", "paper"],
        ["read", "magazine"],
        ["read", "newspaper"],
        ["read", "notebook"],
    ],
    # studying = active use of paper/notebook. Charades phrases this as c145
    # "Working on paper/notebook" (no "writ"/"study" keyword), so ["work",...] is
    # the rule that actually fires. Checked BEFORE computer_work, but harmless:
    # "Working on a laptop" has no paper/notebook token. Holding/Putting/Taking a
    # notebook (c115-c117) are transport — intentionally excluded (-> other).
    "studying": [
        ["work", "paper"],
        ["work", "notebook"],
        ["writ", "notebook"],
        ["writ", "paper"],
        ["study"],
        ["homework"],
    ],
    # ACTIVE-USE ONLY. Charades laptop labels split into engagement
    # ("Watching a laptop", "Working/Playing on a laptop") and manipulation/
    # transport ("Holding/Opening/Putting/Taking a laptop"). A frame of someone
    # CARRYING a closed laptop looks nothing like working on one, so the
    # transport classes are excluded — they only blur a 4-class INT8 model.
    # Bare ["laptop"]/["computer"] are intentionally NOT used (they grabbed the
    # transport classes). Require an engagement verb.
    "computer_work": [
        ["watch", "laptop"],
        ["work", "laptop"],
        ["play", "laptop"],
        ["typ", "keyboard"],
    ],
    # NOTE: bare ["phone"] is intentionally NOT used — it would grab
    # "Talking on a phone/camera" (a call posture, not scrolling, and it
    # overlaps the excluded `talking` activity). Require an action verb so
    # "Talking on a phone" stays unmatched.
    #
    # Unlike the laptop, in-hand IS the engaged/distracted posture for a phone
    # (you use it held), so "Holding"/"Playing with" a phone are kept. But
    # "Taking"/"Putting" a phone somewhere are reach/transport frames that would
    # cause false distraction warnings — excluded.
    "phone_scrolling": [
        ["hold", "phone"],
        ["play", "phone"],
        ["scroll"],
        ["text", "phone"],
    ],
}


def map_description(description: str, classes: list[str],
                    label_merge: dict[str, str] | None = None) -> str | None:
    """Return our class for a source action description, or None if no match
    (caller may treat None segments as `other`)."""
    desc = description.lower()
    merge = label_merge or {}
    for cls, groups in KEYWORD_RULES.items():
        for group in groups:
            if all(kw in desc for kw in group):
                cls = merge.get(cls, cls)
                return cls if cls in classes else None
    return None


def load_charades_classes(classes_txt: str) -> dict[str, str]:
    """Parse Charades_v1_classes.txt -> {class_id: description}."""
    mapping: dict[str, str] = {}
    with open(classes_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cid, desc = line.split(" ", 1)
            mapping[cid] = desc
    return mapping
