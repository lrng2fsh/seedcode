"""Read-only analysis of completed research evidence; never changes promotion."""
from collections import Counter
from math import isfinite


def summarize_observations(rows):
    families = {}
    seen = set()
    for row in rows:
        key = (row["round"], row["episode"], row["action"])
        if key in seen:
            continue
        seen.add(key)
        gain = float(row["gain"])
        work = float(row["work"])
        if not isfinite(gain) or not isfinite(work) or work <= 0:
            raise ValueError("Invalid research evidence")
        family = families.setdefault(row["family"], {
            "attempts": 0, "qualified": 0, "positive_unqualified": 0,
            "nonpositive": 0, "work": 0.0, "rejection_reasons": Counter()})
        family["attempts"] += 1
        family["qualified"] += int(row["qualified"])
        family["positive_unqualified"] += int(gain > 0 and not row["qualified"])
        family["nonpositive"] += int(gain <= 0)
        family["work"] += work
        if not row["qualified"]:
            family["rejection_reasons"].update(row.get("decision", {}).get("reasons", []))
    return families
