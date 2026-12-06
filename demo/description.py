"""Build offline clip descriptions from Odin labels and migration records."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import median

from .species import reference


DATASET = Path(__file__).with_name("migration_groups.json")


def build_index(path):
    groups = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups.setdefault(row["Species"], []).append(float(row["Flight_Distance_km"]))
    return {
        "source": Path(path).name,
        "groups": {
            name.casefold(): {"name": name, "records": len(distances),
                              "median_distance_km": round(median(distances))}
            for name, distances in sorted(groups.items())
        },
    }


def describe(report, index):
    visible = Counter()
    audible = Counter()
    for frame in report["seen"]:
        labels = {bird["predictions"][0][0] for bird in frame["birds"] if bird["predictions"]}
        visible.update(sorted(labels))
    for window in report["heard"]:
        audible.update(sorted({bird["species"] for bird in window["birds"]}))

    lines = []
    for title, counts, unit, total in (
        ("Seen", visible, "frame", len(report["seen"])),
        ("Heard", audible, "window", len(report["heard"])),
    ):
        if counts:
            labels = ", ".join(f"{label} ({count}/{total} {unit}s)"
                               for label, count in counts.most_common(3))
            remaining = len(counts) - 3
            if remaining > 0:
                labels += f", +{remaining} more"
            lines.append(f"{title} predictions: {labels}.")
        else:
            lines.append(f"{title}: No bird detected across {total} {unit}s.")

    ordered = list(dict.fromkeys(label for counts in (visible, audible) for label, _ in counts.most_common(3)))
    shared = [label for label in ordered if label in visible and label in audible]
    references = [entry for label in dict.fromkeys(shared + ordered) if (entry := reference(label))]
    if references:
        first = references[0]
        note = f". {first['note']}" if first["note"] else "."
        lines.append(f"Species reference: {first['species']} ({first['scientific_name']}){note}")
    elif ordered:
        lines.append("Species reference: No catalog match for the displayed predictions.")
    else:
        lines.append("Species reference: No detection to look up.")

    labels = visible.keys() | audible.keys()
    groups = index["groups"]
    matched = {
        group for label in labels
        if (group := re.split(r"[\s-]+", label.casefold().strip())[-1]) in groups
    }
    context = [
        f"{groups[key]['name']} group: {groups[key]['records']:,} records, "
        f"{groups[key]['median_distance_km']:,} km median flight distance"
        for key in sorted(matched)
    ]
    return {
        "lines": lines,
        "references": references,
        "migration_context": context,
        "migration_source": index["source"],
    }


def load_index():
    return json.loads(DATASET.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    index = load_index()
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        report["description"] = describe(report, index)
        temporary = path.with_suffix(".description.tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


if __name__ == "__main__":
    main()
