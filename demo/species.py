"""Offline species lookup using the BirdNET+ v3 Global 12K label catalog."""
import csv
from functools import lru_cache
from pathlib import Path
import re


FACTS = {
    "indian peafowl": (
        "Males have bright blue plumage and a long train marked with eyespots.",
        "https://www.allaboutbirds.org/guide/Indian_Peafowl/id",
    ),
    "great spotted woodpecker": (
        "Look for bold black-and-white plumage and a splash of red under the tail.",
        "https://www.rspb.org.uk/birds-and-wildlife/great-spotted-woodpecker",
    ),
    "great tit": (
        "Look for a black head and white cheeks. Its song often repeats two notes.",
        "https://www.rspb.org.uk/birds-and-wildlife/great-tit",
    ),
    "coal tit": (
        "Look for the white patch on the back of its black-capped head.",
        "https://www.rspb.org.uk/birds-and-wildlife/coal-tit/",
    ),
    "eurasian wren": (
        "A tiny brown bird that often holds its short tail cocked upright.",
        "https://www.rspb.org.uk/birds-and-wildlife/wren/",
    ),
    "american white pelican": (
        "A large white waterbird with a long yellow bill and an expandable throat pouch.",
        "https://www.allaboutbirds.org/guide/American_White_Pelican/id",
    ),
    "pygmy nuthatch": (
        "A small songbird with a short, square tail and a straight, pointed bill.",
        "https://www.allaboutbirds.org/guide/Pygmy_Nuthatch/id",
    ),
}


def normalize(label):
    return " ".join(re.sub(r"[^\w]+", " ", label.casefold()).split())


@lru_cache(maxsize=1)
def catalog():
    with Path(__file__).with_name("birdnet_species.tsv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    names = {normalize(row["scientific_name"]): row for row in rows}
    duplicates = set()
    for row in rows:
        key = normalize(row["common_name"])
        if key in names and names[key] != row:
            duplicates.add(key)
        names[key] = row
    for key in duplicates:
        del names[key]
    names["troglodytes troglodytes"] = names["nannus troglodytes"]
    return names


def reference(label):
    names = catalog()
    key = normalize(label)
    row = names.get(key)
    # A scientific trinomial can be linked to a known species without relabeling it.
    if row is None and re.fullmatch(r"[A-Z][a-z]+ [a-z]+ [a-z]+", label):
        row = names.get(" ".join(key.split()[:2]))
    if row is None:
        return None
    name = row["common_name"]
    note, url = FACTS.get(normalize(name), ("", ""))
    if not url and row["ebird_code"]:
        url = f"https://ebird.org/species/{row['ebird_code']}"
    return {"label": label, "species": name, "scientific_name": row["scientific_name"],
            "note": note, "url": url}
