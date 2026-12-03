"""Source-group split and paired V6 training guards; no production configuration changes."""

import hashlib
import re


def source_group(stem: str, source_stems: set[str]) -> str:
    """Resolve all alphabetic crop/flip suffixes to a verified original-image stem.

    Filename matching is only an initial correspondence. Pixel/annotation checks
    must approve the mapping in the dataset manifest before feature generation.
    """
    candidates = [
        s
        for s in source_stems
        if stem == s or (stem.startswith(s) and re.fullmatch(r"[a-z]+", stem[len(s) :]))
    ]
    if len(candidates) != 1:
        raise ValueError(f"Unresolved or ambiguous source for {stem}: {candidates}")
    return candidates[0]


def split_group(group: str, seed: str = "v6-20261203") -> str:
    value = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), 16) % 5
    return "validation" if value == 0 else "train"


def training_negative_paths(paths, source_id):
    """Filter BEFORE random-window sampling, including every fallback branch."""
    return [p for p in paths if split_group(source_id(p)) == "train"]


def assert_disjoint(records):
    groups = {}
    hashes = {}
    for record in records:
        split = record["split"]
        group = record["group"]
        digest = record["sha256"]
        for mapping, key in [(groups, group), (hashes, digest)]:
            if key in mapping and mapping[key] != split:
                raise ValueError(f"Cross-split leakage: {key}")
            mapping[key] = split
