import pytest

from scripts.v6_protocol import (
    assert_disjoint,
    source_group,
    split_group,
    training_negative_paths,
)


def test_augmented_crops_share_original_split():
    stems = {"crop001001", "person_and_bike_001"}
    for original in stems:
        for suffix in ["", "a", "b", "f"]:
            assert source_group(original + suffix, stems) == original
            assert split_group(source_group(original + suffix, stems)) == split_group(original)


def test_unresolved_crop_is_not_silently_assigned():
    with pytest.raises(ValueError):
        source_group("unknown001a", {"crop001001"})


def test_random_fallback_cannot_see_validation_images():
    paths = [f"negative_{i}" for i in range(100)]
    selected = training_negative_paths(paths, lambda p: p)
    assert selected and len(selected) < len(paths)
    assert all(split_group(p) == "train" for p in selected)


@pytest.mark.parametrize("same_group", [False, True])
def test_split_leakage_fails(same_group):
    records = [
        dict(group="a", sha256="x", split="train"),
        dict(
            group="a" if same_group else "b", sha256="y" if same_group else "x", split="validation"
        ),
    ]
    with pytest.raises(ValueError):
        assert_disjoint(records)
