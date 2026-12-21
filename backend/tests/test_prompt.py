"""Tests for edit-prompt parsing."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.prompt import parse_prompt


def test_target_with_color_and_protected_class():
    spec = parse_prompt("remove blue cars in the video and keep the trucks intact")
    assert spec.targets == {"car"}
    assert spec.colors == {"blue"}
    assert spec.protect == {"truck"}


def test_protected_class_never_becomes_target():
    spec = parse_prompt("remove the cars but keep the cars on the left")
    assert "car" in spec.protect
    assert "car" not in spec.targets


def test_plain_target_without_color():
    spec = parse_prompt("remove the person walking")
    assert spec.targets == {"person"}
    assert spec.colors == set()
    assert spec.protect == set()


def test_multiple_targets():
    spec = parse_prompt("remove people and bikes")
    assert spec.targets == {"person", "bicycle"}


def test_synonyms_map_to_coco_classes():
    assert parse_prompt("erase the automobiles").targets == {"car"}
    assert parse_prompt("delete the pedestrians").targets == {"person"}
    assert parse_prompt("remove the lorries").targets == {"truck"}


def test_multiword_class_not_split():
    spec = parse_prompt("remove the traffic lights")
    assert spec.targets == {"traffic light"}


def test_prompt_without_known_object_is_empty():
    spec = parse_prompt("make it look cinematic")
    assert spec.is_empty


def test_describe_is_human_readable():
    spec = parse_prompt("remove red cars but preserve the bus")
    text = spec.describe()
    assert "red" in text and "car" in text and "bus" in text


@pytest.mark.parametrize(
    "prompt,color",
    [
        ("remove blue cars", "blue"),
        ("remove the white van", "white"),
        ("remove black cars", "black"),
        ("remove silver cars", "silver"),
    ],
)
def test_color_extraction(prompt, color):
    assert color in parse_prompt(prompt).colors
