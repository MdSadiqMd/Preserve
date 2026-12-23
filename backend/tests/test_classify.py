"""Tests for routing an edit prompt to the least generative operation."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.edits.classify import EditOperation, classify_edit


def test_removal_routes_to_remove():
    spec = classify_edit("remove the car")
    assert spec.operation is EditOperation.REMOVE
    assert spec.target.targets == {"car"}


def test_removal_keeps_protect_and_colour_filters():
    spec = classify_edit("remove blue cars and keep the trucks intact")
    assert spec.operation is EditOperation.REMOVE
    assert spec.target.targets == {"car"}
    assert spec.target.colors == {"blue"}
    assert spec.target.protect == {"truck"}


@pytest.mark.parametrize(
    "prompt,colour",
    [
        ("make the car red", "red"),
        ("change the car to blue", "blue"),
        ("recolor the car to green", "green"),
        ("paint the bus yellow", "yellow"),
        ("make the car black", "black"),
    ],
)
def test_colour_requests_route_to_conventional_recolor(prompt, colour):
    """A colour change must not reach a generative model — 3.3 of the spec."""
    spec = classify_edit(prompt)
    assert spec.operation is EditOperation.RECOLOR
    assert spec.new_color == colour


def test_selector_colour_is_kept_but_result_colour_is_not_a_filter():
    """In 'make the blue car red', blue selects and red is the outcome."""
    spec = classify_edit("make the blue car red")
    assert spec.operation is EditOperation.RECOLOR
    assert spec.new_color == "red"
    assert spec.target.colors == {"blue"}, "selector colour must survive"
    assert "red" not in spec.target.colors, "result colour must not filter selection"


def test_replacement_target_excludes_the_replacement_noun():
    """'replace the car with a truck' must not also select trucks for editing."""
    spec = classify_edit("replace the car with a truck")
    assert spec.operation is EditOperation.REPLACE
    assert spec.target.targets == {"car"}
    assert "truck" not in spec.target.targets
    assert "truck" in spec.replacement


@pytest.mark.parametrize(
    "prompt,target,replacement_word",
    [
        ("change the car into a bus", "car", "bus"),
        ("swap the person with a dog", "person", "dog"),
        ("replace the car with a red truck", "car", "truck"),
    ],
)
def test_object_results_route_to_replace(prompt, target, replacement_word):
    spec = classify_edit(prompt)
    assert spec.operation is EditOperation.REPLACE
    assert spec.target.targets == {target}
    assert replacement_word in spec.replacement


def test_coloured_replacement_is_a_replacement_not_a_recolor():
    spec = classify_edit("replace the car with a red truck")
    assert spec.operation is EditOperation.REPLACE
    assert spec.new_color is None


def test_protect_clause_survives_a_recolor():
    spec = classify_edit("make the red car blue but keep the trucks intact")
    assert spec.operation is EditOperation.RECOLOR
    assert spec.new_color == "blue"
    assert spec.target.colors == {"red"}
    assert spec.target.protect == {"truck"}


@pytest.mark.parametrize(
    "prompt,replacement_word",
    [
        # The result names a subject the detector's vocabulary does not contain, so
        # recognising it cannot depend on the COCO class list.
        ("replace the car with a yellow taxi", "taxi"),
        ("swap the person with a police officer", "officer"),
        ("replace the car with a vintage motorbike", "vintage"),
    ],
)
def test_unknown_result_nouns_still_route_to_replace(prompt, replacement_word):
    spec = classify_edit(prompt)
    assert spec.operation is EditOperation.REPLACE
    assert replacement_word in spec.replacement
    assert spec.new_color is None, "a coloured replacement is not a recolour"


@pytest.mark.parametrize(
    "prompt,colour",
    [
        ("change the car to a bright red one", "red"),
        ("make the car a dark green colour", "green"),
    ],
)
def test_colour_with_filler_words_is_still_a_recolor(prompt, colour):
    spec = classify_edit(prompt)
    assert spec.operation is EditOperation.RECOLOR
    assert spec.new_color == colour


def test_freeform_prompt_never_raises_and_falls_back_to_edit():
    # The user is free to phrase things however they like; an unusual instruction
    # becomes a localized instruction-guided edit rather than an error. Preservation
    # of the surroundings is enforced by the composite, not by the phrasing.
    for prompt in [
        "make it cinematic",
        "only one girl not this whole one",
        "brighten the sky a bit",
        "asdf qwerty",
    ]:
        spec = classify_edit(prompt)
        assert spec.operation is EditOperation.EDIT
        assert spec.instruction == prompt.strip()
        assert spec.target_phrase, "a subject phrase for grounding must be populated"


def test_open_vocabulary_target_is_not_limited_to_coco():
    # "dress" is not a COCO class, but the request must still resolve.
    spec = classify_edit("make her dress red")
    assert spec.operation is EditOperation.RECOLOR
    assert spec.new_color == "red"
    assert "dress" in spec.target_phrase


def test_describe_is_human_readable():
    assert "red" in classify_edit("make the car red").describe()
    assert "truck" in classify_edit("replace the car with a truck").describe()


def test_reveal_surface_handles_plurals():
    from preserve.edits.classify import reveal_surface

    assert reveal_surface("their caps", "person") == reveal_surface("his cap", "person")
    assert "eyes" in reveal_surface("glasses", "person")
    assert reveal_surface("the widget", "person") == "the person's own surface"


def test_wants_multiple():
    from preserve.edits.classify import wants_multiple

    assert wants_multiple("remove their caps")
    assert wants_multiple("remove both hats")
    assert wants_multiple("remove the caps")
    assert not wants_multiple("remove his cap")
    assert not wants_multiple("remove his glasses")
    assert not wants_multiple("remove the popsicle")


def test_is_wearable():
    from preserve.edits.classify import is_wearable

    assert is_wearable("his hat") and is_wearable("glasses") and is_wearable("the logo")
    assert not is_wearable("the car")


def test_is_flat_surface_target():
    from preserve.edits.classify import is_flat_surface_target

    assert is_flat_surface_target("the logo") and is_flat_surface_target("stickers")
    assert not is_flat_surface_target("his cap")
