
import numpy as np
import pytest

from brain import PrefixTrieMask


CANDIDATES = ["open_app", "close_app", "open_site", "none"]
VOCAB = list(dict.fromkeys(
    ['"', '"}'] +
    [char for candidate in CANDIDATES for char in candidate] +
    ["invalid"]
))


@pytest.fixture
def trie():
    return PrefixTrieMask(CANDIDATES, VOCAB, {'"', '"}'})


def expected_allowed(prefix, piece):
    return (
        (prefix in CANDIDATES and piece in {'"', '"}'})
        or any(c.startswith(prefix + piece) for c in CANDIDATES)
    )


def test_every_mask_matches_expected_logic(trie):
    for prefix, mask in trie.masks.items():
        for tid, piece in enumerate(VOCAB):
            assert mask[tid] == expected_allowed(prefix, piece), (
                f"Mismatch at prefix={prefix!r}, token={piece!r}"
            )


def test_every_candidate_is_reachable(trie):
    for candidate in CANDIDATES:
        prefix = ""

        for char in candidate:
            mask = trie.get_mask(prefix)

            assert any(
                mask[i] and piece == char
                for i, piece in enumerate(VOCAB)
            )

            prefix += char

        mask = trie.get_mask(prefix)

        assert mask[0]  # closing quote
        assert mask[1]  # closing quote + brace


def test_invalid_prefix_rejected(trie):
    with pytest.raises(KeyError):
        trie.get_mask("invalid")


def test_no_empty_masks(trie):
    for prefix, mask in trie.masks.items():
        assert mask.any(), f"Empty mask at {prefix!r}"
