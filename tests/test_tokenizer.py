
import pytest
from brain import ConstrainedEdgeBrain


def test_real_tokenizer():
    brain = ConstrainedEdgeBrain()

    try:
        tries = [
            ("actions", brain.action_trie),
            ("apps", brain.app_trie),
            ("close_apps", brain.close_app_trie),
            ("media", brain.media_trie),
            ("system", brain.sys_trie),
            ("units", brain.unit_trie),
            ("note_tags", brain.note_tag_trie),
            ("dictation", brain.dictation_trie),
        ]

        for name, trie in tries:
            for candidate in trie.candidates:
                ids = brain.llm.tokenize(
                    candidate.encode("utf-8"),
                    add_bos=False,
                    special=False,
                )

                decoded = brain.llm.detokenize(ids).decode(
                    "utf-8", errors="strict"
                )

                assert decoded == candidate, (
                    f"{name}: round-trip failed for {candidate!r}: "
                    f"{decoded!r}"
                )

                prefix = ""

                for tid in ids:
                    piece = brain.vocab_strs[tid]
                    mask = trie.get_mask(prefix)

                    assert mask[tid], (
                        f"{name}: token {tid} ({piece!r}) rejected "
                        f"at prefix {prefix!r} for {candidate!r}"
                    )

                    prefix += piece

                assert prefix == candidate

    finally:
        brain.close()
