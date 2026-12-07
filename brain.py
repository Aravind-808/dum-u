import time
import numpy as np
from llama_cpp import Llama

ACTIONS = [
    "open_app",
    "close_app",
    "open_site",
    "web_search",
    "youtube_search",
    "youtube_play",
    "media_ctrl",
    "sys_ctrl",
    "timer",
    "cancel_timer",
    "note",
    "none",
]
APPS = ["vscode", "spotify", "chrome", "terminal", "notepad", "calculator", "explorer"]
CLOSE_APPS = ["vscode", "spotify", "chrome", "terminal", "notepad", "calculator"]
MEDIA_CMDS = ["play_pause", "next", "prev", "mute", "vol_up", "vol_down"]
SYS_CMDS = ["lock", "minimize_all", "screenshot"]
UNITS = ["sec", "min"]


class PrefixTrieMask:
    """Precomputes O(1) boolean token masks for all prefixes of a fixed enum list."""

    def __init__(self, candidates: list[str], vocab_strs: list[str], close_tokens: set[str]):
        self.candidates = set(candidates)
        self.masks: dict[str, np.ndarray] = {}

        prefixes = {""}
        for word in candidates:
            for i in range(1, len(word) + 1):
                prefixes.add(word[:i])

        for p in prefixes:
            m = np.zeros(len(vocab_strs), dtype=bool)
            for tid, s in enumerate(vocab_strs):
                if not s:
                    continue
                if p in self.candidates and s in close_tokens:
                    m[tid] = True
                elif any(c.startswith(p + s) for c in candidates):
                    m[tid] = True
            assert m.any(), f"No valid continuation tokens for prefix {p!r}"
            self.masks[p] = m

    def get_mask(self, so_far: str) -> np.ndarray:
        return self.masks[so_far]


class ConstrainedEdgeBrain:
    def __init__(
        self,
        gguf_path: str = "models/llm/Qwen3-0.6B-Q4_K_M.gguf",
        n_threads: int = 4,
        n_gpu_layers: int = 0,
    ):
        self.llm = Llama(
            model_path=gguf_path,
            n_ctx=1536,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            logits_all=False,
            verbose=False,
        )
        self.vocab_size = self.llm.n_vocab()
        self.vocab_strs = [
            self.llm.detokenize([tid]).decode("utf-8", errors="ignore")
            for tid in range(self.vocab_size)
        ]

        bad_chars = {'"', "\\", "\n", "\r", "\t"}
        self.safe_str_mask = np.array(
            [
                len(s) > 0
                and not any(c in bad_chars for c in s)
                and all(ord(c) >= 32 for c in s)
                for s in self.vocab_strs
            ],
            dtype=bool,
        )
        self.close_str_obj_mask = np.array(
            [s in {'"', '"}'} for s in self.vocab_strs], dtype=bool
        )

        # Strictly ASCII digits so multilingual Unicode numerals aren't allowed
        self.digit_mask = np.array(
            [len(s) > 0 and s.isascii() and s.isdigit() for s in self.vocab_strs],
            dtype=bool,
        )
        self.nonzero_digit_mask = np.array(
            [
                len(s) > 0 and s.isascii() and s.isdigit() and not s.startswith("0")
                for s in self.vocab_strs
            ],
            dtype=bool,
        )
        self.close_brace_mask = np.array([s == "}" for s in self.vocab_strs], dtype=bool)

        self.action_trie = PrefixTrieMask(ACTIONS, self.vocab_strs, {'"', '"}'})
        self.app_trie = PrefixTrieMask(APPS, self.vocab_strs, {'"', '"}'})
        self.close_app_trie = PrefixTrieMask(CLOSE_APPS, self.vocab_strs, {'"', '"}'})
        self.media_trie = PrefixTrieMask(MEDIA_CMDS, self.vocab_strs, {'"', '"}'})
        self.sys_trie = PrefixTrieMask(SYS_CMDS, self.vocab_strs, {'"', '"}'})
        self.unit_trie = PrefixTrieMask(UNITS, self.vocab_strs, {'"'})

        known_sites = "youtube.com, leetcode.com, github.com, google.com, gmail.com, reddit.com, chatgpt.com"
        sys_prompt = (
            "<|im_start|>system\n"
            "You map voice commands to desktop JSON actions.\n"
            f"Valid actions: {', '.join(ACTIONS)}.\n"
            f"open_app targets: {', '.join(APPS)}.\n"
            f"close_app targets: {', '.join(CLOSE_APPS)}.\n"
            f"media_ctrl cmds: {', '.join(MEDIA_CMDS)}.\n"
            f"sys_ctrl cmds: {', '.join(SYS_CMDS)}.\n"
            f"Common sites: {known_sites}.\n"
            "Rules:\n"
            "- 'Open data structures' / 'datastructures' / 'lead code' -> open_site leetcode.com.\n"
            "- 'Start a pomodoro' -> timer 25 min.\n"
            "- 'Note ...' / 'Write down ...' / 'Remember ...' -> note.\n"
            "- Only use 'none' for accidental filler speech without an intent.\n"
            'Input: "Open VS Code" -> {"action":"open_app","target":"vscode"}\n'
            'Input: "Close Spotify" -> {"action":"close_app","target":"spotify"}\n'
            'Input: "Open data structures" -> {"action":"open_site","site":"leetcode.com"}\n'
            'Input: "Search Google for Python asyncio" -> {"action":"web_search","query":"Python asyncio"}\n'
            'Input: "Search YouTube for attention mechanism" -> {"action":"youtube_search","query":"attention mechanism"}\n'
            'Input: "Play lo-fi beats on YouTube" -> {"action":"youtube_play","query":"lo-fi beats"}\n'
            'Input: "Pause the music" -> {"action":"media_ctrl","cmd":"play_pause"}\n'
            'Input: "Next song" -> {"action":"media_ctrl","cmd":"next"}\n'
            'Input: "Turn volume up" -> {"action":"media_ctrl","cmd":"vol_up"}\n'
            'Input: "Mute audio" -> {"action":"media_ctrl","cmd":"mute"}\n'
            'Input: "Lock my screen" -> {"action":"sys_ctrl","cmd":"lock"}\n'
            'Input: "Minimize all windows" -> {"action":"sys_ctrl","cmd":"minimize_all"}\n'
            'Input: "Take a screenshot" -> {"action":"sys_ctrl","cmd":"screenshot"}\n'
            'Input: "Start a pomodoro" -> {"action":"timer","unit":"min","val":25}\n'
            'Input: "Set a 30 second timer" -> {"action":"timer","unit":"sec","val":30}\n'
            'Input: "Cancel timer" -> {"action":"cancel_timer"}\n'
            'Input: "Note check KV cache alignment tomorrow" -> {"action":"note","text":"check KV cache alignment tomorrow"}\n'
            'Input: "uh yeah anyway" -> {"action":"none"}\n'
            "<|im_end|>\n"
        )
        self.llm.reset()
        self.llm.eval(self.llm.tokenize(sys_prompt.encode("utf-8"), add_bos=True, special=True))
        self.base_state = self.llm.save_state()

    def _last_logits(self) -> np.ndarray:
        row = (
            self.llm.scores[0]
            if self.llm.scores.shape[0] == 1
            else self.llm.scores[self.llm.n_tokens - 1]
        )
        return np.array(row, dtype=np.float32)

    def _decode_enum(self, trie: PrefixTrieMask, close_obj: bool = False) -> tuple[str, int]:
        so_far = ""
        steps = 0
        for _ in range(16):
            logits = self._last_logits()
            logits[~trie.get_mask(so_far)] = -np.inf
            tok = int(np.argmax(logits))
            piece = self.vocab_strs[tok]
            steps += 1

            if piece == '"':
                return so_far, steps
            if close_obj and piece == '"}':
                return so_far, steps

            so_far += piece
            self.llm.eval([tok])
        return so_far, steps

    def _decode_safe_str(self, max_tokens: int = 48) -> tuple[str, int]:
        val = ""
        steps = 0
        for _ in range(max_tokens):
            logits = self._last_logits()
            mask = self.safe_str_mask | self.close_str_obj_mask if val else self.safe_str_mask
            logits[~mask] = -np.inf
            tok = int(np.argmax(logits))
            piece = self.vocab_strs[tok]
            steps += 1

            if piece in {'"', '"}'}:
                return val.strip(), steps

            val += piece
            self.llm.eval([tok])
        return val.strip(), steps

    def _decode_int(self, max_digits: int = 3) -> tuple[int, int]:
        digits = ""
        steps = 0
        for _ in range(max_digits + 1):
            logits = self._last_logits()
            if not digits:
                mask = self.nonzero_digit_mask
            elif len(digits) >= max_digits:
                mask = self.close_brace_mask
            else:
                mask = self.digit_mask | self.close_brace_mask
            logits[~mask] = -np.inf
            tok = int(np.argmax(logits))
            piece = self.vocab_strs[tok]
            steps += 1

            if piece == "}":
                return int(digits), steps

            digits += piece
            self.llm.eval([tok])
        return int(digits or "1"), steps

    def parse(self, transcript: str) -> tuple[dict, dict]:
        t0 = time.perf_counter()
        self.llm.load_state(self.base_state)

        turn = (
            f"<|im_start|>user\n{transcript}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            '{"action":"'
        )
        self.llm.eval(self.llm.tokenize(turn.encode("utf-8"), add_bos=False, special=True))
        t_prefill = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        action, steps = self._decode_enum(self.action_trie, close_obj=True)

        if action == "open_app":
            self.llm.eval(self.llm.tokenize(b'","target":"', add_bos=False, special=False))
            target, s2 = self._decode_enum(self.app_trie, close_obj=True)
            steps += s2
            result = {"action": "open_app", "target": target}
        elif action == "close_app":
            self.llm.eval(self.llm.tokenize(b'","target":"', add_bos=False, special=False))
            target, s2 = self._decode_enum(self.close_app_trie, close_obj=True)
            steps += s2
            result = {"action": "close_app", "target": target}
        elif action == "open_site":
            self.llm.eval(self.llm.tokenize(b'","site":"', add_bos=False, special=False))
            site, s2 = self._decode_safe_str(max_tokens=24)
            steps += s2
            result = {"action": "open_site", "site": site}
        elif action in {"web_search", "youtube_search", "youtube_play"}:
            self.llm.eval(self.llm.tokenize(b'","query":"', add_bos=False, special=False))
            query, s2 = self._decode_safe_str(max_tokens=36)
            steps += s2
            result = {"action": action, "query": query}
        elif action == "media_ctrl":
            self.llm.eval(self.llm.tokenize(b'","cmd":"', add_bos=False, special=False))
            cmd, s2 = self._decode_enum(self.media_trie, close_obj=True)
            steps += s2
            result = {"action": "media_ctrl", "cmd": cmd}
        elif action == "sys_ctrl":
            self.llm.eval(self.llm.tokenize(b'","cmd":"', add_bos=False, special=False))
            cmd, s2 = self._decode_enum(self.sys_trie, close_obj=True)
            steps += s2
            result = {"action": "sys_ctrl", "cmd": cmd}
        elif action == "timer":
            self.llm.eval(self.llm.tokenize(b'","unit":"', add_bos=False, special=False))
            unit, s2 = self._decode_enum(self.unit_trie, close_obj=False)
            self.llm.eval(self.llm.tokenize(b'","val":', add_bos=False, special=False))
            val, s3 = self._decode_int(max_digits=3)
            steps += s2 + s3
            result = {"action": "timer", "unit": unit, "val": val}
        elif action == "note":
            self.llm.eval(self.llm.tokenize(b'","text":"', add_bos=False, special=False))
            text, s2 = self._decode_safe_str(max_tokens=48)
            steps += s2
            result = {"action": "note", "text": text}
        elif action == "cancel_timer":
            result = {"action": "cancel_timer"}
        else:
            result = {"action": "none"}

        t_gen = (time.perf_counter() - t1) * 1000
        stats = {
            "prefill_ms": t_prefill,
            "gen_ms": t_gen,
            "tokens": steps,
            "tps": (steps / (t_gen / 1000.0)) if t_gen > 0 else 0.0,
        }
        return result, stats