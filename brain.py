import glob
import os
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
    "set_volume",
    "sys_ctrl",
    "timer",
    "extend_timer",
    "cancel_timer",
    "note",
    "dictation",
    "none",
]
APPS = ["vscode", "spotify", "chrome", "terminal", "notepad", "calculator", "explorer"]
CLOSE_APPS = ["vscode", "spotify", "chrome", "terminal", "notepad", "calculator"]
MEDIA_CMDS = ["play_pause", "next", "prev", "mute", "vol_up", "vol_down"]
SYS_CMDS = ["lock", "minimize_all", "screenshot"]
UNITS = ["sec", "min"]
NOTE_TAGS = ["note", "todo", "idea", "reminder"]
DICTATION_CMDS = ["start", "stop"]


def list_llm_models(models_dir: str = "models/llm") -> dict[str, str]:
    """Return {display_name: full_path} for all GGUF files in models/llm."""
    paths = sorted(glob.glob(os.path.join(models_dir, "*.gguf")))
    return {os.path.basename(p): p for p in paths}


class PrefixTrieMask:
    """Precomputes O(1) boolean token masks for all prefixes of a fixed enum list."""

    def __init__(self, candidates: list[str], vocab_strs: list[str], close_tokens: set[str]):
        self.candidates = set(candidates)
        self.masks: dict[str, np.ndarray] = {}

        relevant_tokens = [
            (tid, s)
            for tid, s in enumerate(vocab_strs)
            if s and (s in close_tokens or any(s in c for c in candidates))
        ]

        prefixes = {""}
        for word in candidates:
            for i in range(1, len(word) + 1):
                prefixes.add(word[:i])

        for p in prefixes:
            m = np.zeros(len(vocab_strs), dtype=bool)
            for tid, s in relevant_tokens:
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
        gguf_path: str = "models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        n_threads: int = 4,
        n_gpu_layers: int = -1,
        apps: list[str] | None = None,
        close_apps: list[str] | None = None,
    ):
        self.gguf_path = gguf_path
        self.is_qwen3 = "qwen3" in os.path.basename(gguf_path).lower()
        self.apps = sorted(set(apps or APPS))
        self.close_apps = sorted(set(close_apps or CLOSE_APPS))
        self.n_gpu_layers = n_gpu_layers

        self.llm = Llama(
            model_path=gguf_path,
            n_ctx=2048,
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
        self.close_quote_mask = np.array(
            [s in {'"', '"}'} for s in self.vocab_strs], dtype=bool
        )
        self.close_brace_mask = np.array([s == "}" for s in self.vocab_strs], dtype=bool)
        assert np.array([s == '"' for s in self.vocab_strs]).any(), "Missing '\"' token"
        assert self.close_brace_mask.any(), "Missing '}' token"

        self.digit_tok_masks = {
            d: np.array([s == d for s in self.vocab_strs], dtype=bool)
            for d in "0123456789"
        }
        for d, m in self.digit_tok_masks.items():
            assert m.any(), f"Missing single-digit token for {d!r}"

        self.action_trie = PrefixTrieMask(ACTIONS, self.vocab_strs, {'"', '"}'})
        self.app_trie = PrefixTrieMask(self.apps, self.vocab_strs, {'"', '"}'})
        self.close_app_trie = PrefixTrieMask(self.close_apps, self.vocab_strs, {'"', '"}'})
        self.media_trie = PrefixTrieMask(MEDIA_CMDS, self.vocab_strs, {'"', '"}'})
        self.sys_trie = PrefixTrieMask(SYS_CMDS, self.vocab_strs, {'"', '"}'})
        self.unit_trie = PrefixTrieMask(UNITS, self.vocab_strs, {'"'})
        self.note_tag_trie = PrefixTrieMask(NOTE_TAGS, self.vocab_strs, {'"'})
        self.dictation_trie = PrefixTrieMask(DICTATION_CMDS, self.vocab_strs, {'"'})

        self._tok_cont_str = self.llm.tokenize(b'"},{"action":"', add_bos=False, special=False)
        self._tok_end_str_seqs = [
            self.llm.tokenize(b'"}]}', add_bos=False, special=False),
            self.llm.tokenize(b'"}]}\n', add_bos=False, special=False),
            self.llm.tokenize(b'"}]}<|im_end|>', add_bos=False, special=True),
        ]
        self._tok_cont_bare = self.llm.tokenize(b'},{"action":"', add_bos=False, special=False)
        self._tok_end_bare_seqs = [
            self.llm.tokenize(b'}]}', add_bos=False, special=False),
            self.llm.tokenize(b'}]}\n', add_bos=False, special=False),
            self.llm.tokenize(b'}]}<|im_end|>', add_bos=False, special=True),
        ]

        known_sites = (
            "youtube.com, leetcode.com, github.com, google.com, gmail.com, reddit.com, chatgpt.com"
        )
        sys_prompt = (
            "<|im_start|>system\n"
            'Map voice commands to JSON: {"actions":[...]}.\n'
            f"Actions: {', '.join(ACTIONS)}.\n"
            f"open_app targets: {', '.join(self.apps)}.\n"
            f"close_app targets: {', '.join(self.close_apps)}.\n"
            f"media_ctrl cmds: {', '.join(MEDIA_CMDS)}.\n"
            f"sys_ctrl cmds: {', '.join(SYS_CMDS)}.\n"
            f"note tags: {', '.join(NOTE_TAGS)}.\n"
            f"Sites: {known_sites}.\n"
            "Rules:\n"
            "- Output 1 action unless the user clearly requests multiple actions ('X and Y') or a routine ('focus', 'done for the day').\n"
            "- Only use [STATE] when resolving references ('it', 'that', 'everything except ...', active timers).\n"
            "- Only use sys_ctrl 'lock' if the user says 'lock' or 'done for the day'.\n"
            "- Use 'none' for unclear fragments, random single words, or filler speech.\n"
            "- For notes: strip fillers ('um', 'uh'), fix casing, pick tag (todo/idea/reminder/note).\n"
            "- Convert spoken durations into sec or min ('hour and a half' -> min 90, 'ninety seconds' -> sec 90).\n"
            '[STATE] running: none | last: none | timers: none [/STATE]\n'
            'Input: "Open Spotify" -> {"actions":[{"action":"open_app","target":"spotify"}]}\n'
            'Input: "Open VS Code" -> {"actions":[{"action":"open_app","target":"vscode"}]}\n'
            'Input: "Close Chrome" -> {"actions":[{"action":"close_app","target":"chrome"}]}\n'
            'Input: "Open my GitHub notifications page" -> {"actions":[{"action":"open_site","site":"github.com/notifications"}]}\n'
            'Input: "Open data structures" -> {"actions":[{"action":"open_site","site":"leetcode.com"}]}\n'
            'Input: "Search Google for Python asyncio" -> {"actions":[{"action":"web_search","query":"Python asyncio"}]}\n'
            'Input: "Play lo-fi beats on YouTube" -> {"actions":[{"action":"youtube_play","query":"lo-fi beats"}]}\n'
            'Input: "Play music" -> {"actions":[{"action":"media_ctrl","cmd":"play_pause"}]}\n'
            'Input: "Pause the music" -> {"actions":[{"action":"media_ctrl","cmd":"play_pause"}]}\n'
            'Input: "Set volume to 40" -> {"actions":[{"action":"set_volume","level":40}]}\n'
            'Input: "Max volume" -> {"actions":[{"action":"set_volume","level":100}]}\n'
            'Input: "Minimize all windows" -> {"actions":[{"action":"sys_ctrl","cmd":"minimize_all"}]}\n'
            'Input: "Take a screenshot" -> {"actions":[{"action":"sys_ctrl","cmd":"screenshot"}]}\n'
            'Input: "Lock my screen" -> {"actions":[{"action":"sys_ctrl","cmd":"lock"}]}\n'
            'Input: "Remind me in an hour and a half" -> {"actions":[{"action":"timer","unit":"min","val":90}]}\n'
            'Input: "Set a timer for ninety seconds" -> {"actions":[{"action":"timer","unit":"sec","val":90}]}\n'
            'Input: "Note, um, remind me to uh email Sam about the budget" -> {"actions":[{"action":"note","tag":"todo","text":"Email Sam about the budget"}]}\n'
            'Input: "Idea maybe benchmark KV cache alignment" -> {"actions":[{"action":"note","tag":"idea","text":"Benchmark KV cache alignment"}]}\n'
            'Input: "Start dictation" -> {"actions":[{"action":"dictation","cmd":"start"}]}\n'
            'Input: "I want to focus" -> {"actions":[{"action":"timer","unit":"min","val":25},{"action":"media_ctrl","cmd":"mute"},{"action":"open_app","target":"notepad"}]}\n'
            'Input: "Open VS Code and start a 25 minute timer" -> {"actions":[{"action":"open_app","target":"vscode"},{"action":"timer","unit":"min","val":25}]}\n'
            'Input: "Mute the music and take a screenshot" -> {"actions":[{"action":"media_ctrl","cmd":"mute"},{"action":"sys_ctrl","cmd":"screenshot"}]}\n'
            'Input: "Close Spotify and open Chrome" -> {"actions":[{"action":"close_app","target":"spotify"},{"action":"open_app","target":"chrome"}]}\n'
            '[STATE] running: chrome, vscode, spotify | last: open_app spotify | timers: 25 min [/STATE]\n'
            'Input: "Play music" -> {"actions":[{"action":"media_ctrl","cmd":"play_pause"}]}\n'
            'Input: "Close everything except Chrome" -> {"actions":[{"action":"close_app","target":"vscode"},{"action":"close_app","target":"spotify"}]}\n'
            'Input: "Close the thing I just opened" -> {"actions":[{"action":"close_app","target":"spotify"}]}\n'
            'Input: "Make it 10 minutes longer" -> {"actions":[{"action":"extend_timer","unit":"min","val":10}]}\n'
            'Input: "Actually cancel that" -> {"actions":[{"action":"cancel_timer"}]}\n'
            'Input: "I\'m done for the day" -> {"actions":[{"action":"close_app","target":"chrome"},{"action":"close_app","target":"vscode"},{"action":"close_app","target":"spotify"},{"action":"sys_ctrl","cmd":"lock"}]}\n'
            '[STATE] running: chrome | last: none | timers: none [/STATE]\n'
            'Input: "Mill" -> {"actions":[{"action":"none"}]}\n'
            'Input: "Fortify" -> {"actions":[{"action":"none"}]}\n'
            'Input: "uh yeah anyway" -> {"actions":[{"action":"none"}]}\n'
            "<|im_end|>\n"
        )
        self.llm.reset()
        self.llm.eval(self.llm.tokenize(sys_prompt.encode("utf-8"), add_bos=True, special=True))
        self.base_state = self.llm.save_state()

    def close(self) -> None:
        self.base_state = None
        if hasattr(self, "llm") and self.llm is not None:
            try:
                self.llm.close()
            except Exception:
                pass
            self.llm = None

    def _eval_bytes(self, raw: bytes) -> None:
        self.llm.eval(self.llm.tokenize(raw, add_bos=False, special=False))

    def _last_logits(self) -> np.ndarray:
        row = (
            self.llm.scores[0]
            if self.llm.scores.shape[0] == 1
            else self.llm.scores[self.llm.n_tokens - 1]
        )
        return np.array(row, dtype=np.float32)

    def _pick_branch(
        self, cont_seq: list[int], end_seqs: list[list[int]], cont_margin: float = 1.0
    ) -> tuple[bool, int]:
        steps = 0
        i = 0
        while i < len(cont_seq) and all(
            i < len(es) and es[i] == cont_seq[i] for es in end_seqs
        ):
            self.llm.eval([cont_seq[i]])
            steps += 1
            i += 1

        logits = self._last_logits()
        cont_logit = float(logits[cont_seq[i]])
        end_toks = [es[i] for es in end_seqs if i < len(es)]
        end_logit = max(float(logits[t]) for t in end_toks)

        chose_cont = cont_logit > (end_logit + cont_margin)
        steps += 1
        if chose_cont:
            rest = cont_seq[i:]
            if rest:
                self.llm.eval(rest)
        else:
            best_end = max(
                (es for es in end_seqs if i < len(es)),
                key=lambda es: float(logits[es[i]]),
            )
            rest = best_end[i:]
            if rest:
                self.llm.eval(rest)
        return chose_cont, steps

    def _decode_enum(self, trie: PrefixTrieMask) -> tuple[str, int]:
        so_far = ""
        steps = 0
        for _ in range(32):
            logits = self._last_logits()
            logits[~trie.get_mask(so_far)] = -np.inf
            tok = int(np.argmax(logits))
            piece = self.vocab_strs[tok]
            steps += 1

            if piece in {'"', '"}'}:
                return so_far, steps

            so_far += piece
            self.llm.eval([tok])
        return so_far, steps

    def _decode_safe_str(self, max_tokens: int = 64) -> tuple[str, int]:
        val = ""
        steps = 0
        for _ in range(max_tokens):
            logits = self._last_logits()
            mask = (
                self.safe_str_mask | self.close_quote_mask
                if val.strip()
                else self.safe_str_mask
            )
            logits[~mask] = -np.inf
            tok = int(np.argmax(logits))
            piece = self.vocab_strs[tok]
            steps += 1

            if piece in {'"', '"}'}:
                return val.strip(), steps

            val += piece
            self.llm.eval([tok])

            if len(val) >= 18:
                for k in range(4, min(14, len(val) // 3 + 1)):
                    chunk = val[-k:]
                    if val.endswith(chunk * 3):
                        return val[: -2 * k].strip(" ,"), steps
        return val.strip(), steps

    def _decode_int(
        self, allow_zero: bool = False, max_val: int = 999, max_digits: int = 3
    ) -> tuple[int, int]:
        digits = ""
        steps = 0
        for _ in range(max_digits + 1):
            if digits == "":
                mask = np.zeros(self.vocab_size, dtype=bool)
                for d in "0123456789":
                    if (allow_zero or d != "0") and int(d) <= max_val:
                        mask |= self.digit_tok_masks[d]
            elif digits == "0":
                mask = self.close_brace_mask
            else:
                mask = self.close_brace_mask.copy()
                if len(digits) < max_digits:
                    for d in "0123456789":
                        if int(digits + d) <= max_val:
                            mask |= self.digit_tok_masks[d]

            logits = self._last_logits()
            logits[~mask] = -np.inf
            tok = int(np.argmax(logits))
            piece = self.vocab_strs[tok]
            steps += 1

            if piece == "}":
                return int(digits), steps

            digits += piece
            self.llm.eval([tok])
        return int(digits or ("0" if allow_zero else "1")), steps

    def _decode_one_action(self) -> tuple[dict, int, bool]:
        action, steps = self._decode_enum(self.action_trie)

        if action == "open_app":
            self._eval_bytes(b'","target":"')
            target, s2 = self._decode_enum(self.app_trie)
            return {"action": "open_app", "target": target}, steps + s2, True

        if action == "close_app":
            self._eval_bytes(b'","target":"')
            target, s2 = self._decode_enum(self.close_app_trie)
            return {"action": "close_app", "target": target}, steps + s2, True

        if action == "open_site":
            self._eval_bytes(b'","site":"')
            site, s2 = self._decode_safe_str(max_tokens=32)
            return {"action": "open_site", "site": site}, steps + s2, True

        if action in {"web_search", "youtube_search", "youtube_play"}:
            self._eval_bytes(b'","query":"')
            query, s2 = self._decode_safe_str(max_tokens=36)
            return {"action": action, "query": query}, steps + s2, True

        if action == "media_ctrl":
            self._eval_bytes(b'","cmd":"')
            cmd, s2 = self._decode_enum(self.media_trie)
            return {"action": "media_ctrl", "cmd": cmd}, steps + s2, True

        if action == "set_volume":
            self._eval_bytes(b'","level":')
            level, s2 = self._decode_int(allow_zero=True, max_val=100, max_digits=3)
            return {"action": "set_volume", "level": level}, steps + s2, False

        if action == "sys_ctrl":
            self._eval_bytes(b'","cmd":"')
            cmd, s2 = self._decode_enum(self.sys_trie)
            return {"action": "sys_ctrl", "cmd": cmd}, steps + s2, True

        if action in {"timer", "extend_timer"}:
            self._eval_bytes(b'","unit":"')
            unit, s2 = self._decode_enum(self.unit_trie)
            self._eval_bytes(b'","val":')
            val, s3 = self._decode_int(allow_zero=False, max_val=999, max_digits=3)
            return {"action": action, "unit": unit, "val": val}, steps + s2 + s3, False

        if action == "note":
            self._eval_bytes(b'","tag":"')
            tag, s2 = self._decode_enum(self.note_tag_trie)
            self._eval_bytes(b'","text":"')
            text, s3 = self._decode_safe_str(max_tokens=72)
            return {"action": "note", "tag": tag, "text": text}, steps + s2 + s3, True

        if action == "dictation":
            self._eval_bytes(b'","cmd":"')
            cmd, s2 = self._decode_enum(self.dictation_trie)
            return {"action": "dictation", "cmd": cmd}, steps + s2, True

        if action == "cancel_timer":
            return {"action": "cancel_timer"}, steps, True

        return {"action": "none"}, steps, True

    def parse(
        self, transcript: str, state: dict | None = None, max_actions: int = 5
    ) -> tuple[dict, dict]:
        t0 = time.perf_counter()
        self.llm.load_state(self.base_state)

        clean_text = transcript.strip(" ,.!?;:") or transcript.strip()
        st = state or {}
        running = ", ".join(st.get("running") or []) or "none"
        last = st.get("last") or "none"
        timers = ", ".join(st.get("active_timers") or []) or "none"
        state_line = f"[STATE] running: {running} | last: {last} | timers: {timers} [/STATE]\n"

        think_block = "<think>\n\n</think>\n\n" if self.is_qwen3 else ""
        turn = (
            f"<|im_start|>user\n{state_line}{clean_text}<|im_end|>\n"
            f"<|im_start|>assistant\n{think_block}"
            '{"actions":[{"action":"'
        )
        self.llm.eval(self.llm.tokenize(turn.encode("utf-8"), add_bos=False, special=True))
        t_prefill = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        actions: list[dict] = []
        total_steps = 0
        margin = 1.0 if not self.is_qwen3 else 2.5

        for idx in range(max_actions):
            item, s, needs_quote = self._decode_one_action()
            total_steps += s
            actions.append(item)

            if (item.get("action") == "none" and len(actions) == 1) or idx == max_actions - 1:
                break

            cont_seq = self._tok_cont_str if needs_quote else self._tok_cont_bare
            end_seqs = self._tok_end_str_seqs if needs_quote else self._tok_end_bare_seqs
            cont, s_b = self._pick_branch(cont_seq, end_seqs, cont_margin=margin)
            total_steps += s_b
            if not cont:
                break

        t_gen = (time.perf_counter() - t1) * 1000
        stats = {
            "prefill_ms": t_prefill,
            "gen_ms": t_gen,
            "tokens": total_steps,
            "tps": (total_steps / (t_gen / 1000.0)) if t_gen > 0 else 0.0,
        }
        return {"actions": actions}, stats