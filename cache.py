from difflib import SequenceMatcher
import json
import os
import re

# Only static, single-action, low-risk commands are safe to fuzzy-match
FUZZY_SAFE_ACTIONS = {
    "open_app",
    "close_app",
    "open_site",
    "media_ctrl",
    "cancel_timer",
}

NEVER_CACHE_ACTIONS = {
    "none",
    "note",
    "note_bullets",
    "extend_timer",
    "dictation",
}

CONTEXT_WORDS = {
    "it",
    "that",
    "them",
    "those",
    "again",
    "longer",
    "shorter",
    "except",
    "other",
    "another",
    "previous",
    "editor",
    "browser",
}


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def is_context_dependent(norm: str) -> bool:
    words = set(norm.split())
    if words & CONTEXT_WORDS:
        return True
    return "just opened" in norm or "i opened" in norm


def _wrap_actions(entry: dict) -> dict:
    if "actions" in entry and isinstance(entry["actions"], list):
        return entry
    return {"actions": [entry]}


class CommandCache:
    def __init__(self, path: str = "command_cache.json", fuzzy_thresh: float = 0.88):
        self.path = path
        self.fuzzy_thresh = fuzzy_thresh
        self.entries: dict[str, dict] = {}
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.entries = json.load(f)
            except Exception:
                self.entries = {}

    def _save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2)

    def lookup(self, transcript: str) -> tuple[dict, str] | None:
        norm = normalize(transcript)
        if not norm or is_context_dependent(norm):
            return None

        if norm in self.entries:
            return _wrap_actions(self.entries[norm]), "exact"

        if len(norm) < 6:
            return None

        best_ratio = 0.0
        best_cmd = None
        for cached_norm, raw_cmd in self.entries.items():
            wrapped = _wrap_actions(raw_cmd)
            acts = wrapped["actions"]
            if len(acts) != 1:
                continue
            if acts[0].get("action") not in FUZZY_SAFE_ACTIONS:
                continue
            ratio = SequenceMatcher(None, norm, cached_norm).ratio()
            if ratio >= self.fuzzy_thresh and ratio > best_ratio:
                best_ratio = ratio
                best_cmd = wrapped

        if best_cmd is not None:
            return best_cmd, f"fuzzy:{best_ratio:.2f}"
        return None

    def store(self, transcript: str, cmd: dict) -> None:
        norm = normalize(transcript)
        if not norm or norm in self.entries or is_context_dependent(norm):
            return

        wrapped = _wrap_actions(cmd)
        acts = wrapped["actions"]
        if not acts:
            return
        if any(a.get("action", "none") in NEVER_CACHE_ACTIONS for a in acts):
            return
        # Never cache sys_ctrl lock from vague phrases like "I'm done for the day"
        if any(a.get("action") == "sys_ctrl" and a.get("cmd") == "lock" for a in acts):
            if "lock" not in norm:
                return

        self.entries[norm] = wrapped
        self._save()