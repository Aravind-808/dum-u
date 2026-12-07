from difflib import SequenceMatcher
import json
import os
import re

FUZZY_SAFE_ACTIONS = {
    "open_app",
    "close_app",
    "open_site",
    "media_ctrl",
    "sys_ctrl",
    "cancel_timer",
}


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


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
        if not norm:
            return None

        if norm in self.entries:
            return self.entries[norm], "exact"

        if len(norm) < 6:
            return None

        best_ratio = 0.0
        best_cmd = None
        for cached_norm, cmd in self.entries.items():
            if cmd.get("action") not in FUZZY_SAFE_ACTIONS:
                continue
            ratio = SequenceMatcher(None, norm, cached_norm).ratio()
            if ratio >= self.fuzzy_thresh and ratio > best_ratio:
                best_ratio = ratio
                best_cmd = cmd

        if best_cmd is not None:
            return best_cmd, f"fuzzy:{best_ratio:.2f}"
        return None

    def store(self, transcript: str, cmd: dict) -> None:
        act = cmd.get("action", "none")
        if act in {"none", "note"}:
            return
        norm = normalize(transcript)
        if not norm or norm in self.entries:
            return
        self.entries[norm] = cmd
        self._save()