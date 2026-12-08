from collections import deque
import ctypes
import gc
import json
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import rtmixer

from actions import (
    execute_action,
    get_active_timers_summary,
    get_running_apps,
    save_bullet_note,
)
from brain import APPS, ConstrainedEdgeBrain, list_llm_models
from cache import CommandCache, normalize
from stt import STT_MODELS, StreamingMoonshineSTT

SAMPLE_RATE = 16000
FRAME_SIZE = 512
CHANNELS = 1
VK_RCONTROL = 0xA3
STOP_DICTATION_PHRASES = {
    "stop dictation",
    "end dictation",
    "exit dictation",
    "done dictating",
    "finish dictation",
}

user32 = ctypes.windll.user32


def _summarize_last(cmd: dict) -> str | None:
    acts = [a for a in cmd.get("actions", []) if a.get("action") != "none"]
    if not acts:
        return None
    parts = []
    for a in acts:
        act = a.get("action")
        if act in {"open_app", "close_app"}:
            parts.append(f"{act} {a.get('target')}")
        elif act == "open_site":
            parts.append(f"open_site {a.get('site')}")
        elif act in {"timer", "extend_timer"}:
            parts.append(f"{act} {a.get('val')} {a.get('unit')}")
        elif act == "set_volume":
            parts.append(f"set_volume {a.get('level')}")
        else:
            parts.append(str(act))
    return ", ".join(parts)


class PTTVoiceApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("dum-u PTT")
        self.root.geometry("340x235")
        self.root.resizable(False, False)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#18181b")

        self.cmd_queue: queue.Queue = queue.Queue()
        self.ui_queue: queue.Queue = queue.Queue()
        self.mouse_ptt = threading.Event()
        self.stop_event = threading.Event()
        self.models_ready = False

        self.llm_models = list_llm_models()
        default_llm = next(
            (k for k in self.llm_models if "qwen2.5" in k.lower()),
            next(iter(self.llm_models), ""),
        )
        default_stt = "Medium Streaming (245M)"

        self.stt_var = tk.StringVar(value=default_stt)
        self.llm_var = tk.StringVar(value=default_llm)
        self.status_var = tk.StringVar(value="Loading models...")
        self.transcript_var = tk.StringVar(value="Hold mic or Right Ctrl to speak")

        self._build_ui()

        self.worker = threading.Thread(
            target=self._worker_loop,
            args=(default_stt, self.llm_models.get(default_llm, "")),
            daemon=True,
        )
        self.worker.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(30, self._poll_ui)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.TCombobox",
            fieldbackground="#27272a",
            background="#3f3f46",
            foreground="#f4f4f5",
            arrowcolor="#f4f4f5",
        )

        self.status_lbl = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#18181b",
            fg="#a1a1aa",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.status_lbl.pack(fill="x", padx=12, pady=(8, 4))

        self.mic_btn = tk.Label(
            self.root,
            text="🎙  HOLD TO TALK (or Right Ctrl)",
            bg="#27272a",
            fg="#f4f4f5",
            font=("Segoe UI", 11, "bold"),
            height=2,
            relief="flat",
            cursor="hand2",
        )
        self.mic_btn.pack(fill="x", padx=12, pady=4)
        self.mic_btn.bind("<ButtonPress-1>", self._on_mic_press)
        self.mic_btn.bind("<ButtonRelease-1>", self._on_mic_release)

        self.transcript_lbl = tk.Label(
            self.root,
            textvariable=self.transcript_var,
            bg="#18181b",
            fg="#e4e4e7",
            font=("Segoe UI", 9),
            wraplength=312,
            justify="left",
            height=2,
            anchor="nw",
        )
        self.transcript_lbl.pack(fill="x", padx=12, pady=(2, 6))

        grid = tk.Frame(self.root, bg="#18181b")
        grid.pack(fill="x", padx=12, pady=(0, 8))
        grid.columnconfigure(1, weight=1)

        tk.Label(grid, text="Voice:", bg="#18181b", fg="#a1a1aa", font=("Segoe UI", 9)).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=2
        )
        self.stt_box = ttk.Combobox(
            grid,
            textvariable=self.stt_var,
            values=list(STT_MODELS.keys()),
            state="readonly",
            style="Dark.TCombobox",
        )
        self.stt_box.grid(row=0, column=1, sticky="ew", pady=2)
        self.stt_box.bind("<<ComboboxSelected>>", self._on_stt_selected)

        tk.Label(grid, text="LLM:", bg="#18181b", fg="#a1a1aa", font=("Segoe UI", 9)).grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=2
        )
        self.llm_box = ttk.Combobox(
            grid,
            textvariable=self.llm_var,
            values=list(self.llm_models.keys()),
            state="readonly",
            style="Dark.TCombobox",
        )
        self.llm_box.grid(row=1, column=1, sticky="ew", pady=2)
        self.llm_box.bind("<<ComboboxSelected>>", self._on_llm_selected)

    def _on_mic_press(self, _event=None) -> None:
        if self.models_ready:
            self.mouse_ptt.set()

    def _on_mic_release(self, _event=None) -> None:
        self.mouse_ptt.clear()

    def _on_stt_selected(self, _event=None) -> None:
        self._set_controls_enabled(False)
        self.cmd_queue.put(("load_stt", self.stt_var.get()))

    def _on_llm_selected(self, _event=None) -> None:
        name = self.llm_var.get()
        path = self.llm_models.get(name)
        if path:
            self._set_controls_enabled(False)
            self.cmd_queue.put(("load_llm", path))

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.models_ready = enabled
        state = "readonly" if enabled else "disabled"
        self.stt_box.configure(state=state)
        self.llm_box.configure(state=state)

    def _poll_ui(self) -> None:
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "state":
                    label, bg, fg = payload
                    self.status_var.set(label)
                    self.mic_btn.configure(bg=bg, fg=fg)
                elif kind == "text":
                    self.transcript_var.set(payload)
                elif kind == "ready":
                    self._set_controls_enabled(True)
                    self.status_var.set(payload)
                    self.mic_btn.configure(bg="#27272a", fg="#f4f4f5")
                elif kind == "error":
                    self._set_controls_enabled(True)
                    self.status_var.set(f"Error: {payload}")
                    self.mic_btn.configure(bg="#7f1d1d", fg="#fecaca")
        except queue.Empty:
            pass

        if not self.stop_event.is_set():
            self.root.after(30, self._poll_ui)

    def _on_close(self) -> None:
        self.stop_event.set()
        self.mouse_ptt.clear()
        self.root.destroy()

    def _worker_loop(self, init_stt: str, init_llm_path: str) -> None:
        def emit_partial(text: str) -> None:
            if text:
                self.ui_queue.put(("text", f"“{text}”"))

        stt: StreamingMoonshineSTT | None = None
        brain: ConstrainedEdgeBrain | None = None
        cache = CommandCache()

        try:
            self.ui_queue.put(("state", (f"Loading {init_stt}...", "#3f3f46", "#e4e4e7")))
            stt = StreamingMoonshineSTT(model_label=init_stt, on_partial=emit_partial)

            if not init_llm_path or not os.path.exists(init_llm_path):
                raise FileNotFoundError("No .gguf file found in models/llm/")

            self.ui_queue.put(
                ("state", (f"Loading {os.path.basename(init_llm_path)}...", "#3f3f46", "#e4e4e7"))
            )
            brain = ConstrainedEdgeBrain(gguf_path=init_llm_path, apps=APPS)
            self.ui_queue.put(("ready", "Ready (CUDA)"))
        except Exception as exc:
            self.ui_queue.put(("error", str(exc)))
            return

        stream = rtmixer.Recorder(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            blocksize=FRAME_SIZE,
            latency="low",
        )
        rb = rtmixer.RingBuffer(elementsize=stream.samplesize * CHANNELS, size=1 << 17)
        frame_buf = np.empty(FRAME_SIZE, dtype=np.float32)
        pre_roll: deque[np.ndarray] = deque(maxlen=5)

        recording = False
        rec_samples = 0
        last_summary = "none"
        dictation_active = False
        dictation_buffer: list[str] = []

        with stream:
            rec_action = stream.record_ringbuffer(rb)
            try:
                while not self.stop_event.is_set() and rec_action in stream.actions:
                    if not recording:
                        try:
                            req, val = self.cmd_queue.get_nowait()
                            if req == "load_stt":
                                self.ui_queue.put(("state", (f"Loading {val}...", "#3f3f46", "#e4e4e7")))
                                if stt is not None:
                                    stt.close()
                                    stt = None
                                    gc.collect()
                                stt = StreamingMoonshineSTT(model_label=val, on_partial=emit_partial)
                                self.ui_queue.put(("ready", "Ready (CUDA)"))
                            elif req == "load_llm":
                                name = os.path.basename(val)
                                self.ui_queue.put(("state", (f"Loading {name}...", "#3f3f46", "#e4e4e7")))
                                if brain is not None:
                                    brain.close()
                                    brain = None
                                    gc.collect()
                                brain = ConstrainedEdgeBrain(gguf_path=val, apps=APPS)
                                self.ui_queue.put(("ready", "Ready (CUDA)"))
                        except queue.Empty:
                            pass
                        except Exception as exc:
                            self.ui_queue.put(("error", str(exc)))

                    if rb.read_available < FRAME_SIZE:
                        time.sleep(0.005)
                        continue
                    if rb.readinto(frame_buf) != FRAME_SIZE:
                        continue

                    rctrl_down = bool(user32.GetAsyncKeyState(VK_RCONTROL) & 0x8000)
                    ptt_held = (self.mouse_ptt.is_set() or rctrl_down) and (stt is not None and brain is not None)

                    if ptt_held and not recording:
                        recording = True
                        rec_samples = 0
                        self.ui_queue.put(("state", ("Listening...", "#dc2626", "#ffffff")))
                        self.ui_queue.put(("text", "..."))
                        stt.start_stream()
                        for old_frame in pre_roll:
                            stt.push_audio(old_frame, SAMPLE_RATE)
                            rec_samples += len(old_frame)
                        pre_roll.clear()

                    if recording:
                        if ptt_held:
                            stt.push_audio(frame_buf, SAMPLE_RATE)
                            rec_samples += len(frame_buf)
                        else:
                            recording = False
                            if rec_samples < 4000:
                                stt.finish_stream()
                                self.ui_queue.put(("ready", "Ready (CUDA)"))
                                continue

                            self.ui_queue.put(("state", ("Thinking...", "#d97706", "#ffffff")))
                            text, stt_stats = stt.finish_stream()
                            clean_text = text.strip(" ,.!?;:") or text.strip()
                            stt_ms = stt_stats["stt_ms"]

                            if not clean_text:
                                self.ui_queue.put(("text", "(nothing heard)"))
                                self.ui_queue.put(("ready", "Ready (CUDA)"))
                                continue

                            if dictation_active:
                                if normalize(clean_text) in STOP_DICTATION_PHRASES:
                                    dictation_active = False
                                    outcome = (
                                        save_bullet_note(dictation_buffer, tag="note")
                                        if dictation_buffer
                                        else "Dictation ended (empty)"
                                    )
                                    dictation_buffer.clear()
                                    self.ui_queue.put(("text", outcome))
                                else:
                                    dictation_buffer.append(clean_text)
                                    self.ui_queue.put(
                                        ("text", f"[+{len(dictation_buffer)}] {clean_text}")
                                    )
                                self.ui_queue.put(
                                    ("ready", f"Dictating | STT {stt_ms:.0f}ms" if dictation_active else "Ready (CUDA)")
                                )
                                continue

                            cached = cache.lookup(clean_text)
                            if cached is not None:
                                cmd, hit_type = cached
                                llm_ms = 0.0
                                tag = f"CACHE:{hit_type}"
                            else:
                                state_ctx = {
                                    "running": get_running_apps(),
                                    "last": last_summary,
                                    "active_timers": get_active_timers_summary(),
                                }
                                cmd, llm_stats = brain.parse(clean_text, state=state_ctx)
                                cache.store(clean_text, cmd)
                                llm_ms = llm_stats["prefill_ms"] + llm_stats["gen_ms"]
                                tag = f"LLM {llm_ms:.0f}ms ({llm_stats['tps']:.0f} tok/s)"

                            outcome = execute_action(cmd, transcript=clean_text)
                            new_summary = _summarize_last(cmd)
                            if new_summary:
                                last_summary = new_summary

                            for sub in cmd.get("actions", []):
                                if sub.get("action") == "dictation" and sub.get("cmd") == "start":
                                    dictation_active = True
                                    dictation_buffer.clear()

                            print(
                                f"[STT {stt_ms:.0f}ms] {clean_text!r}\n"
                                f"[{tag}] -> {json.dumps(cmd)}\n"
                                f"[ACT] {outcome}\n"
                            )
                            self.ui_queue.put(("text", f"“{clean_text}”\n→ {outcome}"))
                            status_txt = (
                                "Dictating (say 'stop dictation')"
                                if dictation_active
                                else f"Ready | STT {stt_ms:.0f}ms + {tag}"
                            )
                            self.ui_queue.put(("ready", status_txt))
                    else:
                        pre_roll.append(frame_buf.copy())
            finally:
                if rec_action in stream.actions:
                    stream.wait(stream.cancel(rec_action))
                if stt is not None:
                    stt.close()
                if brain is not None:
                    brain.close()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    PTTVoiceApp().run()