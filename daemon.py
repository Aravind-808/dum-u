import json
import time
import numpy as np
import rtmixer
from vad import SileroVAD, UtteranceDetector
from stt import MoonshineSTT
from brain import APPS, ConstrainedEdgeBrain
from cache import CommandCache, normalize
from actions import (
    execute_action,
    get_active_timers_summary,
    get_running_apps,
    save_bullet_note,
)

SAMPLE_RATE = 16000
FRAME_SIZE = 512
CHANNELS = 1
STOP_DICTATION_PHRASES = {
    "stop dictation",
    "end dictation",
    "exit dictation",
    "done dictating",
    "finish dictation",
}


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


print("Loading VAD, Moonshine STT, Qwen3-0.6B, and Fuzzy Cache...")
vad = SileroVAD()
detector = UtteranceDetector(vad)
stt = MoonshineSTT()
brain = ConstrainedEdgeBrain(apps=APPS)
cache = CommandCache()

stream = rtmixer.Recorder(
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    blocksize=FRAME_SIZE,
    latency="low",
)
rb = rtmixer.RingBuffer(elementsize=stream.samplesize * CHANNELS, size=1 << 17)
frame_buf = np.empty(FRAME_SIZE, dtype=np.float32)

last_summary = "none"
dictation_active = False
dictation_buffer: list[str] = []

print(f"Daemon ready! ({len(APPS)} core apps | Ctrl+C to quit)")

with stream:
    action = stream.record_ringbuffer(rb)
    try:
        while action in stream.actions:
            if rb.read_available < FRAME_SIZE:
                time.sleep(0.005)
                continue

            if rb.readinto(frame_buf) != FRAME_SIZE:
                continue

            _, utterance = detector.process(frame_buf)
            if utterance is None:
                continue

            text, stt_stats = stt.transcribe(utterance)
            clean_text = text.strip(" ,.!?;:") or text.strip()
            if not clean_text:
                continue

            stt_ms = stt_stats["enc_ms"] + stt_stats["dec_ms"]

            if dictation_active:
                norm_text = normalize(clean_text)
                if norm_text in STOP_DICTATION_PHRASES:
                    dictation_active = False
                    detector.set_dictation_mode(False)
                    outcome = (
                        save_bullet_note(dictation_buffer, tag="note")
                        if dictation_buffer
                        else "Dictation ended (empty)"
                    )
                    dictation_buffer.clear()
                    print(f"[STT {stt_ms:.0f}ms] {clean_text!r}\n[DICTATION] {outcome}\n")
                else:
                    dictation_buffer.append(clean_text)
                    print(
                        f"[STT {stt_ms:.0f}ms] [DICTATION +{len(dictation_buffer)}] {clean_text!r}\n"
                    )
                continue

            cached = cache.lookup(clean_text)
            if cached is not None:
                cmd, hit_type = cached
                llm_ms = 0.0
                brain_tag = f"CACHE:{hit_type}"
            else:
                state_ctx = {
                    "running": get_running_apps(),
                    "last": last_summary,
                    "active_timers": get_active_timers_summary(),
                }
                cmd, llm_stats = brain.parse(clean_text, state=state_ctx)
                cache.store(clean_text, cmd)
                llm_ms = llm_stats["prefill_ms"] + llm_stats["gen_ms"]
                brain_tag = (
                    f"LLM prefill={llm_stats['prefill_ms']:.0f}ms "
                    f"gen={llm_stats['gen_ms']:.0f}ms ({llm_stats['tps']:.0f} tok/s)"
                )

            outcome = execute_action(cmd, transcript=clean_text)

            new_summary = _summarize_last(cmd)
            if new_summary:
                last_summary = new_summary

            for sub in cmd.get("actions", []):
                if sub.get("action") == "dictation" and sub.get("cmd") == "start":
                    dictation_active = True
                    dictation_buffer.clear()
                    detector.set_dictation_mode(True)

            print(
                f"[STT {stt_ms:.0f}ms] {clean_text!r}\n"
                f"[{brain_tag}] -> {json.dumps(cmd)}\n"
                f"[ACT] {outcome} | Total post-hangover = {stt_ms + llm_ms:.0f}ms\n"
            )
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if action in stream.actions:
            stream.wait(stream.cancel(action))

s = stream.stats
print("Stream stats:", {k: getattr(s, k) for k in dir(s) if not k.startswith("_")})