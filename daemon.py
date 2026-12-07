import json
import time
import numpy as np
import rtmixer
from vad import SileroVAD, UtteranceDetector
from stt import MoonshineSTT
from brain import ConstrainedEdgeBrain
from cache import CommandCache
from actions import execute_action

SAMPLE_RATE = 16000
FRAME_SIZE = 512
CHANNELS = 1

print("Loading VAD, Moonshine STT, Qwen3-0.6B, and Fuzzy Cache...")
vad = SileroVAD()
detector = UtteranceDetector(vad)
stt = MoonshineSTT()
brain = ConstrainedEdgeBrain()
cache = CommandCache()

stream = rtmixer.Recorder(
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    blocksize=FRAME_SIZE,
    latency="low",
)
rb = rtmixer.RingBuffer(elementsize=stream.samplesize * CHANNELS, size=1 << 17)
frame_buf = np.empty(FRAME_SIZE, dtype=np.float32)

print("Daemon ready! (Ctrl+C to quit)")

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
            if not text:
                continue

            cached = cache.lookup(text)
            if cached is not None:
                cmd, hit_type = cached
                llm_ms = 0.0
                brain_tag = f"CACHE:{hit_type}"
            else:
                cmd, llm_stats = brain.parse(text)
                cache.store(text, cmd)
                llm_ms = llm_stats["prefill_ms"] + llm_stats["gen_ms"]
                brain_tag = (
                    f"LLM prefill={llm_stats['prefill_ms']:.0f}ms "
                    f"gen={llm_stats['gen_ms']:.0f}ms ({llm_stats['tps']:.0f} tok/s)"
                )

            outcome = execute_action(cmd)
            stt_ms = stt_stats["enc_ms"] + stt_stats["dec_ms"]
            print(
                f"[STT {stt_ms:.0f}ms] {text!r}\n"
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