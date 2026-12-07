import time
import numpy as np
import rtmixer
from vad import SileroVAD, UtteranceDetector
from stt import MoonshineSTT

SAMPLE_RATE = 16000
FRAME_SIZE = 512  # 32 ms
CHANNELS = 1

vad = SileroVAD()
detector = UtteranceDetector(vad)
stt = MoonshineSTT()

stream = rtmixer.Recorder(
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    blocksize=FRAME_SIZE,
    latency="low",
)

# Power-of-two capacity: 2^17 = 131,072 float32 samples (~8.19s at 16kHz)
rb = rtmixer.RingBuffer(elementsize=stream.samplesize * CHANNELS, size=1 << 17)

# Single C-contiguous scratch buffer reused on every consumer iteration
frame_buf = np.empty(FRAME_SIZE, dtype=np.float32)

print("Listening (Zero-GIL C callback via rtmixer)... Ctrl+C to quit")

with stream:
    action = stream.record_ringbuffer(rb)
    try:
        while action in stream.actions:
            if rb.read_available < FRAME_SIZE:
                time.sleep(0.005)
                continue

            read_n = rb.readinto(frame_buf)
            if read_n != FRAME_SIZE:
                continue

            prob, utterance = detector.process(frame_buf)
            if utterance is not None:
                text, stats = stt.transcribe(utterance)
                if text:
                    total_ms = stats["enc_ms"] + stats["dec_ms"]
                    rtf = (total_ms / 1000.0) / stats["audio_s"]
                    print(
                        f"[STT] audio={stats['audio_s']:.2f}s | "
                        f"enc={stats['enc_ms']:.1f}ms dec={stats['dec_ms']:.1f}ms "
                        f"(RTF={rtf:.3f}x) -> {text!r}"
                    )
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if action in stream.actions:
            stream.wait(stream.cancel(action))

print("Stream stats:", stream.stats)