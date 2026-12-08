from collections import deque
import numpy as np
import onnxruntime as ort


class SileroVAD:
    def __init__(self, onnx_path: str = "models/vad/silero_vad.onnx"):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            onnx_path, opts, providers=["CPUExecutionProvider"]
        )
        self.sr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def prob(self, frame_512: np.ndarray) -> float:
        x = frame_512.reshape(1, 512).astype(np.float32)
        x_ctx = np.concatenate((self._context, x), axis=1)
        out, self._state = self.sess.run(
            None, {"input": x_ctx, "state": self._state, "sr": self.sr}
        )
        self._context = x_ctx[:, -64:]
        return float(out[0, 0])


class UtteranceDetector:
    def __init__(
        self,
        vad: SileroVAD,
        start_thresh: float = 0.55,
        end_thresh: float = 0.35,
        pre_roll_frames: int = 8,  # ~256ms before trigger
        hangover_frames: int = 16,  # ~512ms silence after speech
        max_frames: int = 300,  # ~9.6s hard cap
    ):
        self.vad = vad
        self.start_thresh = start_thresh
        self.end_thresh = end_thresh
        self.pre_roll = deque(maxlen=pre_roll_frames)
        self._base_hangover = hangover_frames
        self._base_max_frames = max_frames
        self.hangover_limit = hangover_frames
        self.max_frames = max_frames

        self.active = False
        self.speech_hits = 0
        self.silence_count = 0
        self.frames: list[np.ndarray] = []

    def set_dictation_mode(self, enabled: bool) -> None:
        if enabled:
            self.hangover_limit = 45  # ~1.44s pause tolerance while dictating
            self.max_frames = 550     # ~17.6s chunk cap
        else:
            self.hangover_limit = self._base_hangover
            self.max_frames = self._base_max_frames

    def process(self, frame_512: np.ndarray) -> tuple[float, np.ndarray | None]:
        p = self.vad.prob(frame_512)

        if not self.active:
            self.pre_roll.append(frame_512.copy())
            if p >= self.start_thresh:
                self.speech_hits += 1
                if self.speech_hits >= 2:
                    self.active = True
                    self.silence_count = 0
                    self.frames = list(self.pre_roll)
            else:
                self.speech_hits = 0
            return p, None

        self.frames.append(frame_512.copy())
        if p < self.end_thresh:
            self.silence_count += 1
        else:
            self.silence_count = 0

        if self.silence_count >= self.hangover_limit or len(self.frames) >= self.max_frames:
            trim = max(0, self.silence_count - 2)
            kept = self.frames[: len(self.frames) - trim] if trim else self.frames
            utterance = np.concatenate(kept)

            self.active = False
            self.speech_hits = 0
            self.silence_count = 0
            self.frames = []
            self.pre_roll.clear()
            self.vad.reset()
            return p, utterance

        return p, None