import json
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class MoonshineSTT:
    def __init__(self, model_dir: str = "models/moonshine_base"):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4

        self.enc = ort.InferenceSession(
            f"{model_dir}/onnx/encoder_model.onnx",
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.dec = ort.InferenceSession(
            f"{model_dir}/onnx/decoder_model_merged_int8.onnx",
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
        with open(f"{model_dir}/config.json", "r") as f:
            self.cfg = json.load(f)

        cfg_heads = self.cfg.get("decoder_num_key_value_heads") or self.cfg.get(
            "decoder_num_attention_heads", 8
        )
        cfg_head_dim = self.cfg.get("hidden_size", 288) // self.cfg.get(
            "decoder_num_attention_heads", 8
        )

        self.kv_specs = []
        for inp in self.dec.get_inputs():
            if inp.name.startswith("past_key_values."):
                n_heads = inp.shape[1] if isinstance(inp.shape[1], int) else cfg_heads
                head_dim = inp.shape[3] if isinstance(inp.shape[3], int) else cfg_head_dim
                self.kv_specs.append((inp.name, (1, n_heads, 0, head_dim)))

        self.out_names = [o.name for o in self.dec.get_outputs()]

    def transcribe(self, audio_16k: np.ndarray) -> tuple[str, dict]:
        t0 = time.perf_counter()
        enc_out = self.enc.run(
            None, {"input_values": audio_16k[None, :].astype(np.float32)}
        )[0]
        t_enc = (time.perf_counter() - t0) * 1000

        past_kv = {name: np.zeros(shape, dtype=np.float32) for name, shape in self.kv_specs}

        start_id = self.cfg.get("decoder_start_token_id", self.cfg.get("bos_token_id", 1))
        eos_id = self.cfg.get("eos_token_id", 2)
        max_pos = self.cfg.get("max_position_embeddings", 512)
        max_len = min(max(8, int((len(audio_16k) / 16000 + 1) * 7)), max_pos)

        tokens = [start_id]
        t1 = time.perf_counter()

        for step in range(max_len):
            use_cache = step > 0
            outputs = self.dec.run(
                None,
                {
                    "input_ids": np.array([[tokens[-1]]], dtype=np.int64),
                    "encoder_hidden_states": enc_out,
                    "use_cache_branch": np.array([use_cache], dtype=bool),
                    **past_kv,
                },
            )
            logits = outputs[0]
            next_tok = int(np.argmax(logits[0, -1]))
            if next_tok == eos_id:
                break
            tokens.append(next_tok)

            for out_name, val in zip(self.out_names[1:], outputs[1:]):
                kv_key = out_name.replace("present.", "past_key_values.", 1)
                if not use_cache or ".decoder." in kv_key:
                    past_kv[kv_key] = val

        t_dec = (time.perf_counter() - t1) * 1000
        text = self.tok.decode(tokens, skip_special_tokens=True).strip()
        stats = {
            "audio_s": len(audio_16k) / 16000.0,
            "enc_ms": t_enc,
            "dec_ms": t_dec,
            "tokens": len(tokens) - 1,
        }
        return text, stats