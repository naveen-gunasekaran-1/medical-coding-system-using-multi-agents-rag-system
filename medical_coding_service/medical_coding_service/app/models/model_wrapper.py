import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict, Any


class HFModel:
    def __init__(self, model_name_or_path: str, device: str = "auto"):
        self.model_path = model_name_or_path
        self.device = self._detect_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, local_files_only=True)
        if torch.cuda.is_available() and self.device == "cuda":
            self.model = self.model.to("cuda")

    def _detect_device(self, device_setting: str):
        if device_setting == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device_setting

    def generate(self, prompt: str, temperature: float = 0.0, top_p: float = 0.95, max_tokens: int = 512, repetition_penalty: float = 1.0) -> Dict[str, Any]:
        start = time.time()
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_len = inputs.input_ids.shape[1]
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        gen = self.model.generate(
            **inputs,
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
        )
        output = self.tokenizer.decode(gen[0], skip_special_tokens=True)
        elapsed = time.time() - start
        token_usage = {"input_tokens": input_len, "output_tokens": gen.shape[1] - input_len}
        return {"text": output, "time": elapsed, "token_usage": token_usage}
