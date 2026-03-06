from typing import Optional, List, Mapping, Any
from langchain.llms.base import LLM
from langchain.schema import LLMResult
import os


class HFLLM(LLM):
    """A thin LangChain LLM wrapper around the local HFModel."""

    def __init__(self, hf_model, temperature: float = 0.0, top_p: float = 0.95, max_tokens: int = 512, repetition_penalty: float = 1.0):
        self.hf_model = hf_model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.repetition_penalty = repetition_penalty

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {"temperature": self.temperature, "top_p": self.top_p, "max_tokens": self.max_tokens}

    @property
    def _llm_type(self) -> str:
        return "hf_local"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        out = self.hf_model.generate(prompt, temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_tokens, repetition_penalty=self.repetition_penalty)
        text = out.get("text", "")
        # LangChain expects raw text
        return text

    async def _acall(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        return self._call(prompt, stop=stop)


class GroqLLM(LLM):
    """LangChain LLM wrapper for GROQ API."""

    client: Any = None
    model: str = "llama-3.3-70b-versatile"
    temperature: float = 0.0
    max_tokens: int = 512

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile", temperature: float = 0.0, max_tokens: int = 512):
        super().__init__()
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens}

    @property
    def _llm_type(self) -> str:
        return "groq"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content

    async def _acall(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        return self._call(prompt, stop=stop)
