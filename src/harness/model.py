"""Language model access: a local model on the CPU and a scripted stand-in for replay."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
MODEL_REVISION = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
MODEL_DIR = Path("assets/Qwen--Qwen2.5-Coder-0.5B-Instruct")
Message = dict[str, str]
Tools = list[dict[str, Any]] | None


class PromptTooLong(RuntimeError):
    """The prompt is larger than the input budget."""


@dataclass(frozen=True)
class Budget:
    """Limits for one strategy on one case; token limits apply to every model turn."""

    max_tool_calls: int = 5
    max_new_tokens: int = 64
    max_input_tokens: int = 6000


@dataclass(frozen=True)
class Completion:
    """One reply; evaluated tokens exclude the prompt prefix reused from the last turn."""

    text: str
    input_tokens: int
    evaluated_tokens: int
    output_tokens: int


class LanguageModel(Protocol):
    """Interface that the strategies need."""

    name: str

    def complete(self, messages: list[Message], tools: Tools, budget: Budget) -> Completion: ...


class CachedDecoder:
    """Greedy decoding that reuses the attention cache of a shared prompt prefix."""

    def __init__(self, model: Any, stop_tokens: set[int]) -> None:
        self._model, self._stop_tokens = model, stop_tokens
        self.reset()

    def reset(self) -> None:
        """Forget the cached prefix."""
        self._cache: Any = None
        self._cached_tokens: list[int] = []

    def generate(self, prompt: list[int], max_new_tokens: int) -> tuple[list[int], int]:
        """Return the new tokens and the number of prompt tokens that were evaluated."""
        import torch
        from transformers import DynamicCache

        shared = 0
        for cached, wanted in zip(self._cached_tokens, prompt[:-1], strict=False):
            if cached != wanted:
                break
            shared += 1
        surplus = len(self._cached_tokens) - shared
        if not shared:
            self._cache = DynamicCache()
        elif surplus:
            self._cache.crop(-surplus)
        self._cached_tokens = prompt[:shared]
        pending, output = prompt[shared:], []
        with torch.inference_mode():
            while len(output) < max_new_tokens:
                ids = torch.tensor([pending])
                logits = self._model(
                    input_ids=ids, past_key_values=self._cache, use_cache=True, logits_to_keep=1
                ).logits
                self._cached_tokens.extend(pending)
                token = int(logits[0, -1].argmax())
                if token in self._stop_tokens:
                    break
                output.append(token)
                pending = [token]
        return output, len(prompt) - shared


class LocalModel:
    """The instruction-tuned model, loaded from a local folder in 32-bit precision."""

    name = MODEL_NAME

    def __init__(self, directory: Path) -> None:
        import psutil
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not (directory / "model.safetensors").is_file():
            raise FileNotFoundError(f"no model in {directory}; see the download command in README")
        torch.set_num_threads(psutil.cpu_count(logical=False) or 1)
        self._tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            directory, dtype=torch.float32, local_files_only=True
        ).eval()
        stop = model.generation_config.eos_token_id
        self._decoder = CachedDecoder(model, set(stop if isinstance(stop, list) else [stop]))

    def complete(self, messages: list[Message], tools: Tools, budget: Budget) -> Completion:
        """Answer a conversation; the cache is dropped when a new conversation starts."""
        if all(message["role"] != "assistant" for message in messages):
            self._decoder.reset()
        text = self._tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
        prompt = self._tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(prompt) > budget.max_input_tokens:
            raise PromptTooLong(f"{len(prompt)} tokens")
        output, evaluated = self._decoder.generate(prompt, budget.max_new_tokens)
        reply = self._tokenizer.decode(output, skip_special_tokens=True)
        return Completion(reply, len(prompt), evaluated, len(output))


class ScriptedModel:
    """Deterministic stand-in: two fixed commands, then the first source location it saw."""

    name = "scripted"
    commands = ("backtrace", "info locals")

    def complete(self, messages: list[Message], tools: Tools, budget: Budget) -> Completion:
        """Reply by rule and count words instead of tokens."""
        text = "\n".join(message["content"] for message in messages)
        turn = sum(message["role"] == "tool" for message in messages)
        if tools and turn < len(self.commands):
            reply = json.dumps({"name": "gdb", "arguments": {"command": self.commands[turn]}})
        else:
            match = re.search(r"(\w+) \([^\n]*\) at [\w.]+:(\d+)", text)
            function, line = (match[1], int(match[2])) if match else ("unknown", 0)
            fault_class = "null_pointer" if match else "unknown"
            reply = json.dumps({"function": function, "line": line, "fault_class": fault_class})
        size = len(text.split())
        return Completion(reply, size, size, len(reply.split()))
