from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3Config

from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.loader import load_model


class LLM:

    def __init__(self, model: str | Path, device: str | torch.device = "cuda"):
        model_path = Path(model).expanduser()
        if not model_path.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {model_path}")

        self.config = AutoConfig.from_pretrained(model_path)
        if not isinstance(self.config, Qwen3Config):
            raise ValueError("Expected a local Qwen3 model.")
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        with torch.device(self.device):
            self.model = Qwen3ForCausalLM(self.config).eval()
        load_model(self.model, model_path)

    @torch.inference_mode()
    def generate(
        self, prompt: str | list[int], max_tokens: int = 32
    ) -> dict[str, str | list[int]]:
        """Generate tokens for one prompt and return only the completion."""
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative.")

        if isinstance(prompt, str):
            token_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        else:
            token_ids = list(prompt)
        if not token_ids:
            raise ValueError("The prompt must contain at least one token.")
        if any(
            not isinstance(token_id, int) or not 0 <= token_id < self.config.vocab_size
            for token_id in token_ids
        ):
            raise ValueError("Pass one prompt as text or a list of valid token IDs.")

        remaining_context = self.config.max_position_embeddings - len(token_ids)
        if remaining_context < 0:
            raise ValueError("The prompt exceeds the model's context length.")

        completion = []
        for _ in range(min(max_tokens, remaining_context)):
            # Recompute the full sequence on every generation step.
            input_ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
            positions = torch.arange(input_ids.numel(), device=self.device)
            hidden_states = self.model(input_ids, positions)
            logits = self.model.compute_logits(hidden_states[-1])
            next_token = logits.argmax().item()

            completion.append(next_token)
            token_ids.append(next_token)
            if next_token == self.tokenizer.eos_token_id:
                break

        return {
            "text": self.tokenizer.decode(completion, skip_special_tokens=True),
            "token_ids": completion,
        }
