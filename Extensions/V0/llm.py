from dataclasses import dataclass

import torch

from nanovllm.llm import LLM as BaseLLM


@dataclass
class Sequence:
    """The token history and stopping conditions for one request."""

    token_ids: list[int]
    num_prompt_tokens: int
    max_tokens: int
    eos_token_id: int | None

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def is_finished(self) -> bool:
        num_completion_tokens = len(self.token_ids) - self.num_prompt_tokens
        return num_completion_tokens >= self.max_tokens or (
            num_completion_tokens > 0 and self.token_ids[-1] == self.eos_token_id
        )


class LLM(BaseLLM):

    def create_sequence(self, prompt: str | list[int], max_tokens: int = 32) -> Sequence:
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

        return Sequence(
            token_ids=token_ids,
            num_prompt_tokens=len(token_ids),
            max_tokens=min(max_tokens, remaining_context),
            eos_token_id=self.tokenizer.eos_token_id,
        )

    @torch.inference_mode()
    def step(self, sequence: Sequence) -> int | None:
        """Append one generated token, or return None if the request has finished."""
        if sequence.is_finished:
            return None

        input_ids = torch.tensor(sequence.token_ids, dtype=torch.long, device=self.device)
        positions = torch.arange(input_ids.numel(), device=self.device)
        hidden_states = self.model(input_ids, positions)
        logits = self.model.compute_logits(hidden_states[-1])
        next_token = logits.argmax().item()
        sequence.token_ids.append(next_token)
        return next_token

    def generate(
        self, prompt: str | list[int], max_tokens: int = 32
    ) -> dict[str, str | list[int]]:
        sequence = self.create_sequence(prompt, max_tokens)
        while not sequence.is_finished:
            self.step(sequence)

        completion = sequence.completion_token_ids
        return {
            "text": self.tokenizer.decode(completion, skip_special_tokens=True),
            "token_ids": completion,
        }
