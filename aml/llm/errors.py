from __future__ import annotations


class ModelError(RuntimeError):
    """The model call failed or returned something unusable."""


class ModelRefusal(ModelError):
    def __init__(self, category: str | None = None) -> None:
        super().__init__(f"model refused (category={category})")
        self.category = category


class ModelTruncated(ModelError):
    """stop_reason was max_tokens / model_context_window_exceeded: output is incomplete."""
