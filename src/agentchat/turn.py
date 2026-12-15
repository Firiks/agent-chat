"""DTOs of one prepared model turn and of the streamed turn events (ports of the
main application's AgentChatPreparedTurn / AgentChatTurnEvent)."""

from dataclasses import dataclass, field


@dataclass
class PreparedTurn:
    """Everything one turn will send; built before streaming so the caller can count
    tokens and still answer with a plain HTTP error."""

    model: str  # model id as the LiteLLM proxy knows it
    input: list  # Responses `input` items: files item, prior turns, the new user message
    instructions: str  # system prompt (fixed rules + profile + facts + context block + summary)
    sent_files: list = field(default_factory=list)
    left_out_files: list = field(default_factory=list)

    def has_files_item(self) -> bool:
        return bool(self.sent_files or self.left_out_files)

    def skipped_files(self) -> list:
        return [f"{f['name']} ({f['reason']})" for f in self.left_out_files]

    def to_input_tokens_request(self) -> dict:
        return {"model": self.model, "instructions": self.instructions, "input": self.input}

    def to_history_tokens_request(self) -> dict:
        """Counts only what a summary fold can shrink (no instructions, no files item)."""
        input_items = self.input[1:] if self.has_files_item() else self.input
        return {"model": self.model, "input": input_items}


@dataclass
class TurnEvent:
    """HTTP-agnostic on purpose; the service maps types onto SSE events."""

    TYPE_DELTA = "delta"
    TYPE_TOOL = "tool"
    TYPE_FINAL = "final"

    type: str
    data: object

    @classmethod
    def delta(cls, text: str) -> "TurnEvent":
        return cls(cls.TYPE_DELTA, text)

    @classmethod
    def tool(cls, name: str, status: str, data: dict | None = None) -> "TurnEvent":
        payload = {"name": name, "status": status}
        payload.update(data or {})
        return cls(cls.TYPE_TOOL, payload)

    @classmethod
    def final(cls, assistant_message: dict) -> "TurnEvent":
        return cls(cls.TYPE_FINAL, assistant_message)


def user_message_text_item(text: str) -> dict:
    return {"role": "user", "content": [{"type": "input_text", "text": text}]}
