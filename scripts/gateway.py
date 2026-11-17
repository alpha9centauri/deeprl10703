"""Frozen gateway decisions and episode state. No labels enter a router request."""
import json
from dataclasses import dataclass, field

# MODELS lives in common.py so the gateway, the batch generation path and the
# Modal workers cannot disagree about which three models these are. Its order is
# the capability ranking that --upward-only depends on.
from common import MODELS
WEIGHTS = {"small": 1, "medium": 2, "large": 5}
ROUTER_MODEL = "convaiinnovations/laya-multilingual"
ROUTER_INSTRUCTION = (
    "Choose the worker for the next segment of this math solution. Aim for a correct "
    "final answer within the remaining weighted output-token budget. Small costs 1 "
    "unit per output token, medium costs 2, and large costs 5. Consider the question "
    "and the partial solution. Use the least expensive worker you judge sufficient; "
    "choose a larger worker when the remaining reasoning needs it. Select one of the "
    "available workers. Do not produce a solution."
)
ROUTER_FIELDS = (
    "question", "prefix", "current_worker", "legal_workers", "generated_tokens",
    "tokens_by_worker", "remaining_tokens", "remaining_budget", "cost_weights",
)


@dataclass(frozen=True)
class Config:
    workers: tuple = ("small", "medium", "large")
    mode: str = "checkpoint"
    fixed_worker: str = "small"
    initial_worker: str | None = None
    upward_only: bool = False
    budget: int = 2048
    chunk_tokens: int = 256
    max_tokens: int = 2048
    context_tokens: int = 4096
    batch_size: int = 4
    seed: int = 10703

    def __post_init__(self):
        if not self.workers or len(set(self.workers)) != len(self.workers):
            raise ValueError("workers must be nonempty and unique")
        if any(w not in MODELS for w in self.workers):
            raise ValueError("unknown worker")
        if self.mode not in ("checkpoint", "initial", "fixed"):
            raise ValueError("unknown mode")
        if self.mode == "fixed" and self.fixed_worker not in self.workers:
            raise ValueError("fixed worker must be in the roster")
        if self.initial_worker and (self.initial_worker not in self.workers or self.mode != "checkpoint"):
            raise ValueError("forced initial worker requires checkpoint mode and membership in roster")
        for name in ("budget", "chunk_tokens", "max_tokens", "context_tokens", "batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass
class Episode:
    id: str
    question: str
    prefix: str = ""
    current_worker: str | None = None
    continuation_ids: list = field(default_factory=list)
    tokens_by_worker: dict = field(default_factory=lambda: dict.fromkeys(MODELS, 0))
    status: str = "running"
    stop_reason: str | None = None
    segments: int = 0
    decisions: int = 0
    fallbacks: int = 0
    switches: int = 0
    accounting_complete: bool = True

    @property
    def generated_tokens(self):
        return sum(self.tokens_by_worker.values())

    @property
    def cost(self):
        return sum(WEIGHTS[w] * n for w, n in self.tokens_by_worker.items())

    def finish(self, reason, failed=False):
        self.status = "failed" if failed else "finished"
        self.stop_reason = reason

    def router_state(self, legal_workers, config):
        # Explicit whitelist: never serialize a dataset row or the whole Episode.
        return {
            "question": self.question,
            "prefix": self.prefix,
            "current_worker": self.current_worker,
            "legal_workers": list(legal_workers),
            "generated_tokens": self.generated_tokens,
            "tokens_by_worker": dict(self.tokens_by_worker),
            "remaining_tokens": config.max_tokens - self.generated_tokens,
            "remaining_budget": config.budget - self.cost,
            "cost_weights": {w: WEIGHTS[w] for w in config.workers},
        }

    def record(self, synthetic):
        return {
            "id": self.id, "question": self.question, "full_answer": self.prefix,
            "status": self.status, "stop_reason": self.stop_reason,
            "tokens_by_worker": dict(self.tokens_by_worker),
            "generated_tokens": self.generated_tokens, "worker_cost": self.cost,
            "accounting_complete": self.accounting_complete,
            "segments": self.segments, "router_calls": self.decisions,
            "fallbacks": self.fallbacks, "switches": self.switches,
            "last_worker": self.current_worker, "synthetic": synthetic,
        }


def choice_question(legal_workers):
    return {"worker": {
        "type": "choice", "instructions": ROUTER_INSTRUCTION,
        "criteria": {w: f"{MODELS[w]}; {WEIGHTS[w]} units per output token."
                     for w in legal_workers},
    }}


class MockRouter:
    """Scripted choices for each episode. Invalid choices permit fallback checks."""
    def __init__(self, sequence, chunk_tokens):
        if not sequence or any(not item for item in sequence):
            raise ValueError("mock route sequence cannot be empty")
        self.sequence = sequence
        self.chunk_tokens = chunk_tokens

    def choose(self, state):
        index = state["generated_tokens"] // self.chunk_tokens
        return self.sequence[index % len(self.sequence)], {"synthetic": True}


class LayaRouter:
    def __init__(self, revision, max_tokens=8192):
        import laya

        self.agent = laya.load(ROUTER_MODEL, device="cpu", revision=revision)
        if str(self.agent.device) != "cpu":
            raise RuntimeError("gateway must stay on CPU")
        self.max_tokens = max_tokens

    def choose(self, state):
        # The SDK otherwise truncates silently. Match its serialization/head budget.
        from laya.common import state_room

        questions = choice_question(state["legal_workers"])
        q = questions["worker"]
        internal = {"t": q["type"], "ins": q["instructions"], "crit": q["criteria"]}
        head_tokens = 256
        room = state_room(self.agent.tok, internal, self.max_tokens, head_tokens)
        state_text = json.dumps(state, ensure_ascii=False)
        state_tokens = len(self.agent.tok(state_text, add_special_tokens=False)["input_ids"])
        if state_tokens > room:
            raise ValueError(f"router_context_overflow: {state_tokens} state tokens, {room} available")
        result = self.agent.predict(state_text, questions, max_len=self.max_tokens,
                                    head_max_len=head_tokens)
        usage = result.get("usage", {})
        if usage.get("truncated") or usage.get("options"):
            raise ValueError("router input or choice labels were truncated")
        answer = result["answers"]["worker"]
        return answer["choice"], {"state_tokens": state_tokens, "usage": usage,
                                  "answer": answer, "synthetic": False}
