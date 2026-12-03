"""Capsule: cognitive long-horizon memory for LLM agents."""

from .cognitive import CognitiveMemoryEngine
from .engine import CompactionEngine, ContextReconstructionEngine
from .events import EventStore
from .schemas import CompactionCapsule, ContextState

__all__ = [
    "CompactionCapsule",
    "CompactionEngine",
    "CognitiveMemoryEngine",
    "ContextReconstructionEngine",
    "ContextState",
    "EventStore",
]

__version__ = "0.1.0"

