from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600)
    mode: Literal["closedbook", "rag", "compare"] = "rag"
    max_new_tokens: int = Field(120, ge=16, le=200)
    repeat_guard: bool = True   # forbid repeating any 3-token sequence (fixes greedy loops)
