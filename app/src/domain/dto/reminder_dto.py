from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class ReminderCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=255)
    due_at: datetime
    repeat_rule: Literal["once", "daily", "weekly"] = "once"
    repeat_until: datetime | None = None
    note: str | None = Field(default=None, max_length=2000)
    advance_minutes: int = Field(default=0, ge=0, le=1440)


class NotificationReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1, max_length=64)
    ids: list[Annotated[int, Field(ge=1)]] | None = Field(default=None, max_length=100)
