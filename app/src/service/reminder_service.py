"""Persistent user reminders and their occurrence schedule.

Reminders are intentionally stored in local naive wall-clock time, matching
``todo_items.due_at`` and the scheduler's wall-clock comparisons. The API and
agent tools may receive an offset-aware ISO timestamp; it is converted to the
server's local timezone before persistence.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import func, select

from ..common.config.db_config import SessionLocal
from ..common.config.log_config import logger
from ..domain.entity.chat_entity import Reminder
from .idempotency import MISSING, begin_write, finish_write

REPEAT_RULES = frozenset({"once", "daily", "weekly"})
_REPEAT_LABELS = {"once": "单次", "daily": "每天", "weekly": "每周"}


def to_local_naive(value: datetime | str | None) -> datetime | None:
    """Normalize an API/LLM timestamp to the server's local naive time.

    Pydantic already parses valid ISO strings. Supporting strings here keeps the
    service convenient for tests and scheduler helpers.
    """

    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is not None:
        value = value.astimezone().replace(tzinfo=None)
    return value.replace(microsecond=0)


def _repeat_label(rule: str) -> str:
    return _REPEAT_LABELS.get(rule, rule)


class ReminderService:
    """CRUD plus pure schedule calculations used by the scheduler and UI."""

    def _serialize(self, reminder: Reminder, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now()
        next_occurrence = self.next_occurrence(reminder, now)
        next_fire = self.next_fire_at(reminder, now)
        repeat_rule = reminder.repeat_rule or "once"
        return {
            "id": reminder.id,
            "session_id": reminder.session_id,
            "title": reminder.title,
            "note": reminder.note,
            "due_at": reminder.due_at.isoformat() if reminder.due_at else None,
            "repeat_rule": repeat_rule,
            "repeat_label": _repeat_label(repeat_rule),
            "repeat_until": reminder.repeat_until.isoformat() if reminder.repeat_until else None,
            "advance_minutes": int(reminder.advance_minutes or 0),
            "status": reminder.status,
            "source": reminder.source,
            "last_fired_at": reminder.last_fired_at.isoformat() if reminder.last_fired_at else None,
            "next_occurrence_at": next_occurrence.isoformat() if next_occurrence else None,
            "next_fire_at": next_fire.isoformat() if next_fire else None,
            "created_at": reminder.created_at.isoformat() if reminder.created_at else None,
            "updated_at": reminder.updated_at.isoformat() if reminder.updated_at else None,
        }

    # ------------------------------------------------------------------
    # Pure schedule calculation
    # ------------------------------------------------------------------

    def next_occurrence(self, reminder: Reminder, now: datetime | None = None) -> datetime | None:
        """Return the next planned occurrence strictly after ``now``."""
        now = now or datetime.now()
        if reminder.status != "active" or reminder.due_at is None:
            return None
        anchor = reminder.due_at
        rule = reminder.repeat_rule if reminder.repeat_rule in ("daily", "weekly") else "once"
        if rule == "once":
            return anchor if anchor > now else None

        day = max(now.date(), anchor.date())
        for offset in range(0, 8):
            candidate_day = day + timedelta(days=offset)
            if reminder.repeat_until and candidate_day > reminder.repeat_until.date():
                break
            if rule == "weekly" and candidate_day.weekday() != anchor.weekday():
                continue
            occurrence = datetime.combine(candidate_day, anchor.time())
            if occurrence > now:
                return occurrence
        return None

    def next_fire_at(self, reminder: Reminder, now: datetime | None = None) -> datetime | None:
        occurrence = self.next_occurrence(reminder, now)
        if occurrence is None:
            return None
        return occurrence - timedelta(minutes=max(0, int(reminder.advance_minutes or 0)))

    def due_occurrences(
        self,
        reminder: Reminder,
        now: datetime | None = None,
        catch_up_minutes: int = 360,
    ) -> list[tuple[datetime, datetime]]:
        """Return ``(occurrence, fire_at)`` pairs due in the catch-up window.

        A window is required so reminders that became due while the process was
        stopped (or the host was asleep) are still delivered once. Recurring
        reminders are expanded day by day only inside that bounded window.
        """
        now = now or datetime.now()
        if reminder.status != "active" or reminder.due_at is None:
            return []
        advance = timedelta(minutes=max(0, int(reminder.advance_minutes or 0)))
        window_start = now - timedelta(minutes=max(0, int(catch_up_minutes)))
        rule = reminder.repeat_rule if reminder.repeat_rule in ("daily", "weekly") else "once"

        if rule == "once":
            fire = reminder.due_at - advance
            return [(reminder.due_at, fire)] if window_start <= fire <= now else []

        first_day = max(window_start.date(), reminder.due_at.date())
        last_day = (now + advance).date()
        if reminder.repeat_until is not None:
            last_day = min(last_day, reminder.repeat_until.date())

        result: list[tuple[datetime, datetime]] = []
        day: date = first_day
        while day <= last_day:
            if rule == "weekly" and day.weekday() != reminder.due_at.weekday():
                day += timedelta(days=1)
                continue
            occurrence = datetime.combine(day, reminder.due_at.time())
            fire = occurrence - advance
            if window_start <= fire <= now:
                result.append((occurrence, fire))
            day += timedelta(days=1)
        return result

    def last_occurrence_reached(self, reminder: Reminder, occurrence: datetime) -> bool:
        if reminder.repeat_rule not in ("daily", "weekly"):
            return True
        if reminder.repeat_until is None:
            return False
        return occurrence.date() >= reminder.repeat_until.date()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create_reminder(
        self,
        session_id: str,
        title: str,
        due_at: datetime | str,
        *,
        repeat_rule: str = "once",
        repeat_until: datetime | str | None = None,
        note: str | None = None,
        advance_minutes: int = 0,
        source: str = "chat",
    ) -> dict[str, Any]:
        if not session_id:
            raise ValueError("必须提供当前会话身份")
        cleaned_title = (title or "").strip()
        if not cleaned_title:
            raise ValueError("提醒内容不能为空")
        cleaned_title = cleaned_title[:255]

        repeat = (repeat_rule or "once").strip().lower()
        if repeat not in REPEAT_RULES:
            raise ValueError("重复规则仅支持 once/daily/weekly")

        due = to_local_naive(due_at)
        if due is None:
            raise ValueError("提醒时间格式无效")
        until = to_local_naive(repeat_until)
        if until is not None and until.time() == datetime.min.time():
            # Date-only endpoints are inclusive in the UI and agent contracts.
            until = until.replace(hour=23, minute=59, second=59)
        if repeat == "once":
            until = None
        if repeat == "once" and due <= datetime.now() - timedelta(minutes=1):
            raise ValueError("提醒时间必须晚于当前时间")
        if until is not None and until < due:
            raise ValueError("重复结束时间不能早于首次提醒时间")

        # Rolling the anchor forward keeps "每天 8 点" at 9 点 from immediately
        # firing a stale catch-up notification.
        now = datetime.now()
        if repeat != "once":
            while due <= now:
                due += timedelta(days=1 if repeat == "daily" else 7)
        if until is not None and due > until:
            raise ValueError("下一次提醒时间已经超过重复结束时间")

        advance = int(advance_minutes or 0)
        if not 0 <= advance <= 1440:
            raise ValueError("提前提醒分钟数必须在 0 到 1440 之间")

        cleaned_note = (note or "").strip() or None
        if cleaned_note:
            cleaned_note = cleaned_note[:2000]

        payload = {
            "title": cleaned_title,
            "due_at": due.isoformat(),
            "repeat_rule": repeat,
            "repeat_until": until.isoformat() if until else None,
            "note": cleaned_note,
            "advance_minutes": advance,
            "source": source,
        }

        with SessionLocal() as db:
            key, cached = begin_write(db, session_id, "create_reminder", payload)
            if cached is not MISSING:
                return cached
            reminder = Reminder(
                session_id=session_id,
                title=cleaned_title,
                note=cleaned_note,
                due_at=due,
                repeat_rule=repeat,
                repeat_until=until,
                advance_minutes=advance,
                status="active",
                source=source or "chat",
            )
            db.add(reminder)
            db.flush()
            result = self._serialize(reminder, now)
            finish_write(db, key, result)
            db.commit()
            logger.info("reminder created session=%s id=%s", session_id, reminder.id)
            return result

    def list_reminders(
        self,
        session_id: str,
        *,
        limit: int = 50,
        include_inactive: bool = False,
    ) -> list[dict[str, Any]]:
        statement = select(Reminder).where(Reminder.session_id == session_id)
        if not include_inactive:
            statement = statement.where(Reminder.status == "active")
        statement = statement.order_by(Reminder.due_at.asc(), Reminder.id.asc()).limit(max(1, min(limit, 200)))
        with SessionLocal() as db:
            rows = db.execute(statement).scalars().all()
            return [self._serialize(row) for row in rows]

    def cancel_reminder(self, reminder_id: int, session_id: str) -> dict[str, Any] | None:
        if not session_id:
            return None
        with SessionLocal() as db:
            reminder = db.scalar(
                select(Reminder).where(Reminder.id == reminder_id, Reminder.session_id == session_id)
            )
            if reminder is None:
                return None
            key, cached = begin_write(db, session_id, "cancel_reminder", {"id": reminder_id})
            if cached is not MISSING:
                return cached
            if reminder.status != "active":
                return None
            reminder.status = "cancelled"
            result = self._serialize(reminder)
            finish_write(db, key, result)
            db.commit()
            return result

    def count_active(self, session_id: str | None = None) -> int:
        statement = select(func.count()).select_from(Reminder).where(Reminder.status == "active")
        if session_id is not None:
            statement = statement.where(Reminder.session_id == session_id)
        with SessionLocal() as db:
            return int(db.scalar(statement) or 0)


reminder_service = ReminderService()
