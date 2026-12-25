"""Durable in-app notifications for proactive reminders and agent nudges."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from ..common.config.db_config import SessionLocal
from ..domain.entity.chat_entity import ProactiveNotification


class NotificationService:
    def _serialize(self, notification: ProactiveNotification) -> dict[str, Any]:
        return {
            "id": notification.id,
            "session_id": notification.session_id,
            "kind": notification.kind,
            "title": notification.title,
            "body": notification.body,
            "created_at": notification.created_at.isoformat() if notification.created_at else None,
            "read_at": notification.read_at.isoformat() if notification.read_at else None,
            "is_read": notification.read_at is not None,
        }

    def record(
        self,
        session_id: str,
        title: str,
        body: str,
        *,
        kind: str = "reminder",
        key: str | None = None,
    ) -> dict[str, Any] | None:
        """Store a notification; ``key`` makes scheduler retries idempotent."""
        if not session_id:
            return None
        with SessionLocal() as db:
            if key:
                existing = db.scalar(
                    select(ProactiveNotification).where(ProactiveNotification.key == key)
                )
                if existing is not None:
                    return self._serialize(existing)
            notification = ProactiveNotification(
                session_id=session_id,
                kind=kind,
                key=key,
                title=(title or "")[:255],
                body=body or "",
            )
            db.add(notification)
            try:
                db.commit()
            except IntegrityError:
                # Another process won the unique-key race; return that row.
                db.rollback()
                existing = db.scalar(
                    select(ProactiveNotification).where(ProactiveNotification.key == key)
                )
                return self._serialize(existing) if existing is not None else None
            db.refresh(notification)
            return self._serialize(notification)

    def list_notifications(
        self,
        session_id: str,
        *,
        limit: int = 20,
        unread_only: bool = False,
    ) -> list[dict[str, Any]]:
        statement = select(ProactiveNotification).where(
            ProactiveNotification.session_id == session_id
        )
        if unread_only:
            statement = statement.where(ProactiveNotification.read_at.is_(None))
        statement = statement.order_by(
            ProactiveNotification.created_at.desc(),
            ProactiveNotification.id.desc(),
        ).limit(max(1, min(limit, 100)))
        with SessionLocal() as db:
            rows = db.execute(statement).scalars().all()
            return [self._serialize(row) for row in rows]

    def unread_count(self, session_id: str) -> int:
        statement = (
            select(func.count())
            .select_from(ProactiveNotification)
            .where(
                ProactiveNotification.session_id == session_id,
                ProactiveNotification.read_at.is_(None),
            )
        )
        with SessionLocal() as db:
            return int(db.scalar(statement) or 0)

    def mark_read(
        self,
        session_id: str,
        ids: list[int] | None = None,
    ) -> int:
        statement = (
            update(ProactiveNotification)
            .where(
                ProactiveNotification.session_id == session_id,
                ProactiveNotification.read_at.is_(None),
            )
            .values(read_at=datetime.utcnow())
        )
        if ids:
            statement = statement.where(ProactiveNotification.id.in_(ids))
        with SessionLocal() as db:
            result = db.execute(statement)
            db.commit()
            return int(result.rowcount or 0)


notification_service = NotificationService()
