from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.src.common.config.db_config import Base
from app.src.domain.entity.chat_entity import NotificationReceipt, ProactiveNotification, Reminder


@pytest.fixture
def business(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'business.db').as_posix()}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    yield factory
    engine.dispose()


def test_reminder_schedule_handles_once_recurring_catchup_and_advance():
    from app.src.service.reminder_service import reminder_service

    now = datetime(2026, 12, 25, 8, 5)
    once = Reminder(
        id=1, session_id="alice", title="once",
        due_at=datetime(2026, 12, 25, 8, 4), status="active",
    )
    assert reminder_service.due_occurrences(once, now, catch_up_minutes=60) == [
        (datetime(2026, 12, 25, 8, 4), datetime(2026, 12, 25, 8, 4))
    ]
    old = Reminder(
        id=2, session_id="alice", title="old",
        due_at=datetime(2026, 12, 25, 6, 0), status="active",
    )
    assert reminder_service.due_occurrences(old, now, catch_up_minutes=60) == []

    daily = Reminder(
        id=3, session_id="alice", title="daily", repeat_rule="daily",
        due_at=datetime(2026, 12, 24, 8, 0), status="active",
    )
    assert [item[0] for item in reminder_service.due_occurrences(daily, now, catch_up_minutes=60)] == [
        datetime(2026, 12, 25, 8, 0)
    ]
    assert [item[0] for item in reminder_service.due_occurrences(daily, now, catch_up_minutes=2000)] == [
        datetime(2026, 12, 24, 8, 0),
        datetime(2026, 12, 25, 8, 0),
    ]
    assert reminder_service.next_occurrence(daily, now) == datetime(2026, 12, 26, 8, 0)

    weekly = Reminder(
        id=4, session_id="alice", title="weekly", repeat_rule="weekly",
        due_at=datetime(2026, 12, 18, 9, 0), status="active",
    )
    assert [item[0] for item in reminder_service.due_occurrences(
        weekly, datetime(2026, 12, 25, 9, 1), catch_up_minutes=8 * 24 * 60
    )] == [datetime(2026, 12, 18, 9, 0), datetime(2026, 12, 25, 9, 0)]

    advanced = Reminder(
        id=5, session_id="alice", title="advanced", advance_minutes=15,
        due_at=datetime(2026, 12, 26, 8, 30), status="active",
    )
    assert reminder_service.due_occurrences(
        advanced, datetime(2026, 12, 26, 8, 20), catch_up_minutes=60
    ) == [(datetime(2026, 12, 26, 8, 30), datetime(2026, 12, 26, 8, 15))]


def test_create_list_and_cancel_reminders_are_scoped(business, monkeypatch):
    from app.src.service import reminder_service as module

    monkeypatch.setattr(module, "SessionLocal", business)
    service = module.ReminderService()
    future = (datetime.now() + timedelta(hours=2)).replace(microsecond=0)
    created = service.create_reminder("alice", "喝水", future)
    assert created["title"] == "喝水"
    assert created["next_occurrence_at"] == future.isoformat()
    assert [item["id"] for item in service.list_reminders("alice")] == [created["id"]]
    assert service.list_reminders("bob") == []
    assert service.cancel_reminder(created["id"], "bob") is None
    cancelled = service.cancel_reminder(created["id"], "alice")
    assert cancelled["status"] == "cancelled"
    assert service.list_reminders("alice") == []


def test_repeating_reminder_rolls_past_anchor_forward(business, monkeypatch):
    from app.src.service import reminder_service as module

    monkeypatch.setattr(module, "SessionLocal", business)
    service = module.ReminderService()
    now = datetime.now()
    created = service.create_reminder(
        "alice", "吃药", now - timedelta(days=2), repeat_rule="daily"
    )
    due = datetime.fromisoformat(created["due_at"])
    assert due > now
    assert due.time() == now.replace(microsecond=0).time()


def test_scheduler_persists_in_app_notification_once_even_if_push_fails(business, monkeypatch):
    from app.src.common.config import base_config, db_config
    from app.src.service import push_service, scheduler

    monkeypatch.setattr(db_config, "SessionLocal", business)
    monkeypatch.setattr(base_config.settings, "reminder_catch_up_minutes", 60)
    monkeypatch.setattr(base_config.settings, "reminder_max_pushes_per_tick", 5)
    now = datetime(2026, 12, 25, 8, 5)

    class Clock(datetime):
        @classmethod
        def now(cls):
            return now

    monkeypatch.setattr(scheduler, "datetime", Clock)
    with business() as db:
        db.add(Reminder(
            session_id="alice", title="吃药", due_at=now - timedelta(minutes=1),
            repeat_rule="once", status="active",
        ))
        db.commit()

    push = Mock(return_value=False)
    monkeypatch.setattr(push_service, "push_configured", lambda: True)
    monkeypatch.setattr(push_service, "push_notification", push)
    asyncio.run(scheduler._push_due_reminders_job())
    asyncio.run(scheduler._push_due_reminders_job())

    with business() as db:
        assert db.scalar(select(func.count()).select_from(ProactiveNotification)) == 1
        assert db.scalar(select(func.count()).select_from(NotificationReceipt)) == 1
        reminder = db.scalars(select(Reminder)).one()
        assert reminder.status == "done"
        notification = db.scalars(select(ProactiveNotification)).one()
        assert notification.session_id == "alice"
        assert "吃药" in notification.title
    assert push.call_count == 1


def test_scheduler_catches_up_recurring_reminders_inside_window(business, monkeypatch):
    from app.src.common.config import base_config, db_config
    from app.src.service import push_service, scheduler

    monkeypatch.setattr(db_config, "SessionLocal", business)
    monkeypatch.setattr(base_config.settings, "reminder_catch_up_minutes", 3 * 24 * 60)
    monkeypatch.setattr(base_config.settings, "reminder_max_pushes_per_tick", 10)
    monkeypatch.setattr(push_service, "push_configured", lambda: False)
    now = datetime(2026, 12, 25, 18, 0)

    class Clock(datetime):
        @classmethod
        def now(cls):
            return now

    monkeypatch.setattr(scheduler, "datetime", Clock)
    with business() as db:
        db.add(Reminder(
            session_id="alice", title="吃药", due_at=now - timedelta(days=2),
            repeat_rule="daily", status="active",
        ))
        db.commit()

    asyncio.run(scheduler._push_due_reminders_job())

    with business() as db:
        assert db.scalar(select(func.count()).select_from(ProactiveNotification)) == 3
        reminder = db.scalars(select(Reminder)).one()
        assert reminder.status == "active"


def test_reminder_api_scopes_identity_and_inbox():
    from app.src.common.config.app_config import create_app
    from app.src.service.auth_service import login_user

    username = "rem-" + uuid4().hex[:10]
    other = "rem-" + uuid4().hex[:10]
    login_user(username, "correct-password", allow_create=True)
    client = TestClient(create_app())
    assert client.post(
        "/api/auth/login", json={"username": username, "password": "correct-password"}
    ).status_code == 200
    due = (datetime.now() + timedelta(hours=2)).replace(microsecond=0)
    created = client.post("/api/reminders", json={
        "session_id": username,
        "title": "喝水",
        "due_at": due.isoformat(),
        "repeat_rule": "once",
    })
    assert created.status_code == 200
    reminder_id = created.json()["result"]["reminder"]["id"]

    listed = client.get("/api/reminders", params={"session_id": username})
    assert listed.status_code == 200
    assert listed.json()["result"]["count"] == 1
    assert client.get("/api/reminders", params={"session_id": other}).status_code == 403
    assert client.delete(f"/api/reminders/{reminder_id}", params={"session_id": other}).status_code == 403

    inbox = client.get("/api/notifications", params={"session_id": username})
    assert inbox.status_code == 200
    assert inbox.json()["result"]["unread_count"] == 0
    assert client.post("/api/notifications/read", json={"session_id": username}).status_code == 200
    assert client.delete(f"/api/reminders/{reminder_id}", params={"session_id": username}).status_code == 200
    assert client.get("/api/reminders", params={"session_id": username}).json()["result"]["count"] == 0
    client.close()


def test_existing_business_v1_database_gets_proactive_tables(tmp_path, monkeypatch):
    from sqlalchemy import create_engine, inspect, text

    from app.src.common.config import db_config
    from app.src.common.config.schema_migrations import migrate

    database_url = f"sqlite:///{(tmp_path / 'v1.db').as_posix()}"
    engine = create_engine(database_url)
    migrate(engine, Base.metadata, [("legacy_business_baseline_v1", db_config._baseline)])
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE proactive_notifications")
        conn.exec_driver_sql("DROP TABLE reminders")
    monkeypatch.setattr(db_config, "engine", engine)
    monkeypatch.setattr(db_config.settings, "database_url", database_url)
    db_config.init_db()
    with engine.connect() as conn:
        assert conn.execute(text(
            "SELECT version FROM business_schema_revisions ORDER BY version"
        )).all() == [(1,), (2,)]
    assert {"reminders", "proactive_notifications"}.issubset(set(inspect(engine).get_table_names()))
    engine.dispose()


def test_notification_inbox_is_idempotent_and_scoped(business, monkeypatch):
    from app.src.service import notification_service as module

    monkeypatch.setattr(module, "SessionLocal", business)
    service = module.NotificationService()
    first = service.record("alice", "title", "body", key="notif:1")
    again = service.record("alice", "title", "body", key="notif:1")
    assert first["id"] == again["id"]
    service.record("bob", "title", "bob-body", key="notif:2")
    assert service.unread_count("alice") == 1
    assert service.mark_read("alice", [first["id"]]) == 1
    assert service.unread_count("alice") == 0
    assert service.unread_count("bob") == 1
    assert all(item["session_id"] == "alice" for item in service.list_notifications("alice"))


def test_reminder_creation_is_a_task_episode_signal():
    from app.src.service.topic_service import _classify_turn

    assert _classify_turn({
        "used_tool": "create_reminder",
        "decision": {"action": "create_reminder"},
    }) == "task"


def test_agent_tools_create_and_list_reminders():
    from app.src.agent import graph_chat as graph
    from app.src.common.harness.context import turn_context

    owner = "agent-rem-" + uuid4().hex[:10]
    due = (datetime.now() + timedelta(days=1)).replace(microsecond=0)
    with turn_context(owner):
        created = graph._node_run_tool({
            "session_id": owner,
            "user_message": "每天提醒我吃药",
            "decision": {
                "action": "create_reminder",
                "args": {"title": "吃药", "due_at": due.isoformat(), "repeat": "daily"},
            },
        })
    assert created["used_tool"] == "create_reminder"
    assert "已设置提醒" in created["answer"]

    with turn_context(owner):
        listed = graph._node_run_tool({
            "session_id": owner,
            "user_message": "我的提醒",
            "decision": {"action": "query_reminders", "args": {}},
        })
    assert listed["used_tool"] == "query_reminders"
    assert "吃药" in listed["answer"]


def test_demo_reminder_decision_and_missing_time():
    from app.src.demo.provider import decision

    now = datetime(2026, 12, 25, 12, 0)
    result = decision("每天早上8点提醒我吃药", now)
    assert result["action"] == "create_reminder"
    assert result["args"]["title"] == "吃药"
    assert result["args"]["repeat"] == "daily"
    assert result["args"]["due_at"].endswith("08:00:00")
    advanced = decision("明天下午3点提前15分钟提醒我开会", now)
    assert advanced["args"]["advance_minutes"] == 15
    assert advanced["args"]["title"] == "开会"
    assert decision("提醒我吃药", now)["action"] == "clarify"
