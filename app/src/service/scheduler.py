"""APScheduler 后台定时任务。

提供三种周期性推送：
1. 晨间简报（08:00 默认）：今日待办 + 天气
2. 晚间复盘（21:00 默认）：今日已完成事项 + 记录
3. 到点待办推送（每分钟）：带具体钟点/周期的待办到期时推送
"""

from __future__ import annotations

import logging
import asyncio
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from sqlalchemy import select

from ..common.config.base_config import settings

logger = logging.getLogger("LifeOps-Agent")

scheduler: AsyncIOScheduler | None = None

# 已推送过的待办去重：key = "{todo_id}:{occurrence_date}"，防止每分钟扫描重复推送。
_pushed_todo_keys: set[str] = set()

# 供 /health/scheduler 观测最近一次主动提醒扫描；不暴露通知内容。
_last_reminder_scan_at: datetime | None = None
_last_reminder_scan_error: str | None = None


# ---------------------------------------------------------------------------
# 任务定义
# ---------------------------------------------------------------------------

async def _morning_briefing_job():
    today = date.today()
    weekday_cn = ["一", "二", "三", "四", "五", "六", "日"][today.weekday()]
    lines = [f"早上好！今天是 {today.month}月{today.day}日 星期{weekday_cn}"]

    # 天气
    try:
        from .weather_service import weather_service
        weather = await asyncio.to_thread(weather_service.query, settings.default_weather_city)
        if weather:
            live = weather.get("live") or {}
            forecast = (weather.get("forecast") or [{}])[0]
            description = live.get("weather") or forecast.get("dayweather", "未知")
            temperature = live.get("temperature") or forecast.get("daytemp", "--")
            lines.append(f"🌤 天气：{description}，{temperature}℃")
    except Exception as exc:
        logger.debug("morning briefing weather fetch failed: %s", exc)

    # 今日待办（含周期待办与带钟点事项）
    try:
        from ..domain.entity.chat_entity import TodoItem
        from ..common.config.db_config import SessionLocal
        from .todo_service import TodoService

        day_start = datetime.combine(today, datetime.min.time())
        today_dt = datetime.now()
        with SessionLocal() as db:
            rows = db.execute(select(TodoItem).order_by(TodoItem.due_at.asc())).scalars().all()
        todos = [
            t
            for t in rows
            if not TodoService._done_today(t, day_start)
            and (
                (t.due_at is not None and day_start <= t.due_at < day_start + timedelta(days=1))
                or TodoService._is_recurring_active(t, today_dt)
            )
        ]
        if todos:
            lines.append(f"📋 今日待办 ({len(todos)}项)：")
            for t in todos[:6]:
                time_str = t.due_at.strftime("%H:%M") if t.due_at and (t.due_at.hour or t.due_at.minute) else ""
                lines.append(f"  • {t.title}" + (f" {time_str}" if time_str else ""))
        else:
            lines.append("📋 今日暂无待办")
    except Exception as exc:
        logger.debug("morning briefing todos fetch failed: %s", exc)

    body = "\n".join(lines)

    from .push_service import push_notification
    await asyncio.to_thread(push_notification, "LifeOps 晨间简报", body)


async def _daily_review_job():
    today = date.today()
    weekday_cn = ["一", "二", "三", "四", "五", "六", "日"][today.weekday()]
    lines = [f"🌙 晚间复盘 — {today.month}月{today.day}日 星期{weekday_cn}"]

    # 今日已完成待办
    try:
        from ..domain.entity.chat_entity import TodoItem
        from ..common.config.db_config import SessionLocal

        local_now = datetime.now()
        local_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
        with SessionLocal() as db:
            done = db.execute(
                select(TodoItem)
                .where(TodoItem.is_completed == True)
                .where(TodoItem.completed_at >= local_start)
                .where(TodoItem.completed_at < local_start + timedelta(days=1))
                .order_by(TodoItem.completed_at.asc())
            ).scalars().all()
            if done:
                lines.append(f"✅ 今日完成 ({len(done)}项)：")
                for t in done[:10]:
                    lines.append(f"  • {t.title}")
            else:
                lines.append("✅ 今日暂无完成事项")
    except Exception as exc:
        logger.debug("daily review todos fetch failed: %s", exc)

    # 今日新增的个人事件（created_at 按 UTC 存储，需用 UTC 日界）
    try:
        from ..domain.entity.chat_entity import LifeEvent
        from ..common.config.db_config import SessionLocal

        from datetime import timezone
        utc_start = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).replace(tzinfo=None)
        with SessionLocal() as db:
            events = db.execute(
                select(LifeEvent)
                .where(LifeEvent.created_at >= utc_start)
                .where(LifeEvent.created_at < utc_start + timedelta(days=1))
            ).scalars().all()
            if events:
                lines.append(f"📝 记录事件 ({len(events)}项)")
    except Exception as exc:
        logger.debug("daily review events fetch failed: %s", exc)

    body = "\n".join(lines)

    from .push_service import push_notification
    await asyncio.to_thread(push_notification, "LifeOps 晚间复盘", body)


# ---------------------------------------------------------------------------
# 到点待办推送：带具体钟点(或周期)的待办在到期时推送一次
# ---------------------------------------------------------------------------

def _dedupe_pushed_keys() -> None:
    """清理过期去重键，防止集合无限增长。"""
    today = date.today().isoformat()
    stale = [k for k in _pushed_todo_keys if k.split(":", 1)[-1] < today]
    for k in stale:
        _pushed_todo_keys.discard(k)


async def _push_due_todos_job():
    now = datetime.now()
    _dedupe_pushed_keys()
    try:
        from ..domain.entity.chat_entity import TodoItem, NotificationReceipt
        from ..common.config.db_config import SessionLocal
        from .todo_service import TodoService
        from .push_service import push_notification

        window_start = now - timedelta(minutes=5)
        with SessionLocal() as db:
            rows = db.execute(select(TodoItem)).scalars().all()
            sent_keys = set(db.execute(select(NotificationReceipt.key)).scalars().all())

        candidates: list[tuple[TodoItem, datetime]] = []  # (待办, 本次触发时间)
        for t in rows:
            if t.due_at is None:
                continue
            if not (t.due_at.hour or t.due_at.minute):
                continue  # 纯日期待办不推送
            if t.repeat_rule in {"daily", "weekly"}:
                for day in {window_start.date(), now.date()}:
                    occurrence = datetime.combine(day, t.due_at.time())
                    day_start = occurrence.replace(hour=0, minute=0, second=0, microsecond=0)
                    if (TodoService._is_recurring_active(t, occurrence)
                            and not TodoService._done_today(t, day_start)
                            and window_start <= occurrence <= now):
                        candidates.append((t, occurrence))
            else:
                if not t.is_completed and window_start <= t.due_at <= now:
                    candidates.append((t, t.due_at))

        pushed = 0
        for t, occurrence in sorted(candidates, key=lambda item: item[1]):
            key = f"{t.id}:{occurrence.isoformat()}"
            if key in sent_keys:
                continue
            if pushed >= 3:
                break
            time_str = occurrence.strftime("%H:%M")
            if not await asyncio.to_thread(push_notification, f"⏰ {t.title}", f"到期时间 {time_str}，该做这件事了"):
                continue
            with SessionLocal() as db:
                db.add(NotificationReceipt(key=key))
                db.commit()
            _pushed_todo_keys.add(key)
            pushed += 1
        if pushed:
            logger.info("scheduler pushed %d due todos", pushed)
    except Exception as exc:
        logger.warning("due todos push failed: %s", exc)


# ---------------------------------------------------------------------------
# 用户自定义提醒：扫描到点提醒，写入应用内通知并按配置尝试外部推送
# ---------------------------------------------------------------------------

async def _push_due_reminders_job():
    """Deliver due reminders exactly once per occurrence.

    The notification is always persisted in the business database first, so the
    user can still see it after reopening the app even when no external push
    channel is configured. An external channel is attempted on a best-effort
    basis afterward; its failure does not lose the durable in-app notification.
    """
    global _last_reminder_scan_at, _last_reminder_scan_error
    now = datetime.now()
    _last_reminder_scan_at = now
    _last_reminder_scan_error = None
    try:
        from ..common.config.db_config import SessionLocal
        from ..domain.entity.chat_entity import NotificationReceipt, ProactiveNotification, Reminder
        from .push_service import push_configured, push_notification
        from .reminder_service import reminder_service

        with SessionLocal() as db:
            reminders = db.execute(
                select(Reminder).where(Reminder.status == "active")
            ).scalars().all()
            sent_keys = set(db.execute(select(NotificationReceipt.key)).scalars().all())

        candidates: list[tuple[datetime, datetime, Reminder, str]] = []
        for reminder in reminders:
            for occurrence, fire_at in reminder_service.due_occurrences(
                reminder, now, settings.reminder_catch_up_minutes
            ):
                key = f"reminder:{reminder.id}:{occurrence.isoformat()}"
                if key not in sent_keys:
                    candidates.append((fire_at, occurrence, reminder, key))
        candidates.sort(key=lambda item: (item[0], item[2].id))

        limit = max(1, settings.reminder_max_pushes_per_tick)
        delivered = 0
        for _, occurrence, reminder, key in candidates[:limit]:
            try:
                title = f"⏰ {reminder.title}"[:255]
                body_lines = [f"提醒时间 {occurrence.strftime('%m月%d日 %H:%M')}"]
                if occurrence < now - timedelta(minutes=1):
                    body_lines.append("（补发）")
                if reminder.advance_minutes:
                    minutes_left = int((occurrence - now).total_seconds() // 60)
                    if minutes_left > 0:
                        body_lines.append(f"提前 {minutes_left} 分钟提醒")
                if reminder.note:
                    body_lines.append(reminder.note)
                body = "\n".join(body_lines)

                # Persist the in-app notification first: the durable inbox entry
                # must survive even if the external push call hangs or fails.
                with SessionLocal() as db:
                    db_reminder = db.get(Reminder, reminder.id)
                    if db_reminder is None or db_reminder.status != "active":
                        continue
                    if db.get(NotificationReceipt, key) is not None:
                        continue
                    existing = db.scalar(
                        select(ProactiveNotification).where(ProactiveNotification.key == key)
                    )
                    if existing is None:
                        db.add(ProactiveNotification(
                            session_id=db_reminder.session_id,
                            kind="reminder",
                            key=key,
                            title=title,
                            body=body,
                        ))
                        db.commit()

                # External push is best effort; failure does not discard the
                # persisted in-app notification.
                if push_configured():
                    try:
                        external_ok = await asyncio.to_thread(push_notification, title, body)
                    except Exception:
                        external_ok = False
                    if not external_ok:
                        logger.warning("reminder external push failed key=%s", key)

                with SessionLocal() as db:
                    db_reminder = db.get(Reminder, reminder.id)
                    if db_reminder is None or db_reminder.status != "active":
                        continue
                    if db.get(NotificationReceipt, key) is not None:
                        continue
                    db.add(NotificationReceipt(key=key))
                    db_reminder.last_fired_at = now
                    if reminder_service.last_occurrence_reached(db_reminder, occurrence):
                        db_reminder.status = "done"
                    db.commit()
                delivered += 1
            except Exception as exc:
                _last_reminder_scan_error = type(exc).__name__
                logger.warning("reminder delivery failed key=%s error_type=%s", key, type(exc).__name__)
        if delivered:
            logger.info("scheduler delivered %d reminder notifications", delivered)
    except Exception as exc:
        _last_reminder_scan_error = type(exc).__name__
        logger.warning("reminder scan failed: %s", exc)


# ---------------------------------------------------------------------------
# 启动 / 停止
# ---------------------------------------------------------------------------

def start_scheduler():
    global scheduler, _last_reminder_scan_at, _last_reminder_scan_error
    if scheduler is not None:
        logger.warning("scheduler already started")
        return

    scheduler_timezone = None
    if settings.scheduler_timezone:
        try:
            scheduler_timezone = ZoneInfo(settings.scheduler_timezone)
        except Exception as exc:
            raise RuntimeError("SCHEDULER_TIMEZONE 不是有效的时区") from exc

    scheduler_options = {
        "job_defaults": {
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": settings.scheduler_misfire_grace_seconds,
        },
    }
    if scheduler_timezone is not None:
        scheduler_options["timezone"] = scheduler_timezone
    scheduler = AsyncIOScheduler(**scheduler_options)
    _last_reminder_scan_at = None
    _last_reminder_scan_error = None

    # 晨间简报
    morning_time = (settings.schedule_morning_briefing or "").strip()
    if morning_time:
        hour, minute = morning_time.split(":")
        scheduler.add_job(
            _morning_briefing_job,
            trigger="cron",
            hour=int(hour),
            minute=int(minute),
            id="morning_briefing",
            replace_existing=True,
        )
        logger.info("scheduler: morning briefing at %s", morning_time)

    # 晚间复盘
    review_time = (settings.schedule_daily_review or "").strip()
    if review_time:
        hour, minute = review_time.split(":")
        scheduler.add_job(
            _daily_review_job,
            trigger="cron",
            hour=int(hour),
            minute=int(minute),
            id="daily_review",
            replace_existing=True,
        )
        logger.info("scheduler: daily review at %s", review_time)

    # 到点待办推送：每分钟扫描一次
    scheduler.add_job(
        _push_due_todos_job,
        trigger="interval",
        minutes=1,
        id="push_due_todos",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    logger.info("scheduler: due todos push every 1 minute")

    # 用户自定义提醒：按配置间隔扫描，支持停机后补发。
    scheduler.add_job(
        _push_due_reminders_job,
        trigger="interval",
        seconds=settings.reminder_poll_seconds,
        id="push_due_reminders",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    logger.info("scheduler: reminders scanned every %s seconds", settings.reminder_poll_seconds)

    scheduler.start()
    logger.info("APScheduler started")


def scheduler_status() -> dict:
    """Safe, content-free scheduler state for always-on diagnostics."""
    current = scheduler
    jobs = []
    if current is not None:
        for job in current.get_jobs():
            next_run = getattr(job, "next_run_time", None)
            jobs.append({
                "id": job.id,
                "next_run_at": next_run.isoformat() if next_run else None,
            })
    return {
        "enabled": bool(settings.scheduler_enabled),
        "running": bool(current is not None and getattr(current, "running", False)),
        "timezone": str(getattr(current, "timezone", None)) if current is not None else (
            settings.scheduler_timezone or "local"
        ),
        "jobs": jobs,
        "last_reminder_scan_at": _last_reminder_scan_at.isoformat() if _last_reminder_scan_at else None,
        "last_reminder_scan_error": _last_reminder_scan_error,
    }


def stop_scheduler():
    global scheduler
    if scheduler is None:
        return
    scheduler.shutdown(wait=False)
    scheduler = None
    logger.info("APScheduler stopped")
