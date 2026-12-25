"""HTTP API for proactive reminders and the in-app notification inbox."""

from fastapi import APIRouter, HTTPException, Query

from ..common.config.log_config import logger
from ..common.domain.response import success_response
from ..domain.dto.reminder_dto import NotificationReadRequest, ReminderCreateRequest
from ..service.notification_service import notification_service
from ..service.reminder_service import reminder_service

router = APIRouter()


@router.get("/api/reminders")
def list_reminders(session_id: str):
    try:
        reminders = reminder_service.list_reminders(session_id)
        return success_response(data={"reminders": reminders, "count": len(reminders)})
    except Exception:
        logger.exception("list reminders failed")
        raise HTTPException(status_code=500, detail="提醒加载失败，请稍后重试")


@router.post("/api/reminders")
def create_reminder(request: ReminderCreateRequest):
    try:
        reminder = reminder_service.create_reminder(
            session_id=request.session_id,
            title=request.title,
            due_at=request.due_at,
            repeat_rule=request.repeat_rule,
            repeat_until=request.repeat_until,
            note=request.note,
            advance_minutes=request.advance_minutes,
            source="api",
        )
        return success_response(data={"reminder": reminder})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("create reminder failed")
        raise HTTPException(status_code=500, detail="创建提醒失败，请稍后重试")


@router.delete("/api/reminders/{reminder_id}")
def cancel_reminder(reminder_id: int, session_id: str):
    try:
        reminder = reminder_service.cancel_reminder(reminder_id, session_id)
    except Exception:
        logger.exception("cancel reminder failed")
        raise HTTPException(status_code=500, detail="取消提醒失败，请稍后重试")
    if reminder is None:
        raise HTTPException(status_code=404, detail="提醒不存在或已结束")
    return success_response(data={"reminder": reminder})


@router.get("/api/notifications")
def list_notifications(
    session_id: str,
    unread_only: bool = False,
    limit: int = Query(default=20, ge=1, le=100),
):
    try:
        notifications = notification_service.list_notifications(
            session_id, limit=limit, unread_only=unread_only
        )
        return success_response(
            data={
                "notifications": notifications,
                "unread_count": notification_service.unread_count(session_id),
            }
        )
    except Exception:
        logger.exception("list notifications failed")
        raise HTTPException(status_code=500, detail="通知加载失败，请稍后重试")


@router.post("/api/notifications/read")
def mark_notifications_read(request: NotificationReadRequest):
    try:
        marked = notification_service.mark_read(request.session_id, request.ids)
        return success_response(
            data={
                "marked": marked,
                "unread_count": notification_service.unread_count(request.session_id),
            }
        )
    except Exception:
        logger.exception("mark notifications read failed")
        raise HTTPException(status_code=500, detail="更新通知状态失败，请稍后重试")
