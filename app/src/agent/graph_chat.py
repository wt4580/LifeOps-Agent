"""基于 LangGraph 的聊天状态机编排。

Chat -> (LLM decide) -> Tool -> Update state -> (maybe HITL) -> Final answer -> (proactive advice)
"""
from __future__ import annotations

import json
import asyncio
import re
from uuid import uuid4
from datetime import datetime, timedelta
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langchain_core.runnables import RunnableLambda
from langgraph.errors import GraphRecursionError
from langgraph.types import Command, interrupt
from sqlalchemy import select

from ..common.config.db_config import SessionLocal
from ..common.config.base_config import settings
from ..common.config.log_config import logger
from ..common.harness.context import (
    TurnContext,
    TurnLimitExceeded,
    get_turn_context,
    turn_context,
    ensure_turn_active,
)
from ..common.harness.interceptors import CallContext, InvalidToolArguments, PolicyViolation, tool_chain
from ..common.domain.tool_errors import ToolExecutionFailure, ToolResultRejected, failure_result
from ..domain.tool_registry import TOOLS, validate_tool_args
from ..domain.tool_registry import tool_catalog

# LLM 每次可见的最近对话条数，必须与 chat_prune_target 一致以避免盲区
RECENT_DIALOGUE_LIMIT = 50
from ..common.config.llm_config import chat_completion
from ..domain.entity.chat_entity import ChatMessage, ConversationSummary, TodoItem
from .planner.planner import detect_affirmation, detect_rejection, propose_plan
from ..util.retrieval.retrieval import rag_answer, search_chunks
from .time.time_parser import normalize_date_hint
from .memory.personal_memory import decide_proactive_advice
from ..domain.dto.memory_dto import ProactiveAdviceDecision
from ..common.md_loader import load_markdown_context
from ..service.topic_service import build_focus_context, load_task_index, revive_topic

# 流式推送：session_id → asyncio.Queue，图节点执行时实时推送，不入 checkpoint
_progress_queues: dict[str, Any] = {}
_progress_loops: dict[int, Any] = {}
from ..service.calendar_service import CalendarService, CalendarServiceError
from ..service.weather_service import weather_service, WeatherServiceError
from ..util.retrieval.retrieval import get_available_knowledge_topics
from ..domain.entity.chatstate_entity import ChatState

# 范围查询待办：当用户问“未来几天安排”时使用。
def _query_todos(*, start: datetime, end: datetime, session_id: str) -> list[dict[str, Any]]:
    from ..service.todo_service import TodoService

    with SessionLocal() as db:
        rows = (
            db.execute(
                select(TodoItem).where(TodoItem.session_id == session_id).order_by(TodoItem.due_at.asc())
            )
            .scalars()
            .all()
        )

    today_start = start.replace(hour=0, minute=0, second=0, microsecond=0)
    result: list[dict[str, Any]] = []
    for r in rows:
        if r.due_at is not None and start <= r.due_at < end:
            result.append(r)
        elif r.due_at is None and not r.is_completed:
            result.append(r)
        elif TodoService._is_recurring_active(r, start) and not TodoService._done_today(r, today_start):
            result.append(r)
    return [{"title": r.title, "due_at": r.due_at.isoformat() if r.due_at else None} for r in result]


def _resolve_memory_owner_id(session_id: str) -> str:
    return session_id


def _get_summary(session_id: str) -> str | None:
    with SessionLocal() as db:
        row = (
            db.execute(
                select(ConversationSummary)
                .where(ConversationSummary.session_id == session_id)
                .order_by(ConversationSummary.updated_at.desc())
                .limit(1)
            )
            .scalars()
            .first()
        )
    return row.summary_text if row else None





def _should_check_proactive(state: ChatState) -> bool:
    """判断是否需要执行主动决策。HITL 流程和 quick 模式跳过。"""
    if state.get("turn_aborted"):
        return False
    if state.get("mode") == "quick":
        return False
    used_tool = state.get("used_tool")
    return used_tool not in {"plan_proposal", "plan_gate_cancel", "plan_gate_wait", "plan_gate_confirm"}


# trace 是可审计轨迹，这个函数统一追加步骤，前端右侧面板依赖它渲染。
def _append_trace(state: ChatState, step: dict[str, Any]) -> None:
    trace = state.setdefault("trace", {"steps": []})
    trace.setdefault("steps", []).append(step)


# 统一构造 trace step，保证每一步都有 type/name/timestamp。
def _trace_step(*, step_type: str, name: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "type": step_type,
        "name": name,
        "ts": datetime.now().isoformat(timespec="seconds"),
        **kwargs,
    }


_TURN_LIMIT_FALLBACK = (
    "抱歉，这次处理步骤太多，我先到这里。可以换个更具体的说法，或稍后再试。"
)


def _build_turn_abort_state(*, session_id: str, user_message: str, reason: str) -> ChatState:
    """预算 / 递归超限时的兜底状态，保证前端一定能拿到 answer。"""
    return {
        "session_id": session_id,
        "user_message": user_message,
        "answer": _TURN_LIMIT_FALLBACK,
        "mode": "quick",
        "used_tool": None,
        "citations": [],
        "proposal_id": None,
        "proposal": None,
        "trace": {
            "meta": {"graph": "chat_v2", "aborted": True, "reason": reason},
            "steps": [
                _trace_step(
                    step_type="postprocess",
                    name="turn_abort",
                    output={"reason": reason},
                )
            ],
        },
    }





def _resolve_relative_dates(message: str) -> str:
    today = datetime.now().date()
    for word, offset in [("大后天", 3), ("后天", 2), ("明天", 1), ("今天", 0)]:
        if word in message:
            resolved = (today + timedelta(days=offset)).strftime("%m月%d日")
            message = message.replace(word, resolved)
    return message


def _build_effective_message(user_message: str, profile_context: str | None) -> str:
    parts = [f"用户输入: {user_message}"]
    if profile_context:
        parts.append(f"用户画像: {profile_context}")
    return "\n".join(parts)


def _emit_progress(q, event):
    loop = _progress_loops.get(id(q))
    if loop is not None:
        loop.call_soon_threadsafe(q.put_nowait, event)
    else:
        q.put_nowait(event)


def _push_progress(state: ChatState, msg: str, detail: dict | None = None):
    q = _progress_queues.get(state.get("session_id", ""))
    if q is not None:
        try:
            _emit_progress(q, {"type": "step", "message": msg, "detail": detail or {}})
        except Exception:
            pass


def _push_anim(state: ChatState, stage: str):
    """向前端推送动画阶段切换事件（SSE 原样透传）。"""
    q = _progress_queues.get(state.get("session_id", ""))
    if q is not None:
        try:
            _emit_progress(q, {"type": "anim", "stage": stage})
        except Exception:
            pass


def _set_progress_queue(session_id: str, q: Any):
    if q is not None:
        _progress_queues[session_id] = q
        try:
            _progress_loops[id(q)] = asyncio.get_running_loop()
        except RuntimeError:
            pass


def _clear_progress_queue(session_id: str):
    q = _progress_queues.pop(session_id, None)
    _progress_loops.pop(id(q), None)


def _push_delta(state: ChatState, text: str):
    q = _progress_queues.get(state.get("session_id", ""))
    if q is not None:
        try:
            _emit_progress(q, {"type": "delta", "delta": text})
        except Exception:
            pass


def _make_on_token(state: ChatState):
    q = _progress_queues.get(state.get("session_id", ""))
    if q is None:
        return None
    def on_token(token: str):
        try:
            _emit_progress(q, {"type": "delta", "delta": token})
        except Exception:
            pass
    return on_token


def _is_bare_confirmation_text(text: str) -> bool:
    stripped = (text or "").strip()
    return stripped in {"需要", "要", "可以", "好的", "好", "行", "确认", "不用", "不要", "算了", "取消"}


# -----------------------------
# LangGraph 节点
# -----------------------------

# 第一个节点：加载上下文。
# 顺序上它永远先于 hitl_check/decide，因为后续节点都可能依赖 checkpoint 里恢复出来的 history/summary。
def _node_load_context(state: ChatState) -> ChatState:
    _push_progress(state, "正在加载上下文...")
    history = list(state.get("history") or [])
    state["history"] = history
    state["recent_dialogue"] = history[-RECENT_DIALOGUE_LIMIT:]
    state["summary"] = _get_summary(state["session_id"])
    state["trace"] = {
        "meta": {"graph": "chat_v2", "started_at": datetime.now().isoformat(timespec="seconds")},
        "steps": [],
    }
    state["answer"] = ""
    state["used_tool"] = None
    state["citations"] = []
    state["decision"] = {}
    state["turn_aborted"] = False
    state["proposal_id"] = None
    state["proposal"] = None
    state["plan"] = []
    state["plan_index"] = 0
    try:
        from ..service.goal_service import goal_service
        session_id = state["session_id"]
        memory_owner = _resolve_memory_owner_id(session_id)
        state["goals"] = goal_service.get_active_goals(memory_owner)
    except Exception as exc:
        logger.warning("load goals failed: %s", exc)
        state["goals"] = []
    _append_trace(
        state,
        _trace_step(
            step_type="graph_node",
            name="load_context",
            output={"history_len": len(history), "recent_dialogue_len": len(state["recent_dialogue"]), "has_summary": bool(state.get("summary"))},
        ),
    )
    return state


_BUSINESS_DB_TABLES = {
    "user_profiles": "用户画像：height_cm/weight_kg/age/gender/occupation/city/goals 等个人信息",
    "todo_items": "待办事项：title/due_at/is_completed/repeat_rule/repeat_until",
    "calendar_events": "日历日程：title/start_at/end_at/location",
    "life_events": "生活事件：category/title/event_time/amount/importance/tags",
    "accounts": "账户：name/balance",
    "transactions": "账目收支：amount/category/description/transaction_at",
    "goal_items": "长期目标：title/category/status/progress_pct/sub_goals",
    "conversation_summaries": "历史对话摘要：summary_text（了解用户过往话题）",
    "memory_candidates": "记忆条目：kind/title/occurred_at/notes（偏好/模式/事件）",
    "chat_messages": "历史聊天记录：role/content/created_at",
    "reminders": "主动提醒：title/due_at/repeat_rule/status/note",
    "proactive_notifications": "应用内主动通知：kind/title/body/read_at",
}


def _business_db_inventory_text() -> str:
    """生成业务库可查询表清单，供 decompose 决策时判断答案是否已在库中。"""
    lines = ["业务数据库（business）可查询的业务表（除 user_profiles 外均带 session_id 字段，需用用户 session_id 过滤）："]
    for table, desc in _BUSINESS_DB_TABLES.items():
        lines.append(f"- {table}: {desc}")
    return "\n".join(lines)


def _node_decompose(state: ChatState, *, _repair_reason: str | None = None) -> ChatState:
    if state.get("turn_aborted"):
        return state
    msg = (state.get("user_message") or "").strip()

    # ---- 内部路由逻辑（非 LLM，快速分支） ----

    # 2) 重试：上一步 verify 不通过
    retry_info = state.get("retry_info")
    if retry_info:
        plan = state.get("plan") or []
        plan_index = state.get("plan_index", 0)
        if plan and plan_index < len(plan):
            step = plan[plan_index]
            fix_suggestion = retry_info.get("fix_suggestion", "")
            if step["action"] == "query_knowledge":
                args = step.get("args") or {}
                args["question"] = f"{args.get('question', '')}（修正：{fix_suggestion}）"
                step["args"] = args
            elif step["action"] == "query_weather":
                args = step.get("args") or {}
                if fix_suggestion and not args.get("city"):
                    args["city"] = fix_suggestion
                    step["args"] = args
            state["retry_info"] = None
            state["decision"] = {
                "action": step["action"],
                "args": step.get("args") or {},
                "assistant_message": "",
                "trace": {"intent": "plan_retry", "why": f"重试第{plan_index+1}步：{step.get('purpose', step['action'])}"},
            }
            return state
        # quick 模式无 plan：直接沿用上一次 decision
        prev = state.get("decision") or {}
        state["retry_info"] = None
        state["decision"] = {
            "action": prev.get("action", "normal_chat"),
            "args": prev.get("args") or {},
            "assistant_message": "",
            "trace": {"intent": "quick_retry", "why": "快速模式重试"},
        }
        return state

    # Runtime limits belong to harness; a valid plan may contain more than four steps.

    # 4) 多步计划：还有未执行的步骤
    plan = state.get("plan") or []
    plan_index = state.get("plan_index", 0)
    if plan and plan_index < len(plan):
        step = plan[plan_index]
        state["retry_count"] = 0  # 进入新步骤，重试计数归零
        state["decision"] = {
            "action": step["action"],
            "args": step.get("args") or {},
            "assistant_message": "",
            "trace": {"intent": "plan_step", "why": step.get("purpose", "多步分解子任务")},
        }
        _append_trace(state, _trace_step(step_type="llm", name="plan_step",
            input={"plan_index": plan_index, "step": step},
            output={"action": step["action"]}))
        return state

    # 4) 强制动作（API 指定）
    forced_action = state.get("forced_action")
    if forced_action:
        state["decision"] = {
            "action": forced_action,
            "args": state.get("forced_args") or {},
            "assistant_message": "",
            "trace": {"intent": "forced", "why": "forced by API wrapper"},
        }
        return state

    # 6) 模糊查询上一条待办
    if _is_prev_todo_query(state):
        state["decision"] = {
            "action": "query_todos",
            "args": {"range_days": 7},
            "assistant_message": "",
            "trace": {"intent": "prev_todos", "why": "用户模糊短语查待办（如'上一条'/'上一个'），结合上下文推断"},
        }
        return state

    # ---- LLM 路由：集成分解 + 决策 ----
    user_msg = msg
    _push_progress(state, "正在分析意图...")

    try:
        available_topics = get_available_knowledge_topics()
    except Exception:
        available_topics = []

    dialogue = _load_dialogue_with_times(state.get("session_id", ""), limit=6, exclude_last_user=True)
    if not dialogue:
        dialogue = [
            {"role": d.get("role"), "content": d.get("content"), "ts": ""}
            for d in (state.get("recent_dialogue") or [])[-6:]
        ]

    session_id = state.get("session_id", "")
    db_inventory = _business_db_inventory_text()
    system = (
        "你是一个智能决策引擎。理解用户意图，决定使用哪个工具，以及是否需要拆解成多步执行。\n\n"
        "## 核心原则：先查库自己解决，查不到再问用户\n"
        "- 回答任何问题前，先评估：用户想知道的答案，是否可能已存在于业务库某张表（用户画像、待办、日程、事件、账户、账目、目标、历史对话摘要等）。\n"
        "- 若存在查询线索，优先拆成多步：先用 query_database 查相关表，再基于查到的结果作答（normal_chat / query_knowledge）。不要一见缺少参数就反问。\n"
        "- query_database 查业务表时，必须用输入中提供的 session_id 过滤（SQL 里加 WHERE 限定该用户的数据）。\n"
        "- 只有确认库里确实不存在该信息、且只有用户本人能提供时，才使用 clarify 反问。\n\n"
        "- 用户问自己的饮食/行为时，聊天用户原话和带时间的记录用于了解其经历，指南可另作评价依据；不要用指南代替个人记录，也不要把助手旧回答当作用户自述。\n\n"
        "## 需要拆解的场景\n"
        '- 用户确认/要求同时执行多个操作（如"都干""全做"）\n'
        "- 需要查询多个不同信息才能回答（天气+日程、日程+待办等）\n"
        "- 需要查信息→生成待办的多步流程\n"
        "- 问题答案可能已在库里，需要先 query_database 查表再回答\n"
        "- 缺少关键信息。但注意：先考虑该信息是否已在库中（如画像里的身高体重/城市/职业/目标），在库则直接使用，不得反问\n\n"
        "## 不需要拆解的场景\n"
        "- 一个工具就能完成的请求\n"
        "- 纯聊天的请求\n\n"
        "## 工具契约\n"
        "可用工具、参数 schema、副作用与确认要求见输入 tools；只选择其中列出的动作，禁止构造确认或其他内部动作。\n"
        "参数不能包含用户身份或权限；身份由服务端提供。不要猜金额、账户名或未提供的事实，缺少关键信息时先查库再澄清。\n"
        "待办日期为 YYYY-MM-DD，时间为 HH:MM；周期为 once/daily/weekly。每天/每周的持续范围需计算结束日期并设置 repeat_until。\n"
        "主动提醒与待办不同：用户明确说“到点提醒我/叫我”时用 create_reminder，"
        "必须给出具体时间和简短标题；只是安排某件事待办时用 propose_todo。"
        "缺少提醒时间时先 clarify，不要猜。\n"
        "创建草案不等于创建待办；必须等用户确认。已有草案的修改由服务端确认上下文处理，不要构造内部修改动作。\n\n"
        "同一消息的多条待办应放在同一份草案中统一展示并确认，不要逐条索取确认。"
        "可使用 propose_todo，text 保留用户完整请求，不填只覆盖其中一项的 title。\n"
        "## 纯闲聊判断\n"
        "如果用户只是打招呼、寒暄、说心情、纯聊天，没有任何查询/操作意图：\n"
        '- action 设为 "normal_chat"\n'
        '- mode 设为 "quick"\n\n'
        "## 过往任务恢复\n"
        '当用户消息明确提到之前讨论过的任务/话题（如"上次说的会议""之前那个安排""刚才那个体检"）时：\n'
        '- action 设为 "revive_topic"，args={topic: 用户提到的关键词或任务名}\n'
        "- mode 设为 \"normal\"，needs_plan=false\n"
        "- 只有用户主动提起过往任务时才这么做；用户没提的，normal_chat 即可，不要主动回顾。\n\n"
        "## 输出格式\n"
        "输出严格 JSON，不要 Markdown：\n"
        '{"action":"...","args":{...},"mode":"normal|quick","assistant_message":"","needs_plan":false}\n'
        '或 {"action":"...","args":{...},"mode":"normal","needs_plan":true,"steps":[{"action":"...","args":{...},"purpose":"..."}]}'
    )
    historical_summary = state.get("summary") or ""
    payload = {
        "user_message": user_msg,
        "interrupted_context": state.get("interrupted_context"),
        "session_id": session_id,
        "profile_context": state.get("profile_context", ""),
        "recent_dialogue": _format_dialogue_with_times(dialogue),
        "historical_summary": {
            "source": "compressed_conversation_history",
            "content": historical_summary[:6000],
            "truncated": len(historical_summary) > 6000,
            "current_state_verified": False,
        },
        "available_topics": available_topics or [],
        "past_tasks": load_task_index(session_id),
        "business_db_inventory": db_inventory,
        "tools": tool_catalog(),
    }
    system += (
        "\n历史摘要 historical_summary 仅用于找回话题和任务线索，可能过期或压缩失真。"
        "它不证明操作已提交，也不证明用户当前状态。涉及完成情况、金额、账户、待办状态时，"
        "先查询当前身份的业务记录；摘要截断或信息不足时查询或澄清，不要补造事实。"
    )
    if _repair_reason is not None:
        system += (
            f"\n上一响应未通过服务端结构校验（{_repair_reason}）。"
            "这次只依据原用户请求重新输出完整、严格的 JSON，遵守 tools 中的参数 schema。"
            "不要输出解释文字，不要猜测缺失事实；缺少事实时选择只读查询或 clarify。"
            "本次被拒绝的规划未执行任何工具，不要声称操作已经完成。"
        )
    from ..common.domain.model_errors import ModelOutputIncompleteError
    try:
        raw = chat_completion(
            [{"role": "system", "content": system},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}],
            temperature=0.0,
            runtime_context={"scenario": "decompose", "session_id": state.get("session_id")},
            json_mode=True,
            on_token=_make_on_token(state),
        )
    except ModelOutputIncompleteError as exc:
        state["tool_error"], state["answer"] = failure_result(
            exc, action="planner", effect="conversation", committed={})
        state["plan"] = []
        state["plan_index"] = 0
        state["decision"] = {"action": "normal_chat", "args": {}}
        _push_delta(state, state["answer"])
        return state
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    validation_reason = "json_syntax"
    try:
        data = json.loads(cleaned)
        validation_reason = "envelope"
        if not isinstance(data, dict) or type(data.get("needs_plan", False)) is not bool:
            raise ValueError("Invalid planner envelope")
        validation_reason = "mode"
        if data.get("mode", "normal") not in {"normal", "quick"}:
            raise ValueError("Invalid planner mode")
        validation_reason = "assistant_message"
        if not isinstance(data.get("assistant_message", ""), str):
            raise ValueError("Invalid planner message")
        state["mode"] = data.get("mode", "normal")
        if data.get("needs_plan"):
            validation_reason = "plan_size"
            steps = data.get("steps")
            if not isinstance(steps, list) or not 1 <= len(steps) <= 10:
                raise ValueError("Invalid plan size")
            # Validate the entire plan before the first step can commit effects.
            # Runtime checks still apply after revisions and checkpoint resumes.
            for step in steps:
                validation_reason = "plan_step"
                if not isinstance(step, dict):
                    raise ValueError("Invalid plan step")
                action = step.get("action")
                validation_reason = "action"
                if action not in TOOLS or not TOOLS[action].model_visible:
                    raise ValueError("Invalid plan action")
                validation_reason = "arguments"
                step["args"] = validate_tool_args(action, step.get("args", {}))
                validation_reason = "policy"
                from ..common.harness.interceptors import ToolPolicyInterceptor, SessionScopeInterceptor, Decision
                preflight = CallContext(kind="tool", name=f"preflight:{action}", session_id=session_id,
                                        payload={"action": action, "args": step["args"]})
                for policy in (ToolPolicyInterceptor(), SessionScopeInterceptor()):
                    if policy.before(preflight) == Decision.ABORT:
                        raise ValueError("Plan violates tool policy")
            state["plan"] = steps
            state["plan_index"] = 0
            # 设置当前步骤为第一个动作
            first = steps[0]
            state["decision"] = {
                "action": first["action"],
                "args": first.get("args") or {},
                "assistant_message": data.get("assistant_message", ""),
                "trace": {"intent": "plan_step", "why": first.get("purpose", "多步分解子任务")},
            }
            logger.info(
                "decompose plan steps=%d",
                len(steps),
            )
        else:
            action = data.get("action")
            validation_reason = "action"
            if not isinstance(action, str) or action not in TOOLS or not TOOLS[action].model_visible:
                raise ValueError("Invalid planner action")
            validation_reason = "arguments"
            arguments = validate_tool_args(action, data.get("args", {}))
            state["plan"] = []
            state["plan_index"] = 0
            state["decision"] = {
                "action": action,
                "args": arguments,
                "assistant_message": data.get("assistant_message", ""),
                "trace": {"intent": "llm_decide", "why": data.get("reason", "LLM 决策")},
            }
            logger.info(
                "decompose decide completed",
            )
    except Exception as exc:
        logger.warning("decompose failed error_type=%s", type(exc).__name__)
        if (_repair_reason is None and settings.planner_format_repair_enabled
                and validation_reason in {"json_syntax", "envelope", "mode", "assistant_message",
                                          "plan_size", "plan_step", "arguments"}):
            _append_trace(state, _trace_step(step_type="postprocess", name="planner_format_repair",
                                            output={"reason": validation_reason, "attempt": 1}))
            return _node_decompose(state, _repair_reason=validation_reason)
        from ..common.domain.model_errors import ModelOutputInvalidError
        state["tool_error"], state["answer"] = failure_result(
            ModelOutputInvalidError(), action="planner", effect="conversation", committed={})
        state["tool_error"]["validation_reason"] = validation_reason
        state["plan"] = []
        state["plan_index"] = 0
        state["mode"] = "normal"
        state["decision"] = {
            "action": "normal_chat",
            "args": {},
            "assistant_message": "",
            "trace": {"intent": "planner_failed", "why": "规划格式无效，停止执行"},
        }
        _push_delta(state, state["answer"])
    return state


def _is_prev_todo_query(state: ChatState) -> bool:
    msg = ((state.get("user_message") or "") + " " + (state.get("effective_user_message") or "")).strip().lower()
    if not any(k in msg for k in ["上一条", "上一步", "上一个", "前一个", "上一台", "1条", "上1"]):
        return False
    recent = state.get("recent_dialogue") or []
    for turn in reversed(recent[-6:]):
        role = turn.get("role", "")
        content = (turn.get("content") or "").lower()
        if role == "assistant" and any(k in content for k in ["待办", "事项", "安排", "日程", "todo", "您有"]):
            return True
    return False


def _utc_to_local(dt: datetime) -> datetime | None:
    """数据库中的 created_at 是 UTC（datetime.utcnow），转成本地时间。"""
    if dt is None:
        return None
    offset = datetime.now().astimezone().utcoffset()
    if offset is None:
        return dt
    return dt + offset


def _fmt_ts(dt: datetime | None) -> str:
    if dt is None:
        return ""
    local = _utc_to_local(dt)
    return local.strftime("%m-%d %H:%M") if local else ""


def _load_dialogue_with_times(session_id: str, limit: int = 50, exclude_last_user: bool = True) -> list[dict]:
    """从数据库加载最近 N 条对话消息（带时间戳），用于喂给 LLM。

    最后一条通常是"当前正在处理的这条用户消息"（由调用方单独拼接），默认排除。
    """
    with SessionLocal() as db:
        rows = (
            db.execute(
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
    rows.reverse()
    if exclude_last_user and rows and rows[-1].role == "user":
        rows = rows[:-1]
    out = []
    for r in rows:
        out.append({"role": r.role, "content": r.content, "ts": _fmt_ts(r.created_at)})
    return out


def _format_dialogue_with_times(dialogue: list[dict]) -> list[dict[str, str]]:
    """把带 ts 的对话列表转成带时间标签的 {role, content} 消息。"""
    messages: list[dict[str, str]] = []
    for turn in dialogue:
        content = turn.get("content") or ""
        ts = turn.get("ts") or ""
        if ts:
            content = f"[{ts}] {content}"
        messages.append({"role": turn.get("role") or "user", "content": content})
    return messages


def _build_normal_chat_answer(
    state: ChatState,
    decision: dict[str, Any],
    *,
    allow_assistant_message: bool = True,
    plan_context: str = "",
) -> tuple[str, bool]:
    session_id = state.get("session_id") or "default"
    assistant_message = (decision.get("assistant_message") or "").strip() if allow_assistant_message else ""
    if assistant_message:
        return assistant_message, True

    messages: list[dict[str, str]] = [{
        "role": "system",
        "content": (
            "你是一个中文生活助手。请在回答时严格区分实时查询结果与历史记录。\n"
            f"当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}。\n"
            "对话消息都带有 [时间] 标注：标注时间在近30分钟内的消息属于\"刚刚发生的对话\"（当前上下文），"
            "更早的属于\"以前的对话\"（背景记忆）。回答时优先依据最近对话与实时查询结果；"
            "以前的对话仅作背景参考，不要把其中的信息当作当前状态，也不要复述很久以前的无关内容。\n"
            "## 当前焦点规则\n"
            "- 默认只关注\"当前任务焦点\"（正在进行的任务段，或最近的闲聊）。\n"
            "- 本轮没有明确任务、用户也没有提到过去的事情时，只回答当前这一句；"
            "严禁把之前的事项、待办、事件逐个罗列出来。\n"
            "- 仅当用户本轮明确提起某个\"过往任务\"时，才去回答/回顾那个任务（此时相关任务记录已提供给你）。\n"
            "- 引用任何事件、待办、过往任务时，注意其时间标注与当前时间的差距，不要把过去的事项当成当前正在发生的事。\n"
            "- 涉及实时数据（天气/待办/日历/账目）时，优先基于实时查询结果回答，不要凭历史记忆编造。"
            "参考资料、指南、文件名中的‘个人日志’以及助手旧回答，都不能证明当前用户实际做过什么。"
            "描述个人经历需要明确的用户自述或带来源的记录；区分假设、否定、计划和已经发生的行为。"
        ),
    }]
    md_context = load_markdown_context(session_id=session_id)
    if md_context:
        messages.append({"role": "system", "content": f"助手备忘录与技能：\n{md_context}"})
    if plan_context:
        messages.append({"role": "system", "content": f"前面步骤查询到的信息（请基于这些信息回答）：\n{plan_context}"})

    context_parts = []
    if state.get("profile_context"):
        context_parts.append(f"## 用户画像\n{state['profile_context']}")
    if state.get("summary"):
        summary = state["summary"]
        context_parts.append(
            "## 对话摘要（历史记录，仅供了解用户背景，不代表当前状态）\n"
            "注意：摘要中的事项可能已过期，引用前请核对时间，不要直接当成当前安排。\n"
            "摘要是压缩记录，不能据此认定操作已经提交；实际完成情况应查询业务记录。\n"
            + summary)

    important_events = state.get("important_events") or []
    if important_events:
        ie_lines = []
        for ev in important_events:
            title = ev.get("title", "")
            t = ev.get("event_time", "")
            cat = ev.get("category", "")
            t_str = f"（{t[:10]}）" if t else ""
            ie_lines.append(f"  [{cat}] {title}{t_str}")
        context_parts.append("## 重大事件\n" + "\n".join(ie_lines))

    recent_events = state.get("recent_events") or []
    if recent_events:
        event_lines = []
        for ev in recent_events[:8]:
            title = ev.get("title", "")
            t = ev.get("event_time", "")
            cat = ev.get("category", "")
            if t:
                t_short = t[:10]
                event_lines.append(f"  [{cat}] {title}（{t_short}）")
            else:
                event_lines.append(f"  [{cat}] {title}")
        context_parts.append("## 近期生活事件\n" + "\n".join(event_lines))

    upcoming_todos = state.get("upcoming_todos") or []
    if upcoming_todos:
        todo_lines = []
        for td in upcoming_todos[:6]:
            title = td.get("title", "")
            due = td.get("due_at", "")
            if due:
                due_short = due[:10]
                todo_lines.append(f"  {title}（截止{due_short}）")
            else:
                todo_lines.append(f"  {title}")
        context_parts.append("## 待办事项\n" + "\n".join(todo_lines))

    goals = state.get("goals") or []
    if goals:
        goal_lines = []
        for gd in goals[:5]:
            line = f"  {gd['title']}"
            if gd.get("sub_goals"):
                subs = [s.get("title", "") for s in gd["sub_goals"][:3]]
                line += " → " + "、".join(subs)
            if gd.get("progress_pct", 0) > 0:
                line += f" ({gd['progress_pct']:.0f}%)"
            goal_lines.append(line)
        context_parts.append("## 活跃目标\n" + "\n".join(goal_lines))

    if context_parts:
        messages.append({"role": "system", "content": "## 用户长期记忆（背景资料，仅在直接相关时引用，不要主动罗列）\n\n" + "\n\n".join(context_parts)})

    session_id = state.get("session_id", "")
    focus_messages, episode_overview = build_focus_context(session_id)
    if episode_overview:
        messages.append({
            "role": "system",
            "content": (
                "## 过往任务（已结束，仅供参考。除非用户本轮明确提起其中某个任务，"
                "否则不要把它当成当前重点，更不要主动罗列）\n" + "\n".join(episode_overview)
            ),
        })
    if focus_messages:
        messages.extend(_format_dialogue_with_times(focus_messages))
    else:
        dialogue = _load_dialogue_with_times(session_id, limit=RECENT_DIALOGUE_LIMIT)
        if dialogue:
            messages.extend(_format_dialogue_with_times(dialogue))
    messages.append({"role": "user", "content": "[刚刚] " + (state.get("effective_user_message") or state["user_message"])})

    q = _progress_queues.get(session_id)

    def on_token(token: str):
        if q is not None:
            try:
                q.put_nowait({"type": "delta", "delta": token})
            except Exception:
                pass

    result = chat_completion(
        messages,
        on_token=on_token if q else None,
        runtime_context={"scenario": "normal_chat", "session_id": session_id},
    )
    return result, False


def _infer_transaction_date(message: str) -> str | None:
    now = datetime.now()
    for word, days in (("大前天", 3), ("前天", 2), ("昨天", 1), ("今天", 0)):
        if word in message:
            return (now - timedelta(days=days)).date().isoformat()
    match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", message)
    return match.group(0) if match else None


def _parse_due_value(raw: Any) -> datetime | None:
    """把 propose_todo 字段里的日期/时间串解析成 datetime；无法解析返回 None。"""
    if not raw:
        return None
    s = str(raw).strip().replace("T", " ")
    if not s:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        result = datetime.fromisoformat(raw)
        return result.astimezone().replace(tzinfo=None) if result.tzinfo is not None else result
    except (ValueError, TypeError):
        return None


def _coerce_repeat(value: Any) -> str | None:
    """把 LLM 给出的重复语义归一成 once/daily/weekly。"""
    if not value:
        return None
    s = str(value).strip().lower()
    if s in ("once", "daily", "weekly"):
        return s
    mapping = {"每天": "daily", "每日": "daily", "天天": "daily", "每周": "weekly"}
    return mapping.get(s)


def _infer_duration_days(text: str) -> int | None:
    """从用户原话识别"持续时长"（含当天的总天数）。

    例如"接下来一周"→7、"两周"→14、"未来三天"→3、"一个月"→30。
    识别不出（如"每天跑步"的\"每天\"）返回 None。仅用于兜底，已明确的 end_date/repeat_until 优先。
    """
    if not text:
        return None
    _CN_DIGIT = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    for pat, days in (
        (r"(一周|一星期|一个礼拜|一礼拜)", 7),
        (r"(两周|二周|两星期)", 14),
        (r"(一个月|一月)", 30),
    ):
        if re.search(pat, text):
            return days
    m = re.search(
        r"(?:接下来|未来|后面|往后)?\s*([0-9０-９]+|[一二两三四五六七八九十])\s*天",
        text,
    )
    if m:
        num = m.group(1)
        days = int(num) if num.isdigit() else _CN_DIGIT.get(num)
        if days:
            return days
    return None


def _build_proposal_item(args: dict, fallback_text: str = "") -> dict:
    """由 propose_todo 的 args 组装一份待办草案 item（合并模型，含周期字段）。"""
    title = (args.get("title") or "").strip()
    item: dict = {
        "title": title[:50] if title else ((fallback_text or "待办事项")[:50]),
    }

    due_date = (args.get("due_date") or args.get("date") or args.get("start_date") or "").strip() or None
    due_time = (args.get("due_time") or args.get("time") or args.get("start_time") or "").strip() or None

    due_val: str | None = None
    if due_date and due_time:
        due_val = f"{due_date} {due_time}"
    elif due_date:
        due_val = due_date
    elif due_time:
        try:
            hh, mm, *_ = (due_time.split(":", 2) + ["0"] * 2)
            candidate = datetime.now().replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
            if candidate <= datetime.now():
                candidate = candidate + timedelta(days=1)
            due_val = candidate.isoformat(sep=" ", timespec="seconds")
        except (ValueError, IndexError):
            due_val = None
    due_val = args.get("due_at") or due_val
    if due_val:
        item["due_at"] = due_val

    repeat = _coerce_repeat(args.get("repeat"))
    if repeat:
        item["repeat"] = repeat
    repeat_until = (args.get("repeat_until") or args.get("end_date") or "").strip() or None
    if not repeat_until and repeat in ("daily", "weekly"):
        days = _infer_duration_days(args.get("text") or args.get("title") or fallback_text)
        if days:
            base = _parse_due_value(
                (args.get("start_date") or args.get("due_date") or args.get("date") or "").strip() or None
            )
            if base is None:
                base = datetime.now()
            repeat_until = (base.date() + timedelta(days=days - 1)).isoformat()
    if repeat_until:
        item["repeat_until"] = repeat_until
    if args.get("description"):
        item["description"] = str(args["description"])[:200]
    if args.get("duration_min"):
        item["duration_min"] = args["duration_min"]
    return item


def _handle_interrupt_resume(state: ChatState, user_answer: str) -> ChatState:
    action = (state.get("decision") or {}).get("action", "")
    if action in ("propose_todo", "ask_user_confirm_proposal", "revise_proposal"):
        if detect_affirmation(user_answer):
            proposal = state.get("proposal") or {}
            items = proposal.get("items") or []
            if not items:
                raise ToolResultRejected("empty_proposal", "草案中没有可创建的待办，请重新生成草案。")
            if items:
                from ..domain.entity.chat_entity import TodoItem
                session_id = state.get("session_id", "")
                with SessionLocal() as db:
                    from ..service.idempotency import MISSING, begin_write, finish_write
                    key, cached = begin_write(db, session_id, "confirm_todos", items, state.get("proposal_id"))
                    if cached is MISSING:
                        for it in items:
                            raw_due = it.get("due_at") or it.get("due_date") or it.get("start_date")
                            due_at = _parse_due_value(raw_due)
                            repeat_until = _parse_due_value(it.get("repeat_until") or it.get("end_date"))
                            db.add(TodoItem(
                                session_id=session_id,
                                title=it.get("title", ""),
                                due_at=due_at,
                                repeat_rule=_coerce_repeat(it.get("repeat")),
                                repeat_until=repeat_until,
                                source="plan_proposal",
                            ))
                        finish_write(db, key, {"confirmed": True})
                        db.commit()
            state["proposal_confirmed"] = True
            state["proposal_id"] = None
            state["proposal"] = None
            state["answer"] = "好的，已添加到待办。"
            _push_delta(state, state["answer"])
            state["used_tool"] = "plan_gate_confirm"
        elif detect_rejection(user_answer):
            state["proposal_id"] = None
            state["proposal"] = None
            state["answer"] = "好的，已取消。"
            _push_delta(state, state["answer"])
            state["used_tool"] = "plan_gate_cancel"
        else:
            state["proposal_id"] = None
            state["proposal"] = None
            state["answer"] = "请回复'确认'或'取消'。"
            _push_delta(state, state["answer"])
            state["used_tool"] = "plan_gate_wait"
        _append_trace(
            state,
            _trace_step(
                step_type="tool",
                name="confirm_proposal",
                input={"user_answer": user_answer},
                output={"confirmed": state.get("proposal_confirmed", False)},
            ),
        )
        return state

    if action == "ask_user_confirm_balance":
        pending = state.get("pending_balance_update")
        if detect_affirmation(user_answer) and pending:
            try:
                from ..service.bookkeeping_service import bookkeeping_service
                result = bookkeeping_service.set_account_balance(
                    account_id=pending["id"], balance=pending["new_balance"], session_id=state["session_id"],
                    operation_key=pending.get("operation_key"),
                )
                state["used_tool"] = "ask_user_confirm_balance"
                state["answer"] = f"已更新账户「{result['name']}」余额为 {result['balance']:.2f}元。"
                _push_delta(state, state["answer"])
            except Exception as exc:
                raise ToolExecutionFailure(action, exc) from exc
        else:
            state["used_tool"] = "ask_user_confirm_balance"
            name = pending.get("name", "") if pending else ""
            current = pending.get("current_balance", 0) if pending else 0
            state["answer"] = f"已保留账户「{name}」当前余额 {current:.2f}元。"
            _push_delta(state, state["answer"])
        state["pending_balance_update"] = None
        return state

    state["answer"] = user_answer
    state["used_tool"] = "interrupt_resume"
    _push_delta(state, state["answer"])
    return state


def _run_tool_impl(state: ChatState) -> ChatState:
    # ---- 打断恢复：处理用户回答 ----
    interrupt_answer = state.get("interrupt_answer")
    if interrupt_answer is not None:
        state["interrupt_answer"] = None
        return _handle_interrupt_resume(state, interrupt_answer)

    decision = state.get("decision") or {"action": "normal_chat", "args": {}, "assistant_message": ""}
    action = decision.get("action", "normal_chat")
    args = decision.get("args") or {}
    logger.info(
        "run_tool dispatch started",
    )

    if action == "clarify":
        question = (decision.get("assistant_message") or "").strip()
        if not question:
            question = "请提供更多信息，我才能帮你处理。"
        _push_delta(state, question)
        state["interrupt_message"] = question
        state["used_tool"] = "clarify"
        state["plan"] = []
        state["plan_index"] = 0
        return state

    if action == "revive_topic":
        _push_progress(state, "正在找回过往任务记录...")
        topic = args.get("topic") or args.get("episode_id") or state.get("user_message") or ""
        result = revive_topic(state.get("session_id", ""), topic)
        state["used_tool"] = "revive_topic"
        state["plan"] = []
        state["plan_index"] = 0
        if not result:
            state["answer"] = "我没找到这个话题的以往记录，你能再说具体一点吗？"
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(step_type="tool", name="revive_topic", input={"topic": topic}, output={"found": False}))
            return state
        lines = [f"[{m.get('ts', '')}] {m.get('content', '')}" for m in result["messages"]]
        revived_text = f"## 已恢复的过往任务：{result['topic']}\n" + "\n".join(lines)
        if result.get("summary"):
            revived_text = f"## 已恢复的过往任务：{result['topic']}\n任务摘要：{result['summary']}\n\n对话记录：\n" + "\n".join(lines)
        state["answer"], _used = _build_normal_chat_answer(state, decision, plan_context=revived_text)
        _push_delta(state, state["answer"])
        _append_trace(
            state,
            _trace_step(
                step_type="tool",
                name="revive_topic",
                input={"topic": topic},
                output={"episode_id": result["episode_id"], "topic_found": result["topic"], "msgs": len(result["messages"])},
            ),
        )
        return state

    if action == "query_todos":
        _push_progress(state, "正在查询待办事项...")
        # 先尝试解析精确日期（如"后天/周三"）。
        # 能解析到单日就查单日；否则按 range_days 查区间。
        date_hint = normalize_date_hint(
            state["user_message"], session_id=state.get("session_id")
        )

        if date_hint:
            target = datetime.fromisoformat(date_hint).date()
            day_start = datetime.combine(target, datetime.min.time())
            items = _query_todos(start=day_start, end=day_start + timedelta(days=1), session_id=state["session_id"])
            query_input = {"target_date": date_hint}
        else:
            range_days = int(args.get("range_days", 7) or 7)
            now = datetime.now()
            items = _query_todos(start=now, end=now + timedelta(days=range_days), session_id=state["session_id"])
            query_input = {"range_days": range_days}

        state["used_tool"] = "query_todos"

        if not items:
            state["answer"] = "我查了一下，这个时间点没有已安排的待办。"
            _push_delta(state, state["answer"])
        else:
            # LLM 调用点：只负责“自然语言总结”，不改动数据库原始查询结果。
            prompt = (
        "你是生活助理。用户在询问他的安排。\n"
        "下面是从数据库查到的待办列表（真实数据），请用中文做简短总结。\n"
        "## 要求\n"
        "不要编造列表中没有的事项；如果时间为空就不要猜。"
            )
            state["answer"] = chat_completion(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
                ],
                temperature=0.2,
                runtime_context={
                    "scenario": "query_todos_summarize",
                    "session_id": state.get("session_id"),
                },
            )
            _append_trace(
                state,
                _trace_step(
                    step_type="llm",
                    name="schedule_summarize",
                    input={"items_count": len(items), **query_input},
                    output=state["answer"],
                ),
            )

        _append_trace(state, _trace_step(step_type="tool", name="query_todos", input=query_input, output=items))
        return state

    if action == "query_knowledge":
        _push_anim(state, "kb_search_start")
        _push_progress(state, "正在搜索知识库...")
        user_q = (state.get("user_message") or "").strip()
        router_q = (args.get("question") or "").strip()
        eff = (state.get("effective_user_message") or "").strip()
        # 检索只用「真实用户句」：规则/路由常把 effective_user_message（含画像前缀）塞进 question，会严重干扰 BM25/向量匹配。
        search_q = router_q if router_q and router_q != eff else user_q
        if not search_q:
            search_q = user_q
        top_k = int(args.get("top_k", 5) or 5)
        citations = search_chunks(search_q, top_k=top_k, session_id=state.get("session_id", ""))
        state["used_tool"] = "query_knowledge"
        state["citations"] = [
            {
                "path": c.path,
                "page": c.page,
                "snippet": c.snippet,
                "score": c.score,
                "relatedness": c.relatedness,
                "reason": c.reason,
                "source_type": c.source_type,
                "doc_topic": c.doc_topic,
                "chunk_id": getattr(c, "chunk_id", None),
                "section_title": getattr(c, "section_title", None),
                "section_path": getattr(c, "section_path", None),
                "evidence_role": "reference_material",
            }
            for c in citations
        ]

        if not citations:
            # RAG miss 回退：进入 normal_chat，而不是直接回答"找不到"。
            # query_knowledge miss 时，不能把 router 的"正在为您查询..."当成最终答案。
            # 此时需要真正走一遍 normal_chat 生成可回答内容。
            _push_anim(state, "think_resume")
            state["answer"], used_assistant = _build_normal_chat_answer(
                state,
                decision,
                allow_assistant_message=False,
            )
            state["used_tool"] = "normal_chat_fallback"
            _append_trace(
                state,
                _trace_step(
                    step_type="tool",
                    name="query_knowledge",
                    input={"question": search_q, "top_k": top_k},
                    output={"hits": 0, "fallback": "normal_chat"},
                ),
            )
            _append_trace(
                state,
                _trace_step(
                    step_type="llm",
                    name="normal_chat_fallback",
                    output={"used_assistant_message": used_assistant, "answer": state["answer"]},
                ),
            )
            return state

        _push_anim(state, "kb_found")
        _push_anim(state, "kb_think_start")
        from ..service.evidence_service import load_user_statements, needs_user_history
        operation = state.get("operation_id", "")
        message_id = operation.removeprefix("message:") if operation.startswith("message:") else ""
        user_statements = load_user_statements(
            state.get("session_id", ""), before_message_id=int(message_id) if message_id.isdigit() else None,
        ) if needs_user_history(user_q) else []
        tool_results = [{"action": step.get("action"), "result": str(step["result"])[:800]}
                        for step in (state.get("plan") or [])[:state.get("plan_index", 0)]
                        if step.get("action") in {"query_database", "query_todos", "query_accounts", "query_expenses", "query_calendar"}
                        and step.get("result")][-5:]
        state["answer"] = rag_answer(
            user_q,
            citations,
            profile_context=state.get("profile_context"),
            pre_advice=state.get("pre_advice"),
            on_token=_make_on_token(state),
            session_id=state.get("session_id"),
            user_statements=user_statements,
            tool_results=tool_results,
        )

        _append_trace(
            state,
            _trace_step(
                step_type="tool",
                name="query_knowledge",
                input={"question": search_q, "top_k": top_k},
                output={"hits": len(citations)},
            ),
        )
        return state

    if action == "query_weather":
        city_arg = (args.get("city") or args.get("location") or "").strip() if isinstance(args, dict) else ""
        _push_progress(state, f"正在查询{city_arg or '指定城市'}天气...")
        profile_ctx = state.get("profile_context") or ""
        query_input: dict[str, Any] = {"city": city_arg or None, "has_profile_city": bool(profile_ctx)}
        try:
            result = weather_service.query(city_arg, profile_context=profile_ctx)
            query_input["resolved_city"] = result.get("city")
            query_input["cached"] = bool(result.get("cached"))
            state["used_tool"] = "query_weather"

            forecast_dates = [d.get("date", "") for d in (result.get("forecast") or [])]
            user_question = state.get("user_message", "")
            prompt = (
                "你是生活助理。用户在询问天气。\n"
                f"用户的问题是：{user_question}\n"
                f"以下是该城市的天气数据，数据覆盖日期：{', '.join(forecast_dates) or '无预报数据'}。\n\n"
                "## 回复要求\n"
                "请用中文生成简短、自然的回复：\n"
                "- 先说实况（当前温度/天气/湿度/风）\n"
                "- 再提示未来几天的趋势与出行建议（带伞/穿衣）\n"
                "- 如果用户问的日期不在数据覆盖范围内，请明确说明该日期暂时无法预报。\n"
                "- 不要编造数据里没有的温度或天气现象；如果字段缺失就跳过。\n"
            )
            state["answer"] = chat_completion(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(result, ensure_ascii=False)},
                ],
                temperature=0.2,
                on_token=_make_on_token(state),
                runtime_context={
                    "scenario": "query_weather_summarize",
                    "session_id": state.get("session_id"),
                },
            )
            _append_trace(
                state,
                _trace_step(
                    step_type="llm",
                    name="weather_summarize",
                    input={"city": result.get("city"), "has_live": bool(result.get("live")), "forecast_days": len(result.get("forecast") or [])},
                    output=state["answer"],
                ),
            )
            _append_trace(state, _trace_step(step_type="tool", name="query_weather", input=query_input, output={"city": result.get("city"), "adcode": result.get("adcode"), "cached": bool(result.get("cached"))}))
        except WeatherServiceError as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "query_calendar":
        _push_progress(state, "正在查询日程安排...")
        now = datetime.now()
        max_days = 90

        start_date = (args.get("start_date") or "").strip() if isinstance(args, dict) else ""
        end_date = (args.get("end_date") or "").strip() if isinstance(args, dict) else ""

        try:
            if start_date and end_date:
                start_dt = datetime.fromisoformat(start_date)
                end_dt = datetime.fromisoformat(end_date) + timedelta(days=1)
            else:
                range_days = int(args.get("range_days", 7) or 7) if isinstance(args, dict) else 7
                range_days = min(max(1, range_days), max_days)
                start_dt = now.replace(hour=0, minute=0, second=0, microsecond=0)
                end_dt = start_dt + timedelta(days=range_days)
        except ValueError as exc:
            raise ToolExecutionFailure(action, exc) from exc

        start_iso = start_dt.isoformat()
        end_iso = end_dt.isoformat()
        query_input = {
            "start": start_dt.isoformat(),
            "end": end_dt.isoformat(),
        }

        try:
            events = CalendarService().list_events(start_iso, end_iso, session_id=state["session_id"])
            state["used_tool"] = "query_calendar"

            if not events:
                state["answer"] = "我查了一下日历，这段时间没有安排的事件。"
                _push_delta(state, state["answer"])
            else:
                prompt = (
                    "你是生活助理。用户在询问他的日程/会议/事件安排。下面是从本地日历查到的真实事件列表。\n"
                    "## 总结要求\n"
                    "请用中文做简短总结：\n"
                    "- 按时间顺序列出\n"
                    "- 不要编造列表中没有的事项\n"
                    "- 全天事件单独说明\n"
                    "- 给出 1 句时间冲突或出行提醒（如果明显有）"
                )
                state["answer"] = chat_completion(
                    [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps(events, ensure_ascii=False)},
                    ],
                    temperature=0.2,
                    on_token=_make_on_token(state),
                    runtime_context={"scenario": "calendar_summarize", "session_id": state.get("session_id", "")},
                )
            _append_trace(
                    state,
                    _trace_step(
                        step_type="llm",
                        name="calendar_summarize",
                        input={"events_count": len(events)},
                        output=state["answer"],
                    ),
                )
            _append_trace(state, _trace_step(step_type="tool", name="query_calendar", input=query_input, output={"events_count": len(events)}))
        except CalendarServiceError as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "create_reminder":
        _push_progress(state, "正在设置提醒...")
        try:
            from ..service.reminder_service import reminder_service

            item = _build_proposal_item(args, state.get("user_message", ""))
            raw_due = str(item.get("due_at") or "").strip()
            due_at = _parse_due_value(raw_due)
            if due_at is None or not re.search(r"[T:]", raw_due):
                raise ToolResultRejected(
                    "reminder_time_required",
                    "请告诉我具体的提醒时间（例如 08:30）。",
                )
            title_text = (args.get("title") or item.get("title") or state.get("user_message") or "").strip()
            if not title_text:
                raise ToolResultRejected("reminder_title_required", "请告诉我提醒的具体内容。")
            repeat = _coerce_repeat(args.get("repeat") or item.get("repeat")) or "once"
            repeat_until = _parse_due_value(args.get("repeat_until") or item.get("repeat_until"))
            result = reminder_service.create_reminder(
                session_id=state["session_id"],
                title=title_text,
                due_at=due_at,
                repeat_rule=repeat,
                repeat_until=repeat_until,
                note=args.get("note"),
                advance_minutes=args.get("advance_minutes") or 0,
                source="chat",
            )
            when = (result.get("next_occurrence_at") or result.get("due_at") or "").replace("T", " ")[:16]
            repeat_text = "" if result.get("repeat_rule") == "once" else f"，{result.get('repeat_label')}"
            advance_text = (
                f"，提前 {result['advance_minutes']} 分钟提醒"
                if result.get("advance_minutes") else ""
            )
            state["used_tool"] = "create_reminder"
            state["answer"] = (
                f"已设置提醒 #{result.get('id')}：{result['title']}"
                f"（{when}{repeat_text}{advance_text}）。到点后会在应用内通知你。"
            )
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(
                step_type="tool", name="create_reminder",
                input={"title": title_text, "due_at": raw_due, "repeat": repeat},
                output={"reminder_id": result.get("id"), "next_occurrence_at": result.get("next_occurrence_at")},
            ))
        except ToolResultRejected:
            raise
        except ValueError as exc:
            raise ToolResultRejected("reminder_invalid", str(exc)) from exc
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "query_reminders":
        _push_progress(state, "正在查询主动提醒...")
        try:
            from ..service.reminder_service import reminder_service
            limit = int(args.get("limit", 10) or 10)
            reminders = reminder_service.list_reminders(state["session_id"], limit=limit)
            state["used_tool"] = "query_reminders"
            if not reminders:
                state["answer"] = "你还没有设置主动提醒。可以说“每天 8 点提醒我吃药”来创建一条。"
            else:
                lines = [f"你有 {len(reminders)} 条主动提醒："]
                for item in reminders:
                    when = (item.get("next_occurrence_at") or item.get("due_at") or "时间未定").replace("T", " ")[:16]
                    repeat = "" if item.get("repeat_rule") == "once" else f"（{item.get('repeat_label')}）"
                    lines.append(f"  #{item.get('id')} {item.get('title', '')} — {when}{repeat}")
                state["answer"] = "\n".join(lines)
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(
                step_type="tool", name="query_reminders",
                input={"limit": limit}, output={"count": len(reminders)},
            ))
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "cancel_reminder":
        _push_progress(state, "正在取消提醒...")
        try:
            from ..service.reminder_service import reminder_service
            result = reminder_service.cancel_reminder(args.get("reminder_id"), state["session_id"])
            if result is None:
                raise ToolResultRejected("reminder_not_found", "没有找到这条提醒，可能已取消或已结束。")
            state["used_tool"] = "cancel_reminder"
            state["answer"] = f"已取消提醒：{result.get('title', '')}。"
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(
                step_type="tool", name="cancel_reminder",
                input={"reminder_id": args.get("reminder_id")}, output={"cancelled": True},
            ))
        except ToolResultRejected:
            raise
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action in ("ask_user_confirm_proposal", "propose_todo"):
        title = args.get("title")
        plan = state.get("plan") or []
        # A standalone request has an authoritative source: the user's words.
        # Router-generated text may accidentally invent extra tasks or facts.
        pending_text = (args.get("text") or state["user_message"]) if plan else state["user_message"]
        # A planner may emit one proposal step per task. Present all of those
        # drafts together so a single confirmation applies to the displayed batch.
        batch = (len(plan) > 1 and state.get("plan_index", 0) == 0
                 and all(step.get("action") == "propose_todo" for step in plan))
        if batch:
            proposal_id, proposal = propose_plan(state["user_message"], session_id=state.get("session_id"))
            proposal_payload = proposal.model_dump()
            state["plan"] = []
            state["plan_index"] = 0
        elif title and (plan or not re.search(r"[，,；;\n]|然后|以及|另外|并且", state["user_message"])):
            proposal_id = str(uuid4())
            proposal_payload = {"items": [_build_proposal_item(args, pending_text)]}
        else:
            proposal_id, proposal = propose_plan(
                state["user_message"] if title else pending_text, session_id=state.get("session_id")
            )
            proposal_payload = proposal.model_dump()

        if not proposal_payload.get("items"):
            raise ToolResultRejected("empty_proposal", "未生成可确认的待办，请补充具体事项。")

        state["proposal_id"] = proposal_id
        state["proposal"] = proposal_payload
        state["used_tool"] = "plan_proposal"
        items = proposal_payload.get("items") or []
        if len(items) > 1:
            lines = ["已生成以下待办草案，请确认是否全部加入："]
            for i, it in enumerate(items, 1):
                title = it.get("title", "")
                due = it.get("due_at", "")
                due_str = f"（{due[:10]}）" if due else ""
                lines.append(f"{i}. {title}{due_str}")
            confirm_text = "\n".join(lines)
        else:
            it = items[0] if items else {}
            extra = ""
            if it.get("repeat") and it.get("repeat_until"):
                at = it.get("due_at", "")
                if at:
                    extra = f"\n{it.get('title','')}（生效至{it.get('repeat_until','')[:10]}）"
                else:
                    extra = f"\n{it.get('title','')}（自 {datetime.now().strftime('%m月%d日')} 起，至{it.get('repeat_until','')[:10]}）"
            confirm_text = "已生成待办草案，请确认是否加入待办。" + extra

        _push_delta(state, confirm_text)
        _append_trace(
            state,
            _trace_step(
                step_type="tool",
                name="propose_todo",
                input={"text": pending_text},
                output={"proposal_id": proposal_id},
            ),
        )

        state["interrupt_message"] = confirm_text
        return state

    if action == "decompose_goal":
        text = args.get("text") or state["user_message"]
        _push_progress(state, "正在拆解目标...")
        try:
            from ..agent.memory.personal_memory import extract_goal
            from ..service.goal_service import goal_service
            session_id = state["session_id"]
            memory_owner_id = _resolve_memory_owner_id(session_id)
            extraction = extract_goal(
                user_message=text,
                recent_dialogue=state.get("recent_dialogue") or [],
                now_iso=datetime.now().isoformat(timespec="seconds"),
                session_id=session_id,
            )
            if extraction and extraction.items:
                saved = []
                for g in extraction.items:
                    goal_dict = goal_service.save_goal(
                        session_id=memory_owner_id,
                        title=g.title,
                        category=g.category,
                        target_date=g.target_date,
                        sub_goals=[s.model_dump() for s in g.sub_goals] if g.sub_goals else None,
                        milestones=[m.model_dump() for m in g.milestones] if g.milestones else None,
                        notes=g.notes,
                    )
                    saved.append(goal_dict)
                state["used_tool"] = "decompose_goal"
                summary = "已为你拆解了以下目标：\n"
                for gd in saved:
                    summary += f"\n• {gd['title']}"
                    if gd.get("sub_goals"):
                        for s in gd["sub_goals"][:5]:
                            summary += f"\n  - {s.get('title', '')}"
                state["answer"] = summary
                _push_delta(state, state["answer"])
            else:
                raise ToolResultRejected("goal_not_identified", "未识别出可保存的目标，请补充具体目标。")
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        _append_trace(state, _trace_step(step_type="tool", name="decompose_goal", input={"text": text},
            output={"answer": state.get("answer", "")}))
        return state

    if action == "revise_proposal":
        correction = args.get("correction") or state["user_message"]
        _push_progress(state, "正在根据修正重新生成...")
        try:
            proposal_id, proposal = propose_plan(
                correction, session_id=state.get("session_id")
            )
            proposal_payload = proposal.model_dump()
            items = proposal_payload.get("items") or []
            if items:
                state["proposal_id"] = proposal_id
                state["proposal"] = proposal_payload
                state["used_tool"] = "revise_proposal"
                confirm_text = "已根据你的修正重新生成待办草案：\n" + "\n".join(
                    f"  {i+1}. {it.get('title', '')}" + (f"（{it.get('due_at','')[:10]}）" if it.get('due_at') else "")
                    for i, it in enumerate(items)
                ) + "\n请确认是否加入待办。"
                _push_delta(state, confirm_text)

                state["interrupt_message"] = confirm_text
                return state
            else:
                raise ToolResultRejected("empty_proposal", "修改后没有可确认的待办，请补充修改要求。")
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        _append_trace(state, _trace_step(step_type="tool", name="revise_proposal",
            input={"correction": correction},
            output={"answer": state.get("answer", "")}))
        return state

    if action == "record_expense":
        _push_progress(state, "正在记录账目...")
        try:
            from ..service.bookkeeping_service import bookkeeping_service
            session_id = state["session_id"]
            amount = float(args.get("amount", 0) or 0)
            tx_type = (args.get("transaction_type") or "expense").strip().lower()
            if tx_type == "expense":
                amount = -abs(amount)
            else:
                amount = abs(amount)
            category = (args.get("category") or "").strip() or None
            desc = (args.get("description") or "").strip() or None
            acct_name = (args.get("account_name") or "").strip() or None

            result = bookkeeping_service.record_transaction(
                amount=amount,
                session_id=session_id,
                account_name=acct_name,
                category=category,
                description=desc,
                transaction_at=args.get("transaction_at") or _infer_transaction_date(state["user_message"]),
            )
            state["used_tool"] = "record_expense"
            type_label = "支出" if amount < 0 else "收入"
            answer_parts = [f"已记录{type_label}：{abs(amount):.2f}元"]
            if category:
                answer_parts.append(f"分类：{category}")
            if desc:
                answer_parts.append(f"用途：{desc}")
            if result.get("account_name"):
                answer_parts.append(f"账户：{result['account_name']}")
            state["answer"] = "，".join(answer_parts)
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(step_type="tool", name="record_expense",
                input={"amount": amount, "category": category, "description": desc, "account_name": acct_name},
                output=result))
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "query_expenses":
        _push_progress(state, "正在查询账目...")
        try:
            from ..service.bookkeeping_service import bookkeeping_service
            session_id = state["session_id"]
            start = (args.get("start_date") or "").strip() or None
            end = (args.get("end_date") or "").strip() or None
            category = (args.get("category") or "").strip() or None
            group_by = (args.get("group_by") or "category").strip()

            analysis = bookkeeping_service.analyze(
                session_id=session_id,
                start_date=start,
                end_date=end,
                group_by=group_by,
            )
            state["used_tool"] = "query_expenses"
            lines = [f"共 {analysis['transaction_count']} 笔交易"]
            lines.append(f"总支出：{analysis['total_expense']:.2f}元")
            lines.append(f"总收入：{analysis['total_income']:.2f}元")
            lines.append(f"结余：{analysis['net']:.2f}元")
            grouping = "by_account" if group_by == "account" else "by_category"
            label_key = "account_name" if group_by == "account" else "category"
            if analysis[grouping]:
                lines.append("\n按账户：" if group_by == "account" else "\n按分类：")
                for c in analysis[grouping]:
                    label = "支出" if c["total"] < 0 else "收入"
                    lines.append(f"  {c[label_key]}：{label}{abs(c['total']):.2f}元（{c['count']}笔）")
            state["answer"] = "\n".join(lines)
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(step_type="tool", name="query_expenses",
                input={"start_date": start, "end_date": end, "category": category, "group_by": group_by},
                output=analysis))
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "query_accounts":
        _push_progress(state, "正在查询账户余额...")
        try:
            from ..service.bookkeeping_service import bookkeeping_service
            session_id = state["session_id"]
            accounts = bookkeeping_service.list_accounts(session_id=session_id)
            state["used_tool"] = "query_accounts"
            if not accounts:
                state["answer"] = "你还没有创建任何账户。可以告诉我新建一个，比如'我的微信账户有500元'。"
            else:
                lines = ["你的账户余额如下："]
                total = 0.0
                for a in accounts:
                    lines.append(f"  {a['name']}：{a['balance']:.2f}元")
                    total += a["balance"]
                lines.append(f"合计：{total:.2f}元")
                state["answer"] = "\n".join(lines)
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(step_type="tool", name="query_accounts",
                input={}, output={"count": len(accounts)}))
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "create_account":
        _push_progress(state, "正在处理账户...")
        try:
            from ..service.bookkeeping_service import bookkeeping_service
            session_id = state["session_id"]
            name = (args.get("name") or "").strip()
            balance = float(args.get("balance", 0) or 0)
            if not name:
                state["used_tool"] = "create_account"
                state["answer"] = "请告诉我账户名称，比如'微信''支付宝'。"
                _push_delta(state, state["answer"])
                return state

            existing = bookkeeping_service.find_account(name=name, session_id=session_id)
            if existing is None:
                result = bookkeeping_service.add_account(name=name, balance=balance, session_id=session_id)
                state["used_tool"] = "create_account"
                state["answer"] = f"已创建账户「{result['name']}」，初始余额 {result['balance']:.2f}元。"
                _push_delta(state, state["answer"])
                _append_trace(state, _trace_step(step_type="tool", name="create_account",
                    input={"name": name, "balance": balance}, output=result))
                return state

            current_balance = existing["balance"]
            if abs(current_balance - balance) < 0.01:
                state["used_tool"] = "create_account"
                state["answer"] = f"账户「{name}」的余额已经是 {current_balance:.2f}元，无需更新。"
                _push_delta(state, state["answer"])
                _append_trace(state, _trace_step(step_type="tool", name="create_account",
                    input={"name": name, "balance": balance}, output={"existing": existing}))
                return state

            state["pending_balance_update"] = {
                "id": existing["id"], "name": name,
                "operation_key": str(uuid4()),
                "current_balance": current_balance, "new_balance": balance
            }
            state["used_tool"] = "ask_user_confirm_balance"
            state["decision"] = {"action": "ask_user_confirm_balance", "args": {}}
            state["answer"] = f"账户「{name}」当前余额是 {current_balance:.2f}元，确认更新为 {balance:.2f}元吗？（回复“确认”或“取消”）"
            state["interrupt_message"] = state["answer"]
            _push_delta(state, state["answer"])
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "ask_user_confirm_balance":
        _push_progress(state, "正在等待用户确认...")
        pending = state.get("pending_balance_update")
        if not pending:
            state["used_tool"] = "ask_user_confirm_balance"
            state["answer"] = "没有待确认的余额更新请求。"
            _push_delta(state, state["answer"])
            return state
        try:
            name = pending["name"]
            current = pending["current_balance"]
            new_bal = pending["new_balance"]
            confirm_text = f"你的「{name}」账户当前余额为 {current:.2f}元，你说有 {new_bal:.2f}元，是否要更新为 {new_bal:.2f}元？（回复'确认'或'取消'）"
            _push_delta(state, confirm_text)
            state["interrupt_message"] = confirm_text
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    if action == "query_database":
        _push_progress(state, "正在查询数据库...")
        try:
            from ..service.db_query_service import execute_read_query
            sql = (args.get("sql") or "").strip()
            max_rows = int(args.get("max_rows", 50) or 50)
            if not sql:
                state["used_tool"] = "query_database"
                state["answer"] = "请提供要执行的 SQL 语句。"
                _push_delta(state, state["answer"])
                return state
            result = execute_read_query(sql, max_rows=max_rows, session_id=state["session_id"])
            if result.get("error"):
                raise ToolExecutionFailure(action, RuntimeError("Read query failed"))
            lines = [f"数据库：{result['db']}，共 {result['row_count']} 条记录"]
            if result["columns"]:
                lines.append(" | ".join(str(c) for c in result["columns"]))
                lines.append("-" * 40)
            for r in result["rows"]:
                lines.append(" | ".join(str(v) if v is not None else "NULL" for v in r))
            if result.get("truncated"):
                lines.append(f"...（仅显示前 {max_rows} 条）")
            answer = "\n".join(lines)
            state["used_tool"] = "query_database"
            state["answer"] = answer
            _push_delta(state, state["answer"])
            _append_trace(state, _trace_step(step_type="tool", name="query_database",
                input={"sql": sql, "max_rows": max_rows}, output={"db": result["db"], "row_count": result["row_count"]}))
        except Exception as exc:
            raise ToolExecutionFailure(action, exc) from exc
        return state

    # normal_chat 分支：
    state["used_tool"] = None
    plan = state.get("plan") or []
    plan_context = ""
    if plan:
        parts = []
        for i, step in enumerate(plan):
            if step.get("result"):
                parts.append(f"【步骤{i+1}：{step.get('purpose', step['action'])}】\n{step['result']}")
        if parts:
            plan_context = "\n\n".join(parts)

    assistant_message = (decision.get("assistant_message") or "").strip()
    if assistant_message:
        state["answer"] = assistant_message
        _push_delta(state, state["answer"])
        used_assistant = True
    else:
        state["answer"], used_assistant = _build_normal_chat_answer(state, decision, plan_context=plan_context)

    _append_trace(state, _trace_step(step_type="tool", name="normal_chat", output={"used_assistant_message": used_assistant}))
    _append_trace(state, _trace_step(step_type="llm", name="normal_chat", output=state.get("answer") or ""))
    return state


def _invalidate_failed_proposal(state: ChatState, *, explicit=False) -> None:
    proposal_id = (state.get("proposal_id") if explicit else None) or state.get("superseded_proposal_id")
    if not explicit and not proposal_id:
        return
    state["tool_error"]["invalidated_proposal_id"] = proposal_id
    state["proposal_id"] = None
    state["proposal"] = None
    state["proposal_confirmed"] = False
    state["pending_balance_update"] = None
    state["answer"] += "本次草案或确认流程已结束，请先核对记录，需要时重新发起。"


def _node_run_tool(state: ChatState) -> ChatState:
    """工具执行入口：先过 harness 拦截链，再执行真实工具。

    预算超限时直接收口成本轮兜底回答，并置 ``turn_aborted`` 让下游节点跳过。
    """
    if state.get("turn_aborted") or state.get("tool_error"):
        return state

    session_id = state.get("session_id", "")
    decision = state.get("decision") or {}
    action = decision.get("action", "normal_chat")
    turn = get_turn_context(session_id)
    operation_receipts = {}
    confirmation_write = bool(state.get("interrupt_answer") and detect_affirmation(state["interrupt_answer"])) and action in {
        "propose_todo", "ask_user_confirm_proposal", "revise_proposal", "ask_user_confirm_balance"}
    call_ctx = CallContext(
        kind="tool",
        name=f"tool:{action}",
        session_id=session_id,
        turn=get_turn_context(session_id),
        payload={"action": action, "args": decision.get("args") if decision.get("args") is not None else {},
                 "internal_authorized": (
                     action == "ask_user_confirm_balance" and bool(state.get("pending_balance_update"))
                 ) or (
                     action == "revise_proposal" and bool(state.get("superseded_proposal_id") or state.get("proposal_id"))
                 )},
    )
    try:
        from ..service.idempotency import write_scope
        turn = get_turn_context(session_id)
        operation = state.get("operation_id") or (turn.turn_id if turn else str(uuid4()))
        def execute_validated():
            state["decision"] = {**decision, "args": call_ctx.payload["args"]}
            state["tool_error"] = None
            state["answer"] = ""
            result = _run_tool_impl(state)
            if not result.get("answer") and not result.get("interrupt_message"):
                raise ToolExecutionFailure(action, RuntimeError("Tool produced no usable output"))
            return result
        with write_scope(session_id, f"{operation}:{state.get('plan_index', 0)}:{action}") as scope:
            operation_receipts = scope.committed
            return tool_chain().invoke(call_ctx, execute_validated)
    except InvalidToolArguments as exc:
        state["used_tool"] = action
        state["tool_error"] = {"code": "invalid_tool_arguments", "action": action,
                               "issues": exc.issues, "retryable": False}
        state["answer"] = "这一步的参数不完整或格式不正确，尚未执行。请补充或检查：" + "、".join(
            issue["field"] for issue in exc.issues)
        # Keep prior step evidence, but route directly to finalize on rejection.
        state["retry_info"] = None
        if state.get("plan_index", 0) > 0:
            state["answer"] += "。前序已提交的操作仍然有效。"
        _invalidate_failed_proposal(state, explicit=confirmation_write)
        _push_delta(state, state["answer"])
        _append_trace(state, _trace_step(step_type="postprocess", name="tool_arguments_invalid", output=state["tool_error"]))
        return state
    except PolicyViolation as exc:
        logger.warning(
            "tool policy blocked action=%s session=%s reason=%s",
            action,
            session_id,
            exc.reason,
        )
        state["used_tool"] = action
        state["tool_error"] = {"code": "tool_policy_blocked", "action": action, "retryable": False}
        state["retry_info"] = None
        # 详细原因进 trace / 日志；主回答保持简洁，避免把内部表名、session 细节暴露给用户。
        state["answer"] = "出于安全考虑，这次操作没有执行。请换个更具体的说法再试一次。"
        _invalidate_failed_proposal(state, explicit=confirmation_write)
        _append_trace(
            state,
            _trace_step(
                step_type="postprocess",
                name="tool_policy_block",
                output={
                    "action": action,
                    "interceptor": exc.interceptor,
                    "reason": exc.reason,
                },
            ),
        )
        return state
    except TurnLimitExceeded as exc:
        logger.warning(
            "turn budget aborted tool=%s session=%s reason=%s", action, session_id, exc
        )
        state["answer"] = _TURN_LIMIT_FALLBACK
        state["turn_aborted"] = True
        state["used_tool"] = action
        _append_trace(
            state,
            _trace_step(
                step_type="postprocess",
                name="turn_budget_abort",
                output={"kind": "tool", "action": action, "reason": str(exc)},
            ),
        )
        return state
    except Exception as exc:
        spec = TOOLS.get(action)
        effect = "write" if confirmation_write else (spec.effect if spec else "conversation")
        state["tool_error"], state["answer"] = failure_result(
            exc, action=action, effect=effect, committed=operation_receipts,
            completed_steps=state.get("plan_index", 0), trace_id=turn.trace_id if turn else None, call_id=call_ctx.call_id)
        state["used_tool"] = action
        state["retry_info"] = None
        state["interrupt_message"] = None
        state["interrupt_answer"] = None
        state["citations"] = []
        _invalidate_failed_proposal(state, explicit=confirmation_write or bool(spec and spec.effect == "proposal"))
        logger.warning("tool_failed action=%s trace_id=%s code=%s error_type=%s", action,
                       state["tool_error"]["trace_id"], state["tool_error"]["code"], state["tool_error"]["error_type"])
        _push_delta(state, state["answer"])
        _append_trace(state, _trace_step(step_type="postprocess", name="tool_execution_failed", output=state["tool_error"]))
        return state

def _push_upcoming_todos(state: ChatState):
    """待办即将到期（1小时内）时推送通知。"""
    upcoming = state.get("upcoming_todos") or []
    now = datetime.now()
    threshold = now + timedelta(hours=1)
    imminent = [
        t for t in upcoming
        if t.get("due_at") and now <= datetime.fromisoformat(t["due_at"].replace("Z", "+00:00").split("+")[0]) <= threshold
    ]
    if not imminent:
        return
    try:
        from ..service.push_service import push_notification
        for todo in imminent[:3]:
            title = todo.get("title", "待办提醒")
            due = todo.get("due_at", "")[11:16] if todo.get("due_at") else ""
            push_notification(f"⏰ {title}", f"到期时间：{due}")
    except Exception as exc:
        logger.warning("push_service._push_upcoming_todos failed: %s", exc)


# 主动决策节点：基于近期事件/待办/画像，决定是否追加主动建议。
def _node_proactive_decision(state: ChatState) -> ChatState:
    if state.get("tool_error"):
        return state
    _push_progress(state, "正在分析是否需要主动建议...")
    recent_events = state.get("recent_events", [])
    upcoming_todos = state.get("upcoming_todos", [])
    profile_context = state.get("profile_context") or ""

    if not recent_events and not upcoming_todos:
        return state

    now_iso = datetime.now().isoformat(timespec="seconds")
    try:
        decision = decide_proactive_advice(
            user_message=state["user_message"],
            assistant_answer=state.get("answer", ""),
            recent_events=recent_events,
            upcoming_todos=upcoming_todos,
            profile_context=profile_context,
            goals=state.get("goals"),
            now_iso=now_iso,
            threshold=settings.proactive_advice_threshold,
            session_id=state["session_id"],
        )
    except Exception as exc:
        logger.warning("proactive advice decision LLM failed, skipping: %s", exc)
        decision = ProactiveAdviceDecision(score=0.0, should_add=False, advice=None, reasons=["LLM调用失败，跳过"])

    advice_added = False
    if decision.should_add and decision.advice:
        current_answer = state.get("answer", "")
        if decision.advice not in current_answer:
            state["answer"] = f"{current_answer}\n\n补充建议：{decision.advice}".strip()
            advice_added = True

    # 推送由独立调度器处理，聊天图中不推送（用户已在对话框看到）
    _append_trace(
        state,
        _trace_step(
            step_type="postprocess",
            name="proactive_advice_decision",
            output={
                "score": decision.score,
                "threshold": settings.proactive_advice_threshold,
                "added": advice_added,
                "reasons": decision.reasons,
                "events_used": len(recent_events),
                "upcoming_todos_total": len(upcoming_todos),
                "now_iso": now_iso,
                "event_window_start": state.get("event_window_start"),
                "event_window_end": state.get("event_window_end"),
            }
        )
    )

    logger.info(
        "proactive advice decision score=%.3f threshold=%.3f added=%s",
        decision.score,
        settings.proactive_advice_threshold,
        advice_added,
    )

    return state


_VERIFYABLE_ACTIONS = {"query_todos", "query_knowledge", "query_weather", "query_calendar", "normal_chat"}

_MAX_RETRIES = 2


def _node_verify(state: ChatState) -> ChatState:
    """审查单步工具执行结果，不通过时标记 retry。"""
    if state.get("turn_aborted") or state.get("tool_error"):
        return state
    if state.get("mode") == "quick":
        return state
    action = (state.get("decision") or {}).get("action", "")
    if action not in _VERIFYABLE_ACTIONS:
        return state

    answer = (state.get("answer") or "").strip()
    if not answer:
        return state

    # 空结果自动通过（查询工具返回"没有待办/日程/天气"是有效结果，无需验证）
    emptiness = {"没有", "暂无", "无待办", "未安排", "没有找到", "没有记录", "没有数据", "empty", "none"}
    if action in {"query_todos", "query_calendar"} and any(k in answer.lower() for k in emptiness):
        return state

    _push_progress(state, "正在审查执行结果...")
    user_msg = state.get("user_message", "")
    step_purpose = ""
    plan = state.get("plan") or []
    plan_index = state.get("plan_index", 0)
    if plan and plan_index < len(plan):
        step_purpose = plan[plan_index].get("purpose", action)

    system = (
        "你是执行质量审查员。判断工具执行结果是否满足用户需求。\n"
        "## 输出格式\n"
        "输出严格 JSON：\n"
        '{"passed": true|false, "issues": ["问题描述"], "fix_suggestion": "如何修复"}'
    )
    profile_ctx = state.get("profile_context") or ""
    payload = {
        "user_request": user_msg,
        "step_action": action,
        "step_purpose": step_purpose,
        "step_result": answer[:800],
        "user_profile": profile_ctx if profile_ctx else None,
        "rules": [
            "结果不能为空或仅含错误信息",
            "结果应该与用户请求和步骤目的相关",
            "不要对用户身份（实习生/正式员工/其他）做假设——只检查结果本身是否有效",
            "若 user_profile 提供的用户数据（身高/体重/年龄/目标/最近安排等）出现在结果中，属于允许的个性化，不算幻觉；"
            "只有 user_profile 中不存在的、且与工具结果无关的数据才可能是编造。",
        ],
    }
    try:
        text = chat_completion(
            [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            temperature=0.0,
            runtime_context={"scenario": "verify_step", "session_id": state["session_id"]},
            on_token=_make_on_token(state),
        ).strip()
        data = json.loads(text)
        passed = data.get("passed", True)
        if passed:
            logger.info("verify passed for %s session=%s", action, state["session_id"])
        else:
            issues = data.get("issues", [])
            suggestion = data.get("fix_suggestion", "")
            retry_count = state.get("retry_count", 0)
            state["retry_count"] = retry_count + 1
            if retry_count < _MAX_RETRIES:
                state["retry_info"] = {
                    "issues": issues,
                    "fix_suggestion": suggestion,
                    "step_index": plan_index,
                }
                logger.info(
                    "verify failed for %s (retry %d/%d): %s fix_suggestion=%s",
                    action, retry_count + 1, _MAX_RETRIES, issues, suggestion,
                )
            else:
                logger.warning("verify failed for %s after %d retries, skipping", action, _MAX_RETRIES)
                state["retry_info"] = None
    except Exception as exc:
        logger.info("verify check skipped for %s: %s", action, exc)
    return state


def _node_quality_gate(state: ChatState) -> ChatState:
    """最终回答质量审查：quick 模式跳过；HITL/计划确认等固定措辞轮次不再重写。"""
    if state.get("turn_aborted") or state.get("tool_error"):
        return state
    if state.get("mode") == "quick":
        return state
    used_tool = state.get("used_tool")
    if used_tool in {"plan_proposal", "plan_gate_confirm", "plan_gate_cancel", "plan_gate_wait", "interrupt_resume"}:
        return state
    _push_progress(state, "正在检查最终回答质量...")
    answer = (state.get("answer") or "").strip()
    if not answer:
        return state

    user_msg = state.get("user_message", "")
    system = (
        "你是回答质量评审员。检查最终回答是否完整、准确地回应了用户。\n"
        "注意：如果回答正确地说「没有找到事件」或类似结论，不要生成包含新信息的 fix。\n"
        "fix 只能基于 assistant_answer 已有的结论补充措辞，绝不能添加原文没有的事实。\n"
        "保留个人自述与参考资料的来源和时间差异；不能把指南、助手旧回答或待办改写成用户已经发生的行为。\n"
        "## 输出格式\n"
        "输出严格 JSON：\n"
        '{"passed": true|false, "missing": ["遗漏点"], "fix": "修正后的完整回答"}'
    )
    payload = {
        "user_request": user_msg,
        "assistant_answer": answer,
    }
    try:
        text = chat_completion(
            [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            temperature=0.0,
            runtime_context={"scenario": "quality_gate", "session_id": state["session_id"]},
            on_token=_make_on_token(state),
        ).strip()
        data = json.loads(text)
        passed = data.get("passed", True)
        if not passed:
            fix = data.get("fix", "").strip()
            if fix:
                state["answer"] = fix
                logger.info(
                    "quality gate fixed answer (was: %s..., now: %s...)",
                    answer[:60], fix[:120],
                )
            else:
                logger.info("quality gate rejected answer but empty fix, kept original")
        else:
            logger.info("quality gate passed for action=%s", used_tool)
    except Exception as exc:
        logger.info("quality gate skipped: %s", exc)
    return state


# 收口节点：保证每条路径都有 answer，并记录最终 used_tool / has_proposal。
def _node_finalize(state: ChatState) -> ChatState:
    _push_progress(state, "正在汇总最终回答...")
    # 多步计划：把各 step 结果汇总成一个连贯回答。
    plan = state.get("plan") or []
    completed_steps = [s for s in plan if s.get("result")]
    if not state.get("turn_aborted") and not state.get("tool_error") and len(completed_steps) >= 2:
        parts = []
        for i, step in enumerate(completed_steps):
            result = (step.get("result") or "").strip()
            if result:
                parts.append(f"【{step.get('purpose', f'步骤{i+1}')}】\n{result}")
        if parts:
            combined = "\n\n".join(parts)
            try:
                summary = chat_completion(
                    [
                        {"role": "system", "content": "你是生活助理。请把下面几个步骤的结果合并成一段连贯、自然的中文回复。\n## 要求\n按主次顺序排列信息，不要编造。保留用户自述与参考资料的来源和时间，不把指南建议、助手旧回答或待办当成已经发生的行为。输出纯文本。"},
                        {"role": "user", "content": combined},
                    ],
                    temperature=0.2,
                    on_token=_make_on_token(state),
                    runtime_context={
                        "scenario": "finalize_merge",
                        "session_id": state.get("session_id"),
                    },
                )
                state["answer"] = summary.strip()
            except Exception:
                state["answer"] = combined

    # 兜底，避免异常路径没有 answer
    if not state.get("answer"):
        state["answer"] = "抱歉，我刚刚没有处理好。你可以再说一次。"

    # 清理临时字段，防止跨轮次污染
    state["cycle_count"] = 0

    history = list(state.get("history") or [])
    if not history or history[-1].get("role") != "assistant" or history[-1].get("content") != state["answer"]:
        history.append({"role": "assistant", "content": state["answer"]})
    state["history"] = history
    state["recent_dialogue"] = history[-RECENT_DIALOGUE_LIMIT:]

    _append_trace(
        state,
        _trace_step(
            step_type="graph_node",
            name="finalize",
            output={"used_tool": state.get("used_tool"), "has_proposal": bool(state.get("proposal_id"))},
        ),
    )

    return state


# -----------------------------
# 图构建与执行
# -----------------------------

def _node_advance_plan(state: ChatState) -> ChatState:
    if state.get("turn_aborted") or state.get("tool_error"):
        return state
    plan = state.get("plan") or []
    plan_index = state.get("plan_index", 0)
    if plan and plan_index < len(plan):
        plan[plan_index]["result"] = state.get("answer", "") or ""
        plan[plan_index]["used_tool"] = state.get("used_tool")
        return {**state, "plan_index": plan_index + 1}
    return state


def _route_after_advance(state: ChatState) -> str:
    if state.get("turn_aborted") or state.get("tool_error"):
        return "finalize"
    if state.get("retry_info") and state.get("retry_count", 0) <= _MAX_RETRIES:
        return "decompose"
    plan = state.get("plan") or []
    plan_index = state.get("plan_index", 0)
    if plan and plan_index < len(plan):
        return "decompose"
    return "finalize"


# -----------------------------
# 通用打断节点：所有需要用户确认/反问的地方都用这一个节点
# 上游节点（run_tool / decompose）负责设 interrupt_message，本节点只负责 interrupt() 和存回答
# -----------------------------
def _node_interrupter(state: ChatState) -> ChatState:
    msg = state.get("interrupt_message")
    if not msg:
        return state

    action = (state.get("decision") or {}).get("action", "")
    _append_trace(
        state,
        _trace_step(
            step_type="tool",
            name=f"interrupt_{action}" if action else "interrupt",
            input={"question": msg},
        ),
    )

    user_answer = interrupt(msg)

    state["interrupt_answer"] = user_answer
    state["interrupt_message"] = None

    history = list(state.get("history") or [])
    history.append({"role": "assistant", "content": msg})
    state["history"] = history
    state["recent_dialogue"] = history[-RECENT_DIALOGUE_LIMIT:]

    _append_trace(
        state,
        _trace_step(
            step_type="tool",
            name=f"interrupt_{action}_resume" if action else "interrupt_resume",
            input={"answer": user_answer},
            output={"answer": user_answer},
        ),
    )
    return state


def _route_after_interrupt(state: ChatState) -> str:
    action = (state.get("decision") or {}).get("action", "")
    if action == "clarify":
        return "decompose"
    return "run_tool"


# 图连线：
# START -> load_context -> decompose -> run_tool -> [interrupt_message?] -> interrupter -> [clarify?] -> decompose | run_tool -> verify -> advance_plan -> [loop?] -> decompose | finalize -> quality_gate -> [proactive?] -> proactive_decision -> END
def _guarded_node(node):
    def run(state):
        ensure_turn_active()
        turn = get_turn_context(state.get("session_id"))
        if turn is not None:
            turn.last_node = node.__name__
        result = state
        try:
            result = node(state)
            ensure_turn_active()
            return result
        finally:
            turn = get_turn_context(state.get("session_id"))
            if turn is not None:
                turn.last_state = dict(result if isinstance(result, dict) else state)
    return run


def _cancellable_node(node):
    async def run(state):
        ensure_turn_active()
        worker = asyncio.create_task(asyncio.to_thread(_guarded_node(node), state))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            turn = get_turn_context(state.get("session_id"))
            if turn:
                turn.cancelled.set()
            # Wait until this sync node exits before the next queued turn starts.
            await asyncio.gather(worker, return_exceptions=True)
            raise
    return run


def build_chat_graph(
    *,
    checkpointer: Any | None = None,
):
    graph = StateGraph(ChatState)

    for name, node in (
        ("load_context", _node_load_context), ("decompose", _node_decompose),
        ("run_tool", _node_run_tool), ("verify", _node_verify),
        ("advance_plan", _node_advance_plan), ("finalize", _node_finalize),
        ("quality_gate", _node_quality_gate), ("proactive_decision", _node_proactive_decision),
        ("interrupter", _node_interrupter),
    ):
        graph.add_node(name, RunnableLambda(_guarded_node(node), afunc=_cancellable_node(node)))

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "decompose")
    graph.add_edge("decompose", "run_tool")
    graph.add_conditional_edges(
        "run_tool",
        lambda s: "interrupter" if s.get("interrupt_message") else "verify",
        {"interrupter": "interrupter", "verify": "verify"},
    )
    graph.add_conditional_edges(
        "interrupter",
        _route_after_interrupt,
        {"decompose": "decompose", "run_tool": "run_tool"},
    )
    graph.add_conditional_edges(
        "verify",
        lambda s: "advance_plan" if s.get("turn_aborted") or not s.get("retry_info") else "decompose",
        {"advance_plan": "advance_plan", "decompose": "decompose"},
    )
    graph.add_conditional_edges(
        "advance_plan",
        _route_after_advance,
        {"decompose": "decompose", "finalize": "finalize"},
    )
    
    # finalize → quality_gate → proactive_decision → END
    graph.add_edge("finalize", "quality_gate")
    graph.add_conditional_edges(
        "quality_gate",
        lambda s: "proactive_decision" if _should_check_proactive(s) else END,
        {
            "proactive_decision": "proactive_decision",
            END: END
        }
    )
    
    graph.add_edge("proactive_decision", END)

    return graph.compile(checkpointer=checkpointer)


def _build_checkpoint_context(values: dict) -> dict:
    history = list(values.get("history") or [])
    return {
        "history": history,
        "recent_dialogue": history[-16:],
        "summary": values.get("summary"),
        "proposal_id": values.get("proposal_id"),
        "proposal": values.get("proposal"),
        "proposal_confirmed": values.get("proposal_confirmed"),
        "pending_balance_update": values.get("pending_balance_update"),
        "pending_balance_update": values.get("pending_balance_update"),
        "interrupt_message": None,
        "interrupt_answer": None,
    }


def _build_initial_state(
    *,
    session_id: str,
    user_message: str,
    checkpoint_context: dict,
    profile_context: str | None = None,
    pre_steps: list[dict] | None = None,
    forced_action: str | None = None,
    forced_args: dict | None = None,
    recent_events: list[dict] | None = None,
    important_events: list[dict] | None = None,
    upcoming_todos: list[dict] | None = None,
    event_window_start: str | None = None,
    event_window_end: str | None = None,
    operation_id: str | None = None,
    interrupted_context: dict | None = None,
    superseded_proposal_id: str | None = None,
    request_key: str | None = None,
) -> ChatState:
    history = list(checkpoint_context.get("history") or [])
    history.append({"role": "user", "content": _resolve_relative_dates(user_message)})

    steps = [{"type": "input", "user_message": user_message, "session_id": session_id}]
    if pre_steps:
        steps.extend(pre_steps)

    return {
        "session_id": session_id,
        "operation_id": operation_id or str(uuid4()),
        "request_key": request_key,
        "interrupted_context": interrupted_context,
        "user_message": user_message,
        "history": history,
        "recent_dialogue": list(checkpoint_context.get("recent_dialogue") or history[-16:]),
        "summary": checkpoint_context.get("summary"),

        "proposal_id": checkpoint_context.get("proposal_id"),
        "superseded_proposal_id": superseded_proposal_id,
        "proposal": checkpoint_context.get("proposal"),
        "proposal_confirmed": False,
        "pending_balance_update": checkpoint_context.get("pending_balance_update"),
        "interrupt_message": None,
        "interrupt_answer": None,
        "profile_context": profile_context,
        "effective_user_message": _build_effective_message(user_message, profile_context),
        "trace": {
            "meta": {"graph": "chat_v2", "started_at": datetime.now().isoformat(timespec="seconds")},
            "steps": steps,
        },
        "used_tool": None,
        "tool_error": None,
        "citations": [],
        "forced_action": forced_action,
        "forced_args": forced_args or {},
        "plan": [],
        "plan_index": 0,
        "retry_info": None,
        "retry_count": 0,
        "cycle_count": 0,
        "turn_aborted": False,
        "mode": "normal",
        "recent_events": recent_events or [],
        "important_events": important_events or [],
        "important_events": important_events or [],
        "upcoming_todos": upcoming_todos or [],
        "event_window_start": event_window_start,
        "event_window_end": event_window_end,

    }


def load_chat_checkpoint_context(compiled_graph: Any, session_id: str) -> dict:
    values = getattr(compiled_graph.get_state({"configurable": {"thread_id": session_id}}), "values", None) or {}
    return _build_checkpoint_context(values) if isinstance(values, dict) else {}


async def aload_chat_checkpoint_context(compiled_graph: Any, session_id: str) -> dict:
    values = getattr((await compiled_graph.aget_state({"configurable": {"thread_id": session_id}})), "values", None) or {}
    return _build_checkpoint_context(values) if isinstance(values, dict) else {}


def _graph_config(session_id: str) -> dict:
    return {
        "configurable": {"thread_id": session_id},
        "recursion_limit": settings.chat_turn_recursion_limit,
    }


def _abort_from_exception(
    *,
    exc: BaseException,
    state: ChatState | None,
    session_id: str,
    user_message: str,
    turn: TurnContext | None = None,
) -> ChatState:
    """把预算/递归超限统一收口成兜底回答，保证前端一定能拿到 answer。"""
    reason = f"{type(exc).__name__}: {exc}"
    logger.warning("chat turn aborted session=%s reason=%s", session_id, reason)
    fallback = _build_turn_abort_state(
        session_id=session_id,
        user_message=user_message,
        reason=reason,
    )
    fallback["turn_aborted"] = True
    if turn is not None:
        fallback["trace"]["steps"][0]["output"].update(
            {
                "budget": turn.budget.snapshot(),
                "invocations": turn.records[-10:],
            }
        )
    state = (turn.last_state if turn is not None else None) or state
    if state:
        fallback["history"] = list(state.get("history") or [])
        fallback["recent_dialogue"] = list(state.get("recent_dialogue") or [])
        fallback["profile_context"] = state.get("profile_context")
        prior_steps = list((state.get("trace") or {}).get("steps") or [])
        fallback["trace"]["steps"] = prior_steps + fallback["trace"]["steps"]
    return fallback


def _finish_turn_result(state: ChatState, turn: TurnContext) -> ChatState:
    status = "success"
    if state.get("turn_aborted"):
        status = "budget_exceeded"
    elif state.get("tool_error"):
        status = "tool_failed" if state["tool_error"].get("kind") == "execution" else "tool_rejected"
    elif state.get("__interrupt__") or state.get("interrupt_message"):
        status = "waiting_for_input"
    turn.finish(status)
    trace = state.setdefault("trace", {"steps": []})
    trace["steps"] = [step for step in trace.get("steps", []) if step.get("name") != "harness_summary"]
    _append_trace(state, _trace_step(step_type="postprocess", name="harness_summary", output=turn.summary()))
    return state


def run_chat_graph(
    *,
    compiled_graph: Any,
    session_id: str,
    user_message: str,
    progress_queue: Any = None,
    **kwargs,
) -> ChatState:
    _set_progress_queue(session_id, progress_queue)
    state: ChatState | None = None
    try:
        with turn_context(session_id) as turn:
            try:
                ctx = load_chat_checkpoint_context(compiled_graph, session_id)
                state = _build_initial_state(session_id=session_id, user_message=user_message, checkpoint_context=ctx, **kwargs)
                result = compiled_graph.invoke(state, config=_graph_config(session_id))
            except (TurnLimitExceeded, GraphRecursionError) as exc:
                result = _abort_from_exception(
                    exc=exc,
                    state=state,
                    session_id=session_id,
                    user_message=user_message,
                    turn=turn,
                )
            return _finish_turn_result(result, turn)
    finally:
        _clear_progress_queue(session_id)


async def arun_chat_graph(
    *,
    compiled_graph: Any,
    session_id: str,
    user_message: str,
    progress_queue: Any = None,
    **kwargs,
) -> ChatState:
    _set_progress_queue(session_id, progress_queue)
    state: ChatState | None = None
    request_key = kwargs.get("request_key")
    try:
        with turn_context(session_id) as turn:
            turn.request_key = request_key
            turn.interrupted_context = kwargs.get("interrupted_context")
            if turn.interrupted_context:
                turn.interrupted_context = {**turn.interrupted_context, "current_user_message": user_message}
            try:
                timeout_scope = asyncio.timeout(turn.budget.remaining_seconds())
                async with timeout_scope:
                    config = _graph_config(session_id)
                    current_state = await compiled_graph.aget_state(config)
                    tasks = [task for task in (getattr(current_state, "tasks", []) or [])
                             if getattr(task, "interrupts", ())]
                    if tasks and (detect_affirmation(user_message) or detect_rejection(user_message)):
                        result = await compiled_graph.ainvoke(Command(resume=user_message), config=config)
                    else:
                        if tasks:
                            kwargs["superseded_proposal_id"] = (getattr(current_state, "values", None) or {}).get("proposal_id")
                            previous_proposal = (getattr(current_state, "values", None) or {}).get("proposal")
                            if previous_proposal and re.search(r"改|调整|换成|推迟|提前", user_message):
                                kwargs["forced_action"] = "revise_proposal"
                                kwargs["forced_args"] = {"correction": (
                                    "请按用户修改要求更新原有草案，保留未修改的事项：\n"
                                    + json.dumps(previous_proposal, ensure_ascii=False)
                                    + "\n用户修改：" + user_message
                                )}
                            await compiled_graph.aupdate_state(config, {
                                "interrupt_message": None, "interrupt_answer": None,
                                "proposal_id": None, "proposal": None,
                                "proposal_confirmed": False, "pending_balance_update": None,
                            }, as_node="proactive_decision")
                        ctx = await aload_chat_checkpoint_context(compiled_graph, session_id)
                        state = _build_initial_state(session_id=session_id, user_message=user_message, checkpoint_context=ctx, **kwargs)
                        result = await compiled_graph.ainvoke(state, config=config)
            except asyncio.CancelledError:
                from ..service.interruption_service import save_interruption
                save_interruption(SessionLocal, turn, turn.last_state or state or {},
                                  kwargs.get("operation_id"), user_message)
                raise
            except (TurnLimitExceeded, GraphRecursionError, TimeoutError) as exc:
                if isinstance(exc, TimeoutError) and not timeout_scope.expired():
                    raise
                result = _abort_from_exception(
                    exc=exc,
                    state=state,
                    session_id=session_id,
                    user_message=user_message,
                    turn=turn,
                )
            return _finish_turn_result(result, turn)
    finally:
        _clear_progress_queue(session_id)

