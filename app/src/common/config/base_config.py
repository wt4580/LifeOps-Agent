from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from pydantic import Field, model_validator

ROOT_DIR=Path(__file__).parent.parent
ENV_DIR=ROOT_DIR / "env"
env_file_name = ".env"
env_path=ENV_DIR / env_file_name


class Settings(BaseSettings):
    """全局配置对象。

    设计目标：
    - 所有可变参数统一由 `.env` 注入，代码中不硬编码环境差异。
    - 通过类型注解 + 默认值，降低配置错误概率。
    - 对“初次运行”的本地开发场景尽量给出可用默认值。
    """

    # -------------------------
    # LLM 基础配置（Qwen / DashScope）
    # -------------------------
    qwen_api_key: str = ""
    demo_mode: bool = False
    demo_seed: bool = False
    demo_username: str = "demo"
    demo_password: str = "lifeops-demo-2026"
    background_learning_enabled: bool = True
    post_graph_max_pending: int = Field(default=32, ge=1)
    scheduler_enabled: bool = True
    # 常驻调度：留空时使用操作系统本地时区；容器部署建议显式设置。
    scheduler_timezone: str = Field(default="", alias="SCHEDULER_TIMEZONE")
    # 主动提醒扫描间隔与停机补发窗口。
    reminder_poll_seconds: int = Field(default=60, ge=10, le=3600, alias="REMINDER_POLL_SECONDS")
    reminder_catch_up_minutes: int = Field(default=360, ge=0, le=10080, alias="REMINDER_CATCH_UP_MINUTES")
    reminder_max_pushes_per_tick: int = Field(default=5, ge=1, le=50, alias="REMINDER_MAX_PUSHES_PER_TICK")
    # 定时任务因休眠/重启错过触发后，允许 APScheduler 在多长时间内补跑一次。
    scheduler_misfire_grace_seconds: int = Field(
        default=3600, ge=0, le=86400, alias="SCHEDULER_MISFIRE_GRACE_SECONDS"
    )

    @model_validator(mode="after")
    def require_live_credentials(self):
        if not self.demo_mode and not self.qwen_api_key.strip():
            raise ValueError("Live mode requires QWEN_API_KEY; use DEMO_MODE=true for the offline demo")
        if self.demo_seed and not self.demo_mode:
            raise ValueError("DEMO_SEED may only be enabled in demo mode")
        return self
    qwen_model: str = "qwen-turbo"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # -------------------------
    # 数据库配置
    # -------------------------
    # 这里显式构造“基于项目目录的绝对路径”，避免从不同工作目录启动时产生多份 DB。
    database_url: str = f"sqlite:///{(Path(__file__).resolve().parent.parent.parent.parent / 'data' / 'lifeops.db').as_posix()}"
    # 知识库索引单独落到独立 SQLite，避免和业务表/检查点耦合。
    knowledge_database_url: str = Field(
        default=f"sqlite:///{(Path(__file__).resolve().parent.parent.parent.parent / 'data' / 'knowledge_base.db').as_posix()}",
        alias="KNOWLEDGE_DATABASE_URL",
    )
    # LangGraph checkpointer 的 SQLite 文件路径。
    checkpointer_db_path: str = Field(
        default=str((Path(__file__).resolve().parent.parent.parent.parent / 'data' / 'checkpointer.db').as_posix()),
        alias="CHECKPOINTER_DB_PATH",
    )

    # -------------------------
    # 文档与系统级配置
    # -------------------------
    docs_dir: str = r"E:\work\agent\docu"
    ingest_max_file_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    ingest_max_text_chars: int = Field(default=2_000_000, gt=0)
    ingest_max_pdf_pages: int = Field(default=500, gt=0)
    ingest_max_image_pixels: int = Field(default=4_000_000, gt=0)
    ingest_ocr_timeout_seconds: int = Field(default=60, gt=0)
    tesseract_cmd: str | None = None
    log_level: str = "INFO"

    # -------------------------
    # OCR 配置（用于 PNG 图片文字识别）
    # -------------------------
    # alias 的作用：让环境变量名保持大写风格（如 OCR_LANG），
    # 但在代码中仍使用 Python 风格字段名（ocr_lang）。
    ocr_lang: str = Field(default="chi_sim+eng", alias="OCR_LANG")
    ocr_psm: int = Field(default=6, alias="OCR_PSM")
    ocr_oem: int = Field(default=3, alias="OCR_OEM")
    ocr_debug: bool = Field(default=False, alias="OCR_DEBUG")

    # -------------------------
    # RAG 配置（检索后端与向量参数）
    # -------------------------
    # rag_backend:
    # - bm25: 仅走旧检索链路（最稳）
    # - langchain: 仅走向量检索链路
    # - hybrid: bm25 + 向量融合（推荐逐步灰度）
    rag_backend: str = Field(default="bm25", alias="RAG_BACKEND")
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    rag_max_concurrent_requests: int = Field(default=4, ge=1)
    rag_candidate_k: int = Field(default=24, alias="RAG_CANDIDATE_K")
    rag_vector_dir: str = Field(default="data/vector/faiss", alias="RAG_VECTOR_DIR")
    rag_embed_model: str = Field(default="BAAI/bge-small-zh-v1.5", alias="RAG_EMBED_MODEL")
    rag_rerank_model: str = Field(default="BAAI/bge-reranker-base", alias="RAG_RERANK_MODEL")
    # 可选：本地模型目录（例如 HuggingFace snapshots 的绝对路径）；配置后优先本地加载。
    rag_embed_model_local: str | None = Field(default=None, alias="RAG_EMBED_MODEL_LOCAL")
    rag_rerank_model_local: str | None = Field(default=None, alias="RAG_RERANK_MODEL_LOCAL")
    rag_use_rerank: bool = Field(default=True, alias="RAG_USE_RERANK")
    rag_chunk_size: int = Field(default=600, alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=120, alias="RAG_CHUNK_OVERLAP")
    rag_evidence_min_score: float = Field(default=0.02, alias="RAG_EVIDENCE_MIN_SCORE")
    # 相关度得分阈值（统一 0-100 尺度）：>= 强 为强相关；>= 弱 为弱相关；否则为低参考。
    rag_score_strong: float = Field(default=70, alias="RAG_SCORE_STRONG")
    rag_score_weak: float = Field(default=30, alias="RAG_SCORE_WEAK")
    rag_no_evidence_template: str = Field(
        default="当前证据不足以支持确定结论。我可以继续按关键词重检，或请你提供更具体的文件名/术语。",
        alias="RAG_NO_EVIDENCE_TEMPLATE",
    )

    # -------------------------
    # 语音识别（本地 Whisper）配置
    # -------------------------
    whisper_model: str = Field(default="small", alias="WHISPER_MODEL")
    whisper_device: str = Field(default="cpu", alias="WHISPER_DEVICE")
    whisper_compute_type: str = Field(default="int8", alias="WHISPER_COMPUTE_TYPE")
    whisper_language: str = Field(default="zh", alias="WHISPER_LANGUAGE")
    # 可选：本地模型目录绝对路径（配置后优先本地加载，跳过 HuggingFace 下载）
    whisper_model_local: str | None = Field(default=None, alias="WHISPER_MODEL_LOCAL")

    # -------------------------
    # 主动建议阈值配置
    # -------------------------
    proactive_advice_threshold: float = Field(default=0.62, alias="PROACTIVE_ADVICE_THRESHOLD")
    proactive_todo_hours: int = Field(default=72, alias="PROACTIVE_TODO_HOURS")
    # 按时间窗口读取个人事件，替代固定条数截断。
    proactive_event_window_hours: int = Field(default=168, alias="PROACTIVE_EVENT_WINDOW_HOURS")

    # -------------------------
    # 个人记忆范围配置
    # -------------------------
    # session: 仅当前会话可见；global: 跨会话共享（单用户推荐）
    personal_memory_scope: str = Field(default="global", alias="PERSONAL_MEMORY_SCOPE")
    # 当 scope=global 时，所有个人事件/画像写入这个 owner id
    personal_memory_global_id: str = Field(default="default_user", alias="PERSONAL_MEMORY_GLOBAL_ID")
    personal_memory_dir: str = str(Path(__file__).resolve().parent.parent.parent / "data")

    # -------------------------
    # 聊天留存策略
    # -------------------------
    # 当单 session 消息数超过上限时，触发"全量压缩→更新摘要→删除旧消息"。
    # 保留的条数应 >= graph_chat.RECENT_DIALOGUE_LIMIT（默认 50），
    # 确保 recent_dialogue 能覆盖所有未压缩的消息，避免盲区。
    chat_retention_limit: int = Field(default=300, alias="CHAT_RETENTION_LIMIT")
    # 压缩后希望保留的消息条数。
    chat_prune_target: int = Field(default=50, alias="CHAT_PRUNE_TARGET")

    # -------------------------
    # 高德天气配置
    # -------------------------
    # 从 https://console.amap.com/ 申请的 Web 服务 Key
    amap_weather_key: str = Field(default="", alias="AMAP_WEATHER_KEY")
    # 当用户未提供城市且 profile 中也没有 default_city 时使用的兜底城市
    default_weather_city: str = Field(default="", alias="DEFAULT_WEATHER_CITY")
    # 天气查询结果内存缓存秒数（节省免费额度）
    weather_cache_ttl_seconds: int = Field(default=300, alias="WEATHER_CACHE_TTL_SECONDS")

    # -------------------------
    # 主动推送配置
    # -------------------------
    # Server酱：https://sct.ftqq.com 申请 SendKey
    serverchan_key: str = Field(default="", alias="SERVERCHAN_KEY")
    # Pushover：https://pushover.net （备选推送渠道）
    pushover_user_key: str = Field(default="", alias="PUSHOVER_USER_KEY")
    pushover_api_token: str = Field(default="", alias="PUSHOVER_API_TOKEN")

    # -------------------------
    # 话题/任务焦点配置
    # -------------------------
    # 两次用户消息间隔超过该分钟数，视为切换到了新话题（自动结束上一个进行中的任务段）。
    topic_switch_gap_minutes: int = Field(default=15, alias="TOPIC_SWITCH_GAP_MINUTES")
    # 无进行中任务时，当前焦点保留最近的对话轮数（闲聊段短期窗口）。
    chatter_focus_turns: int = Field(default=6, alias="CHATTER_FOCUS_TURNS")

    # -------------------------
    # 定时推送计划
    # -------------------------
    # 晨间简报推送时间（HH:MM），空字符串表示不启用
    schedule_morning_briefing: str = Field(default="08:00", alias="SCHEDULE_MORNING_BRIEFING")
    # 晚间复盘推送时间（HH:MM），空字符串表示不启用
    schedule_daily_review: str = Field(default="21:00", alias="SCHEDULE_DAILY_REVIEW")

    # -------------------------
    # Harness 单轮预算（每次 HTTP 请求一份，HITL 恢复后重新计时）
    # -------------------------
    # 墙钟上限：超过后不再发起新的 LLM/工具调用，直接收口成兜底回答。
    chat_turn_deadline_seconds: float = Field(default=120.0, gt=0, alias="CHAT_TURN_DEADLINE_SECONDS")
    chat_max_inflight_jobs: int = Field(default=32, ge=1)
    chat_max_session_jobs: int = Field(default=8, ge=1)
    chat_shutdown_grace_seconds: float = Field(default=15.0, ge=0)
    ops_metrics_token: str = ""
    # 单轮最多 LLM 调用次数（含 decompose / 工具内 LLM / verify / quality_gate）。
    chat_turn_max_llm_calls: int = Field(default=20, ge=0, alias="CHAT_TURN_MAX_LLM_CALLS")
    # 单轮最多工具执行次数。
    chat_turn_max_tool_calls: int = Field(default=25, ge=0, alias="CHAT_TURN_MAX_TOOL_CALLS")
    # LangGraph 超级步上限，作为预算之外的 runtime 级兜底。
    chat_turn_recursion_limit: int = Field(default=40, ge=1, alias="CHAT_TURN_RECURSION_LIMIT")
    chat_turn_max_tokens: int = Field(default=120000, ge=1)
    llm_max_output_tokens: int = Field(default=4096, ge=1)
    llm_stream_include_usage: bool = False
    llm_enable_thinking: bool | None = None
    llm_json_mode_enabled: bool = False
    planner_format_repair_enabled: bool = True
    background_max_llm_calls: int = Field(default=8, ge=0)
    background_deadline_seconds: float = Field(default=90.0, gt=0)
    background_max_tokens: int = Field(default=40000, ge=1)
    harness_trace_dir: str = str(Path(__file__).resolve().parent.parent.parent.parent / "data" / "harness")

    model_config = SettingsConfigDict(
        env_file=str(env_path),
        env_file_encoding="utf-8",
        extra="ignore",
    )


# 单例配置对象：其他模块直接 `from .settings import settings` 使用。
settings = Settings()
