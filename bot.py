"""Pipecat voice agent for appointment booking (Stage 1 WebRTC, Stage 2 Phone, Stage 3 Hardened)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
import html
import json
import os
import statistics
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field, ValidationError, field_validator

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    EndWorkerFrame,
    ErrorFrame,
    Frame,
    FunctionCallResultProperties,
    LLMRunFrame,
    TTSSpeakFrame,
    TranscriptionFrame,
)
from pipecat.observers.error_observer import ErrorEvent, ErrorObserver
from pipecat.observers.service_metrics_observer import (
    ServiceLatencyRecord,
    ServiceMetricsObserver,
    ServiceUsageRecord,
)
from pipecat.observers.user_bot_latency_observer import LatencyBreakdown, UserBotLatencyObserver
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.service_switcher import ServiceSwitcherStrategyFailover
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments, WebSocketRunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.errors import ErrorCategory

from tools.booking import (
    book_appointment,
    cancel_appointment,
    check_slots,
    list_bookings,
    list_callbacks,
    lookup_appointment,
    request_human_handoff,
    reschedule_appointment,
)

load_dotenv(override=True)

PROMPT_PATH = Path("prompts/booking.md")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from config.yaml (or CONFIG_FILE env override)."""
    path = Path(config_path or os.getenv("CONFIG_FILE", "config.yaml"))
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _setting(env_name: str, section: str, key: str, default: Any = None) -> Any:
    """Return non-empty env override first, else config.yaml value, else default."""
    raw_env = os.getenv(env_name)
    if raw_env is not None and raw_env.strip() != "":
        return raw_env.strip()
    val = load_config().get(section, {}).get(key)
    return default if val is None else val


def _require_env(name: str, provider: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required when using provider '{provider}'.")
    return value


def _optional_language(env_name: str, section: str = "stt", key: str = "language", default: str = "") -> Language | None:
    raw = str(_setting(env_name, section, key, default) or "").strip().lower()
    if not raw or raw == "auto":
        return None
    return Language(raw)


def _resolve_whisper_compute_type() -> str:
    explicit = str(_setting("WHISPER_COMPUTE_TYPE", "stt", "whisper_compute_type", "")).strip()
    if explicit:
        return explicit
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() == 0:
            return "int8"
    except Exception:
        pass
    return "default"


def _ollama_base_url() -> str:
    return str(_setting("OLLAMA_BASE_URL", "llm", "ollama_base_url", "http://127.0.0.1:11434/v1")).strip()


def check_ollama_ready(base_url: str | None = None, model: str | None = None) -> tuple[bool, str]:
    """Check whether Ollama is reachable and has the configured model pulled."""
    url = (base_url or _ollama_base_url()).rstrip("/")
    tags_url = (url[:-3] if url.endswith("/v1") else url) + "/api/tags"
    target_model = model or _resolve_ollama_model()
    try:
        with urllib.request.urlopen(tags_url, timeout=0.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return (
            False,
            f"Ollama is unreachable at {tags_url} ({exc}). Start Ollama ('ollama serve') "
            "or set LLM_PROVIDER=groq / gemini in .env.",
        )

    models = {m.get("name", "") for m in data.get("models", [])}
    if target_model not in models and f"{target_model}:latest" not in models:
        return (
            False,
            f"Ollama is running at {tags_url}, but model '{target_model}' is not installed. "
            f"Run: ollama pull {target_model}",
        )
    return True, f"Ollama ready ({target_model})"


def check_groq_ready(api_key: str | None = None, model: str | None = None) -> tuple[bool, str]:
    """Check whether GROQ_API_KEY looks valid and works against Groq's /models endpoint."""
    key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        return False, "GROQ_API_KEY is empty in .env."
    if not key.startswith("gsk_") or len(key) < 20:
        return (
            False,
            f"GROQ_API_KEY in .env looks incomplete ('{key[:6]}...'). Paste your full 'gsk_...' key and save .env.",
        )

    target_model = model or _resolve_groq_model()
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {key}", "User-Agent": "pipecat-booking-agent"},
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return False, f"Groq API rejected GROQ_API_KEY (HTTP {exc.code}). Check your key in .env."
    except Exception as exc:
        return False, f"Could not reach Groq API ({exc})."

    available = {m.get("id", "") for m in data.get("data", [])}
    active_llm = str(_setting("LLM_PROVIDER", "llm", "provider", "ollama")).strip().lower()
    if active_llm == "groq" and available and target_model not in available:
        return (
            False,
            f"Groq model '{target_model}' is not available on your account. Try model: openai/gpt-oss-20b.",
        )
    return True, f"Groq ready ({target_model})"


def check_sarvam_ready(api_key: str | None = None) -> tuple[bool, str]:
    """Check whether SARVAM_API_KEY is configured when Sarvam STT/TTS is selected."""
    key = (api_key if api_key is not None else os.getenv("SARVAM_API_KEY", "")).strip()
    if not key:
        return False, "SARVAM_API_KEY is empty in .env. Paste your Sarvam key from dashboard.sarvam.ai."
    return True, f"Sarvam key configured ({_setting('SARVAM_STT_MODEL', 'stt', 'sarvam_model', 'saaras:v4')})"


def _tinyasr_model_dir(model_dir: str | Path | None = None) -> Path:
    raw = str(model_dir or _setting("TINYASR_MODEL_DIR", "stt", "tinyasr_model_dir", "models/tinyasr")).strip()
    return Path(raw or "models/tinyasr")


def _tinyasr_language_code(language: Language | str | None) -> str | None:
    if language is None:
        return None
    if isinstance(language, Language):
        return resolve_language(language, {Language.EN: "en", Language.HI: "hi", Language.GU: "gu"}, use_base_code=True)
    raw = str(language).strip().lower()
    if not raw or raw == "auto":
        return None
    return raw.split("-")[0]


def check_tinyasr_ready(model_dir: str | Path | None = None, language: str | None = None) -> tuple[bool, str]:
    """Check whether tinyasr-kit is installed and whether its local model is cached."""
    try:
        from tinyasr_kit.downloads import default_model_dir
        from tinyasr_kit.models import LANGUAGE_ID_FILE, MODEL_FILES, VAD_FILE, _MANIFEST
    except Exception as exc:
        return False, f"tinyasr-kit is not installed ({exc}). Run: pip install tinyasr-kit"

    target_dir = _tinyasr_model_dir(model_dir) if (model_dir or load_config().get("stt", {}).get("tinyasr_model_dir") or os.getenv("TINYASR_MODEL_DIR")) else default_model_dir()
    lang_code = _tinyasr_language_code(language if language is not None else _optional_language("STT_LANGUAGE", "stt", "language"))
    rev_dir = target_dir / _MANIFEST["revision"][:12]
    needed = [VAD_FILE, MODEL_FILES[lang_code]] if (lang_code and lang_code in MODEL_FILES) else [VAD_FILE, LANGUAGE_ID_FILE]
    missing = [name for name in needed if not (rev_dir / name).exists()]
    if missing:
        return False, f"TinyASR cache missing {', '.join(missing)} in {rev_dir}; first call will download it."
    return True, f"TinyASR ready ({lang_code or 'auto'}, cached in {rev_dir})"


class TinyASRSTTService(SegmentedSTTService):
    """Local offline TinyASR speech-to-text service backed by tinyasr-kit (Rust/CTypes)."""

    Settings = STTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        threads: int | None = None,
        beam_size: int = 4,
        keywords: list[str] | None = None,
        language: Language | None = Language.EN,
        settings: Settings | None = None,
        **kwargs,
    ):
        default_settings = self.Settings(model="tinyasr", language=language)
        if settings is not None:
            default_settings.apply_update(settings)
        super().__init__(trailing_silence_secs=0.75, settings=default_settings, **kwargs)

        from tinyasr_kit import Transcriber
        from tinyasr_kit.models import MODEL_FILES

        self._model_dir = _tinyasr_model_dir(model_dir)
        self._beam_size = max(1, int(beam_size))
        self._keywords = tuple(str(k).strip() for k in (keywords or []) if str(k).strip())

        lang_code = self._settings.language if isinstance(self._settings.language, str) else None
        self._transcriber = Transcriber(
            languages=[lang_code] if lang_code else None,
            threads=threads,
            paragraphs=False,
            model_dir=self._model_dir,
        )
        # Pre-warm model handle on startup so the first user turn has zero load delay.
        if lang_code and lang_code in MODEL_FILES:
            self._transcriber._recognizer(MODEL_FILES[lang_code])
        else:
            self._transcriber._load_identifier()

    @property
    def wants_wav_segments(self) -> bool:
        return False

    @property
    def segment_sample_rate(self) -> int:
        return 16000

    def can_generate_metrics(self) -> bool:
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        return _tinyasr_language_code(language)

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        pass

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        usable = len(audio) - (len(audio) % 2)
        if usable <= 0:
            return

        await self.start_processing_metrics()
        # Pad 0.5s leading + 0.25s trailing silence so TinyASR's internal VAD catches short 1-word replies.
        samples = np.frombuffer(audio[:usable], dtype=np.int16)
        padded = np.pad(samples, (8000, 4000))
        configured_lang = self._settings.language if isinstance(self._settings.language, str) else None

        def _transcribe():
            return self._transcriber.transcribe(
                padded,
                language=configured_lang,
                beam_size=self._beam_size,
                keywords=self._keywords,
            )

        try:
            result = await asyncio.to_thread(_transcribe)
            text = (result.text or "").strip()
            raw_lang = configured_lang or getattr(result, "language", None)
            out_lang: Language | None = None
            if raw_lang:
                try:
                    out_lang = Language(raw_lang)
                except ValueError:
                    out_lang = None
        except Exception as exc:
            await self.stop_processing_metrics()
            yield ErrorFrame(error=f"TinyASR STT failed: {exc}", exception=exc)
            return

        await self.stop_processing_metrics()
        if text:
            await self._handle_transcription(text, True, out_lang)
            logger.debug(f"Transcription: [{text}]")
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), out_lang)


def _resolve_ollama_model() -> str:
    explicit = os.getenv("OLLAMA_MODEL", "").strip()
    if explicit:
        return explicit
    cfg_val = load_config().get("llm", {}).get("ollama_model")
    if cfg_val and not os.getenv("LLM_MODEL", "").strip():
        return str(cfg_val).strip()
    return str(_setting("LLM_MODEL", "llm", "model", "qwen2.5:7b")).strip() or "qwen2.5:7b"


def _resolve_groq_model() -> str:
    raw = (
        os.getenv("GROQ_MODEL", "").strip()
        or os.getenv("LLM_MODEL", "").strip()
        or str(load_config().get("llm", {}).get("model") or "").strip()
    )
    if not raw:
        return "openai/gpt-oss-20b"
    lowered = raw.lower()
    if lowered == "qwen3.8:27b":
        return "qwen/qwen3.8-27b"
    # Ignore Ollama-style tagged defaults (e.g. qwen2.5:7b) when switching to Groq.
    if ":" in lowered:
        return "openai/gpt-oss-20b"
    return lowered if lowered.startswith(("openai/", "qwen/")) else raw


def _resolve_groq_reasoning_effort(model: str) -> str | None:
    lowered = model.lower()
    if "gpt-oss" in lowered or "qwen3.8" in lowered:
        return str(_setting("GROQ_REASONING_EFFORT", "llm", "groq_reasoning_effort", "low")).strip()
    if "qwen3" in lowered:
        return "none"
    return None


def _resolve_gemini_model() -> str | None:
    explicit = str(_setting("GEMINI_MODEL", "llm", "gemini_model", "")).strip()
    if explicit:
        return explicit
    llm_model = str(_setting("LLM_MODEL", "llm", "model", "")).strip()
    return llm_model if llm_model.startswith("gemini") else None


def _storage_paths(
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> tuple[str, str]:
    slots = str(slots_file or _setting("SLOTS_FILE", "app", "slots_file", "data/slots.json"))
    bookings = str(bookings_file or _setting("BOOKINGS_FILE", "app", "bookings_file", "data/bookings.db"))
    return slots, bookings


def get_clinic_info(topic: str = "") -> dict[str, Any]:
    """Return configured clinic hours, address, doctors, fees, or services."""
    raw = load_config().get("clinic_info", {})
    info = {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    q = topic.strip().lower()
    if not q or not info:
        return {"clinic_info": info}
    matched = {
        k: v
        for k, v in info.items()
        if q in k.lower() or any(word in k.lower() for word in q.split())
    }
    return {"clinic_info": matched or info}


def load_system_prompt(
    prompt_path: Path | None = None,
    today: date | None = None,
    caller_phone: str = "",
) -> str:
    """Load booking system prompt, current date, and returning-caller context."""
    resolved_path = prompt_path or Path(str(_setting("PROMPT_FILE", "app", "prompt_file", PROMPT_PATH)))
    business_name = str(_setting("BUSINESS_NAME", "app", "business_name", "Sahana Clinic")).strip() or "Sahana Clinic"
    template = resolved_path.read_text(encoding="utf-8")
    current_day = today or date.today()
    lines = [
        template.format(business_name=business_name).rstrip(),
        f"Today's date is {current_day.isoformat()} ({current_day.strftime('%A')}).",
    ]
    clinic_info = get_clinic_info().get("clinic_info", {})
    if clinic_info:
        lines.append("Clinic info (answer briefly only when asked):")
        for key, value in clinic_info.items():
            lines.append(f"- {key.replace('_', ' ').capitalize()}: {value}")
    clean_phone = caller_phone.strip()
    if clean_phone:
        lines.append(f"Caller phone number: {clean_phone}.")
        _, bookings_path = _storage_paths()
        active = lookup_appointment(phone=clean_phone, bookings_file=bookings_path).get("appointments", [])
        if active:
            summary = "; ".join(f"{a['date']} at {a['time']} ({a['name']})" for a in active[:3])
            lines.append(f"Returning caller active bookings: {summary}.")
    return "\n".join(lines) + "\n"


def dispatch_notification(
    event: str,
    payload: dict[str, Any],
    webhook_url: str | None = None,
    *,
    async_send: bool = True,
) -> bool:
    """POST booking/handoff events to an optional webhook URL without blocking the call."""
    url = str(webhook_url or _setting("NOTIFICATION_WEBHOOK_URL", "notifications", "webhook_url", "") or "").strip()
    if not url:
        return False

    body = json.dumps(
        {"event": event, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data": payload}
    ).encode("utf-8")

    def _post() -> None:
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "pipecat-calling-agent"},
        )
        try:
            with urllib.request.urlopen(req, timeout=4.0):
                pass
        except Exception as exc:
            logger.warning(f"Notification webhook failed ({event}): {exc}")

    if async_send:
        threading.Thread(target=_post, daemon=True).start()
    else:
        _post()
    return True


def _resolve_lookup_phone(explicit_phone: str | None, caller_phone: str, *other_filters: str | None) -> str:
    if explicit_phone and explicit_phone.strip():
        return explicit_phone.strip()
    # Use caller ID automatically only when no explicit name/date filter was given.
    return caller_phone.strip() if not any(f and f.strip() for f in other_filters) else ""


class _ToolArgsModel(BaseModel):
    """Base Pydantic tool schema that strips whitespace and keeps JSON schemas compact."""

    @field_validator("*", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value


class CheckSlotsArgs(_ToolArgsModel):
    date: str = Field(..., description="YYYY-MM-DD")


class BookAppointmentArgs(_ToolArgsModel):
    name: str = Field(..., description="Caller full name")
    date: str = Field(..., description="YYYY-MM-DD")
    time: str = Field(..., description="HH:MM, 24-hour")
    phone: str | None = Field(default=None, description="Optional caller phone")
    notes: str | None = Field(default=None, description="Optional short note")


class LookupAppointmentArgs(_ToolArgsModel):
    name: str | None = Field(default=None, description="Caller name")
    phone: str | None = Field(default=None, description="Caller phone")
    date: str | None = Field(default=None, description="YYYY-MM-DD")


class CancelAppointmentArgs(_ToolArgsModel):
    name: str | None = Field(default=None, description="Caller name")
    phone: str | None = Field(default=None, description="Caller phone")
    date: str | None = Field(default=None, description="YYYY-MM-DD")
    time: str | None = Field(default=None, description="HH:MM, 24-hour")


class RescheduleAppointmentArgs(_ToolArgsModel):
    new_date: str = Field(..., description="YYYY-MM-DD")
    new_time: str = Field(..., description="HH:MM, 24-hour")
    name: str | None = Field(default=None, description="Caller name")
    phone: str | None = Field(default=None, description="Caller phone")
    old_date: str | None = Field(default=None, description="YYYY-MM-DD")
    old_time: str | None = Field(default=None, description="HH:MM, 24-hour")


class RequestHandoffArgs(_ToolArgsModel):
    reason: str = Field(..., description="Short reason for staff callback")
    name: str | None = Field(default=None, description="Caller name")
    phone: str | None = Field(default=None, description="Caller phone")


class EndCallArgs(_ToolArgsModel):
    reason: str | None = Field(default=None, description="Reason call ended")
    farewell: str | None = Field(default=None, description="Short spoken goodbye sentence")


def _compact_tool_schema(model_cls: type[BaseModel]) -> tuple[dict[str, Any], list[str]]:
    raw = model_cls.model_json_schema()
    props: dict[str, Any] = {}
    for key, spec in raw.get("properties", {}).items():
        clean: dict[str, Any] = {}
        if "type" in spec:
            clean["type"] = spec["type"]
        elif "anyOf" in spec:
            types = [branch["type"] for branch in spec["anyOf"] if "type" in branch]
            clean["type"] = types if len(types) > 1 else (types[0] if types else "string")
        if spec.get("description"):
            clean["description"] = spec["description"]
        props[key] = clean
    return props, list(raw.get("required", []))


def _pydantic_tool(
    name: str,
    description: str,
    args_model: type[BaseModel],
    handler,
) -> FunctionSchema:
    props, required = _compact_tool_schema(args_model)

    async def _wrapped(params: FunctionCallParams) -> None:
        try:
            args = args_model.model_validate(params.arguments)
        except ValidationError as exc:
            missing = [str(e["loc"][0]) for e in exc.errors() if e.get("loc")]
            msg = f"Invalid or missing parameters for {name}: {', '.join(missing) or str(exc)}"
            await params.result_callback({"error": msg})
            return
        await handler(params, args)

    return FunctionSchema(
        name=name,
        description=description,
        properties=props,
        required=required,
        handler=_wrapped,
    )


def build_booking_tools(
    caller_phone: str = "",
    slots_file: str | Path | None = None,
    bookings_file: str | Path | None = None,
) -> ToolsSchema:
    """Build Pipecat tool schemas backed by Pydantic argument validation."""
    business_name = str(_setting("BUSINESS_NAME", "app", "business_name", "Sahana Clinic")).strip() or "Sahana Clinic"

    def _paths() -> tuple[str, str]:
        cfg_slots, cfg_bookings = _storage_paths()
        return (
            str(slots_file) if slots_file is not None else cfg_slots,
            str(bookings_file) if bookings_file is not None else cfg_bookings,
        )

    async def _on_check_slots(params: FunctionCallParams, args: CheckSlotsArgs) -> None:
        s_path, b_path = _paths()
        await params.result_callback(check_slots(date=args.date, slots_file=s_path, bookings_file=b_path))

    async def _on_book(params: FunctionCallParams, args: BookAppointmentArgs) -> None:
        s_path, b_path = _paths()
        res = book_appointment(
            name=args.name,
            date=args.date,
            time=args.time,
            phone=args.phone or caller_phone.strip(),
            notes=args.notes or "",
            slots_file=s_path,
            bookings_file=b_path,
        )
        if res.get("booked"):
            dispatch_notification("appointment.booked", res)
        await params.result_callback(res)

    async def _on_lookup(params: FunctionCallParams, args: LookupAppointmentArgs) -> None:
        _, b_path = _paths()
        phone = _resolve_lookup_phone(args.phone, caller_phone, args.name, args.date)
        res = lookup_appointment(name=args.name or "", phone=phone, date=args.date or "", bookings_file=b_path)
        await params.result_callback(res)

    async def _on_cancel(params: FunctionCallParams, args: CancelAppointmentArgs) -> None:
        _, b_path = _paths()
        phone = _resolve_lookup_phone(args.phone, caller_phone, args.name, args.date)
        res = cancel_appointment(
            name=args.name or "",
            phone=phone,
            date=args.date or "",
            time=args.time or "",
            bookings_file=b_path,
        )
        if res.get("cancelled"):
            dispatch_notification("appointment.cancelled", res)
        await params.result_callback(res)

    async def _on_reschedule(params: FunctionCallParams, args: RescheduleAppointmentArgs) -> None:
        s_path, b_path = _paths()
        phone = _resolve_lookup_phone(args.phone, caller_phone, args.name, args.old_date)
        res = reschedule_appointment(
            new_date=args.new_date,
            new_time=args.new_time,
            name=args.name or "",
            phone=phone,
            old_date=args.old_date or "",
            old_time=args.old_time or "",
            slots_file=s_path,
            bookings_file=b_path,
        )
        if res.get("rescheduled"):
            dispatch_notification("appointment.rescheduled", res)
        await params.result_callback(res)

    async def _on_handoff(params: FunctionCallParams, args: RequestHandoffArgs) -> None:
        _, b_path = _paths()
        res = request_human_handoff(
            reason=args.reason,
            name=args.name or "",
            phone=args.phone or caller_phone.strip(),
            bookings_file=b_path,
        )
        if res.get("logged"):
            dispatch_notification("handoff.requested", res)
        await params.result_callback(res)

    async def _on_end_call(params: FunctionCallParams, args: EndCallArgs) -> None:
        reason = args.reason or "completed"
        farewell = args.farewell or f"Thank you for calling {business_name}. Goodbye."
        await params.result_callback(
            {"ending": True, "reason": reason},
            properties=FunctionCallResultProperties(run_llm=False),
        )
        if farewell:
            await params.llm.push_frame(TTSSpeakFrame(farewell), FrameDirection.DOWNSTREAM)
        await params.llm.push_frame(EndWorkerFrame(reason=reason), FrameDirection.DOWNSTREAM)

    return ToolsSchema(
        standard_tools=[
            _pydantic_tool("check_slots", "List open appointment times for a date", CheckSlotsArgs, _on_check_slots),
            _pydantic_tool("book_appointment", "Save a confirmed appointment", BookAppointmentArgs, _on_book),
            _pydantic_tool("lookup_appointment", "Find active appointments by name, phone, or date", LookupAppointmentArgs, _on_lookup),
            _pydantic_tool("cancel_appointment", "Cancel an existing appointment", CancelAppointmentArgs, _on_cancel),
            _pydantic_tool("reschedule_appointment", "Move an existing appointment to a new date and time", RescheduleAppointmentArgs, _on_reschedule),
            _pydantic_tool("request_human_handoff", "Log a staff callback request when asked for a person", RequestHandoffArgs, _on_handoff),
            _pydantic_tool("end_call", "Say goodbye and hang up when the call is finished", EndCallArgs, _on_end_call),
        ]
    )


class FreeTierFailoverStrategy(ServiceSwitcherStrategyFailover):
    """Switch from a failing cloud LLM (including 429 rate-limits) to a reachable backup."""

    def __init__(self, services: list[FrameProcessor]):
        super().__init__(services)
        self._failed: set[FrameProcessor] = set()
        self._disabled: set[FrameProcessor] = set()

    def disable_service(self, service: FrameProcessor) -> None:
        self._disabled.add(service)

    def reset_failed(self) -> None:
        self._failed.clear()

    async def handle_error(self, error: ErrorFrame) -> FrameProcessor | None:
        if error.category == ErrorCategory.APPLICATION:
            return None
        if "tool call validation failed" in error.error.lower():
            return None

        failed = error.processor or self._active_service
        self._failed.add(failed)

        for candidate in self._services:
            if (
                candidate is not failed
                and candidate not in self._failed
                and candidate not in self._disabled
                and candidate.is_usable
            ):
                logger.warning(f"Switching LLM from {failed.name} to {candidate.name}: {error.error}")
                return await self._set_active_if_available(candidate)

        return None


@dataclass
class CallRecorder:
    """Stores one call's transcript, per-stage latency, and usage metrics."""

    session_id: str
    transport: str
    providers: dict[str, str]
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    transcript: list[dict[str, Any]] = field(default_factory=list)
    turn_latencies_secs: list[float] = field(default_factory=list)
    turn_breakdowns: list[dict[str, Any]] = field(default_factory=list)
    stage_latencies: list[dict[str, Any]] = field(default_factory=list)
    usage: list[dict[str, Any]] = field(default_factory=list)
    llm_switches: list[dict[str, str]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    def record_user_turn(self, message: UserTurnStoppedMessage) -> None:
        if message.content:
            self.transcript.append(
                {"role": "user", "content": message.content, "timestamp": message.timestamp}
            )

    def record_assistant_turn(self, message: AssistantTurnStoppedMessage) -> None:
        if message.content:
            self.transcript.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "interrupted": message.interrupted,
                    "timestamp": message.timestamp,
                }
            )

    def record_turn_latency(self, seconds: float) -> None:
        self.turn_latencies_secs.append(round(seconds, 4))

    def record_turn_breakdown(self, breakdown: LatencyBreakdown) -> None:
        self.turn_breakdowns.append(breakdown.model_dump(mode="json"))

    def record_service_latency(self, record: ServiceLatencyRecord) -> None:
        self.stage_latencies.append(record.model_dump(mode="json"))

    def record_service_usage(self, record: ServiceUsageRecord) -> None:
        self.usage.append(record.model_dump(mode="json"))

    def record_llm_switch(self, active_service: str) -> None:
        self.llm_switches.append(
            {
                "active_service": active_service,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )

    def record_error(self, event: ErrorEvent) -> None:
        self.errors.append(event.model_dump(mode="json"))

    def save(self, logs_dir: str | Path | None = None) -> Path:
        target_dir = Path(logs_dir or str(_setting("LOGS_DIR", "app", "logs_dir", "logs")))
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = target_dir / f"call_{stamp}_{self.session_id}.json"
        median_delay = (
            round(statistics.median(self.turn_latencies_secs), 4)
            if self.turn_latencies_secs
            else None
        )
        latency_threshold = float(_setting("LATENCY_ALERT_SECS", "app", "latency_alert_secs", 1.2))
        alerts: list[str] = []
        if median_delay is not None and median_delay > latency_threshold:
            alerts.append(f"High median turn latency: {median_delay:.2f}s > {latency_threshold:.2f}s")
        if self.llm_switches:
            alerts.append(f"LLM fallback triggered {len(self.llm_switches)} time(s)")
        if self.errors:
            alerts.append(f"Call recorded {len(self.errors)} pipeline error(s)")
        if alerts:
            logger.warning(f"Call alerts (session={self.session_id}): {'; '.join(alerts)}")

        payload = {
            "session_id": self.session_id,
            "transport": self.transport,
            "providers": self.providers,
            "started_at": self.started_at,
            "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "median_turn_latency_secs": median_delay,
            "alerts": alerts,
            "turn_latencies_secs": self.turn_latencies_secs,
            "turn_breakdowns": self.turn_breakdowns,
            "stage_latencies": self.stage_latencies,
            "usage": self.usage,
            "llm_switches": self.llm_switches,
            "errors": self.errors,
            "transcript": self.transcript,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path


def _stt_keywords() -> list[str]:
    cfg_terms = load_config().get("stt", {}).get("sarvam_keyterms")
    business_name = str(_setting("BUSINESS_NAME", "app", "business_name", "Sahana Clinic")).strip() or "Sahana Clinic"
    default_terms = [business_name, "appointment", "book", "cancel", "reschedule", "morning", "afternoon", "evening"]
    terms = [str(t) for t in cfg_terms] if isinstance(cfg_terms, list) and cfg_terms else list(default_terms)
    if business_name not in terms:
        terms = [business_name, *terms]
    return terms


def build_stt():
    provider = str(_setting("STT_PROVIDER", "stt", "provider", "local")).strip().lower()
    language = _optional_language("STT_LANGUAGE", "stt", "language")

    if provider == "tinyasr":
        raw_threads = _setting("TINYASR_THREADS", "stt", "tinyasr_threads", None)
        threads = int(raw_threads) if raw_threads not in (None, "") else None
        beam_size = int(_setting("TINYASR_BEAM_SIZE", "stt", "tinyasr_beam_size", 4))
        return TinyASRSTTService(
            model_dir=_tinyasr_model_dir(),
            threads=threads,
            beam_size=beam_size,
            keywords=_stt_keywords(),
            settings=TinyASRSTTService.Settings(model="tinyasr", language=language),
        )

    if provider == "local":
        from pipecat.services.whisper.stt import WhisperSTTService

        return WhisperSTTService(
            compute_type=_resolve_whisper_compute_type(),
            settings=WhisperSTTService.Settings(
                model=str(_setting("WHISPER_MODEL", "stt", "whisper_model", "base")).strip() or "base",
                language=language,
            ),
        )

    if provider == "groq":
        from pipecat.services.groq.stt import GroqSTTService

        min_rms = float(_setting("GROQ_STT_MIN_RMS", "stt", "groq_min_rms", 120.0))

        class SafeGroqSTTService(GroqSTTService):
            """Skip near-silent WAV segments so Groq Whisper doesn't hallucinate 'Thank you.'."""

            async def run_stt(self, audio: bytes):
                pcm = audio[44:] if audio.startswith(b"RIFF") else audio
                usable = len(pcm) - (len(pcm) % 2)
                if usable > 0:
                    samples = np.frombuffer(pcm[:usable], dtype=np.int16).astype(np.float32)
                    rms = float(np.sqrt(np.mean(samples * samples)))
                    if rms < min_rms:
                        logger.debug(f"Skipping near-silent STT segment (rms={rms:.1f})")
                        return
                async for frame in super().run_stt(audio):
                    yield frame

        return SafeGroqSTTService(
            api_key=_require_env("GROQ_API_KEY", provider),
            settings=GroqSTTService.Settings(
                model=str(_setting("GROQ_STT_MODEL", "stt", "groq_model", "whisper-large-v3")).strip() or "whisper-large-v3",
                language=language or Language.EN,
                temperature=float(_setting("GROQ_STT_TEMPERATURE", "stt", "groq_temperature", 0.0)),
            ),
        )

    if provider == "sarvam":
        from pipecat.services.sarvam.stt import SarvamSTTService

        sarvam_model = str(_setting("SARVAM_STT_MODEL", "stt", "sarvam_model", "saaras:v4")).strip() or "saaras:v4"
        return SarvamSTTService(
            api_key=_require_env("SARVAM_API_KEY", provider),
            keyterms=_stt_keywords() if sarvam_model == "saaras:v4" else None,
            settings=SarvamSTTService.Settings(
                model=sarvam_model,
                language=language,
            ),
        )

    raise ValueError(f"Unsupported STT_PROVIDER '{provider}'. Expected: tinyasr, local, groq, sarvam.")


def build_llm(system_prompt: str):
    provider = str(_setting("LLM_PROVIDER", "llm", "provider", "ollama")).strip().lower()
    ollama_base_url = _ollama_base_url()
    ollama_model = _resolve_ollama_model()

    if provider == "ollama":
        from pipecat.services.ollama.llm import OLLamaLLMService

        return OLLamaLLMService(
            base_url=ollama_base_url,
            settings=OLLamaLLMService.Settings(
                model=ollama_model,
                system_instruction=system_prompt,
            ),
        )

    if provider == "groq":
        from pipecat.services.groq.llm import GroqLLMService
        from pipecat.services.ollama.llm import OLLamaLLMService

        api_key = _require_env("GROQ_API_KEY", provider)
        llm_temp = float(_setting("LLM_TEMPERATURE", "llm", "temperature", 0.2))

        def _make_groq(model_name: str) -> GroqLLMService:
            effort = _resolve_groq_reasoning_effort(model_name)
            settings = (
                GroqLLMService.Settings(
                    model=model_name,
                    system_instruction=system_prompt,
                    temperature=llm_temp,
                    reasoning_effort=effort,
                )
                if effort is not None
                else GroqLLMService.Settings(
                    model=model_name,
                    system_instruction=system_prompt,
                    temperature=llm_temp,
                )
            )
            return GroqLLMService(api_key=api_key, settings=settings)

        primary_model = _resolve_groq_model()
        cfg_fallbacks = load_config().get("llm", {}).get("groq_fallback_models") or [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
        ]
        groq_pool = [primary_model] + [str(m) for m in cfg_fallbacks if str(m) != primary_model]
        llms = [
            *(_make_groq(m) for m in groq_pool),
            OLLamaLLMService(
                base_url=ollama_base_url,
                settings=OLLamaLLMService.Settings(
                    model=ollama_model,
                    system_instruction=system_prompt,
                ),
            ),
        ]
        return LLMSwitcher(llms=llms, strategy_type=FreeTierFailoverStrategy)

    if provider == "gemini":
        from pipecat.services.google.llm import GoogleLLMService

        api_key = os.getenv("GEMINI_API_KEY", "").strip() or _require_env("GOOGLE_API_KEY", provider)
        gemini_model = _resolve_gemini_model()
        settings = (
            GoogleLLMService.Settings(model=gemini_model, system_instruction=system_prompt)
            if gemini_model
            else GoogleLLMService.Settings(system_instruction=system_prompt)
        )
        return GoogleLLMService(api_key=api_key, settings=settings)

    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Expected: ollama, groq, gemini.")


def build_tts():
    provider = str(_setting("TTS_PROVIDER", "tts", "provider", "kokoro")).strip().lower()
    language = _optional_language("TTS_LANGUAGE", "tts", "language", "en") or Language.EN

    if provider == "kokoro":
        from pipecat.services.kokoro.tts import KokoroTTSService

        return KokoroTTSService(
            settings=KokoroTTSService.Settings(
                voice=str(_setting("KOKORO_VOICE", "tts", "kokoro_voice", "af_heart")).strip() or "af_heart",
                language=language,
            )
        )

    if provider == "sarvam":
        from pipecat.services.sarvam.tts import SarvamTTSService

        return SarvamTTSService(
            api_key=_require_env("SARVAM_API_KEY", provider),
            settings=SarvamTTSService.Settings(
                model=str(_setting("SARVAM_TTS_MODEL", "tts", "sarvam_model", "bulbul:v3")).strip(),
                voice=str(_setting("SARVAM_VOICE", "tts", "sarvam_voice", "shubh")).strip(),
                language=language,
                min_buffer_size=max(30, int(_setting("SARVAM_TTS_MIN_BUFFER", "tts", "sarvam_min_buffer_size", 30))),
            ),
        )

    raise ValueError(f"Unsupported TTS_PROVIDER '{provider}'. Expected: kokoro, sarvam.")


def resolve_sample_rates(runner_args: RunnerArguments) -> tuple[int, int]:
    override = str(_setting("PIPELINE_SAMPLE_RATE", "app", "sample_rate", "")).strip()
    if override:
        rate = int(override)
        return rate, rate
    if isinstance(runner_args, WebSocketRunnerArguments):
        return 8000, 8000
    return 16000, 24000


async def bot(runner_args: RunnerArguments) -> None:
    """Pipecat entry point shared by browser WebRTC (Stage 1) and phone calls (Stage 2)."""
    transport_params = {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        "telnyx": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
        "plivo": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
        "twilio": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
        "exotel": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
    }

    transport = await create_transport(runner_args, transport_params)
    caller_phone = str(getattr(getattr(runner_args, "call_data", None), "from_number", "") or "").strip()
    system_prompt = load_system_prompt(caller_phone=caller_phone)
    stt = build_stt()
    llm = build_llm(system_prompt)
    tts = build_tts()

    vad_cfg = load_config().get("vad", {})
    context = LLMContext(tools=build_booking_tools(caller_phone=caller_phone))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(
                    confidence=float(vad_cfg.get("confidence", 0.75)),
                    start_secs=float(vad_cfg.get("start_secs", 0.2)),
                    stop_secs=float(vad_cfg.get("stop_secs", 0.45)),
                    min_volume=float(vad_cfg.get("min_volume", 0.65)),
                )
            ),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
            ),
        ),
    )

    session_id = getattr(runner_args, "session_id", None) or uuid.uuid4().hex[:8]
    transport_name = getattr(runner_args, "transport_type", None) or type(transport).__name__
    recorder = CallRecorder(
        session_id=session_id,
        transport=transport_name,
        providers={
            "stt": str(_setting("STT_PROVIDER", "stt", "provider", "local")).strip().lower(),
            "llm": str(_setting("LLM_PROVIDER", "llm", "provider", "ollama")).strip().lower(),
            "tts": str(_setting("TTS_PROVIDER", "tts", "provider", "kokoro")).strip().lower(),
        },
    )

    latency_observer = UserBotLatencyObserver()
    metrics_observer = ServiceMetricsObserver()
    error_observer = ErrorObserver()
    spoke_error_notice = False
    rate_limit_retries = 0
    tool_retries = 0

    if isinstance(llm, LLMSwitcher):
        ollama_ok, ollama_msg = check_ollama_ready()
        if not ollama_ok:
            logger.info(f"Local Ollama fallback disabled for this call ({ollama_msg})")
            for candidate in llm.llms:
                if type(candidate).__name__ == "OLLamaLLMService":
                    llm.strategy.disable_service(candidate)

    @latency_observer.event_handler("on_latency_measured")
    async def on_latency_measured(_obs, seconds: float):
        recorder.record_turn_latency(seconds)

    @latency_observer.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(_obs, breakdown: LatencyBreakdown):
        recorder.record_turn_breakdown(breakdown)

    @metrics_observer.event_handler("on_service_latency")
    async def on_service_latency(_obs, record: ServiceLatencyRecord):
        recorder.record_service_latency(record)

    @metrics_observer.event_handler("on_service_usage")
    async def on_service_usage(_obs, record: ServiceUsageRecord):
        recorder.record_service_usage(record)

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(_agg, _strategy, message: UserTurnStoppedMessage):
        nonlocal tool_retries
        tool_retries = 0
        recorder.record_user_turn(message)

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(_agg, message: AssistantTurnStoppedMessage):
        recorder.record_assistant_turn(message)

    audio_in_rate, audio_out_rate = resolve_sample_rates(runner_args)
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=audio_in_rate,
            audio_out_sample_rate=audio_out_rate,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[latency_observer, metrics_observer, error_observer],
    )

    @error_observer.event_handler("on_error")
    async def on_error(_obs, event: ErrorEvent):
        nonlocal spoke_error_notice, rate_limit_retries, tool_retries
        logger.error(f"Pipeline error ({event.processor}): {event.message}")
        recorder.record_error(event)

        if "tool call validation failed" in event.message.lower() and tool_retries < 2:
            tool_retries += 1
            logger.warning(f"Retrying malformed tool call (retry {tool_retries}/2)")
            await worker.queue_frames([LLMRunFrame()])
            return

        if isinstance(llm, LLMSwitcher):
            # If a reachable fallback LLM can still answer, let the switcher handle it silently.
            has_remaining_backup = any(
                s.name != event.processor
                and s not in llm.strategy._failed
                and s not in llm.strategy._disabled
                and s.is_usable
                for s in llm.llms
            )
            if has_remaining_backup and event.processor != llm.name:
                return

            if event.category == ErrorCategory.RATE_LIMIT and rate_limit_retries < 2:
                rate_limit_retries += 1
                logger.warning(f"All active LLMs rate-limited; cooling down 2s (retry {rate_limit_retries}/2)")

                async def _cooldown_and_retry() -> None:
                    await worker.queue_frames([TTSSpeakFrame("One moment, please.", append_to_context=False)])
                    await asyncio.sleep(2.0)
                    llm.strategy.reset_failed()
                    await worker.queue_frames([LLMRunFrame()])

                asyncio.create_task(_cooldown_and_retry())
                return

        if not spoke_error_notice and ("LLM" in event.processor or "STT" in event.processor):
            spoke_error_notice = True
            await worker.queue_frames(
                [
                    TTSSpeakFrame(
                        "Language model error. Please check your API key or logs.",
                        append_to_context=False,
                    )
                ]
            )

    if isinstance(llm, LLMSwitcher):

        @llm.strategy.event_handler("on_service_switched")
        async def on_service_switched(_strategy, new_service):
            recorder.record_llm_switch(getattr(new_service, "name", str(new_service)))
            await worker.queue_frames([LLMRunFrame()])

    business_name = str(_setting("BUSINESS_NAME", "app", "business_name", "Sahana Clinic")).strip() or "Sahana Clinic"

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        logger.info(f"Client connected (session={session_id}, transport={transport_name})")
        # Speak the opening greeting immediately via TTS so the caller hears audio even if LLM is cold-starting.
        await worker.queue_frames(
            [
                TTSSpeakFrame(
                    f"Hello, this is an AI assistant for {business_name}. How can I help you?"
                )
            ]
        )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        logger.info(f"Client disconnected (session={session_id})")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=getattr(runner_args, "handle_sigint", True))
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        log_path = recorder.save()
        logger.info(f"Saved call log to {log_path}")


def _load_call_summaries(logs_dir: str | Path | None = None, limit: int = 30) -> list[dict[str, Any]]:
    target_dir = Path(logs_dir or str(_setting("LOGS_DIR", "app", "logs_dir", "logs")))
    if not target_dir.exists():
        return []
    files = sorted(target_dir.glob("call_*.json"), key=lambda p: p.name, reverse=True)[:limit]
    calls: list[dict[str, Any]] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        calls.append(
            {
                "file": path.name,
                "session_id": data.get("session_id", ""),
                "transport": data.get("transport", ""),
                "providers": data.get("providers", {}),
                "started_at": data.get("started_at", ""),
                "median_turn_latency_secs": data.get("median_turn_latency_secs"),
                "alerts": data.get("alerts", []),
                "error_count": len(data.get("errors", [])),
                "llm_switches": len(data.get("llm_switches", [])),
                "transcript": data.get("transcript", []),
            }
        )
    return calls


def _render_admin_html(bookings: list[dict[str, Any]], callbacks: list[dict[str, Any]], calls: list[dict[str, Any]]) -> str:
    esc = html.escape
    business = esc(str(_setting("BUSINESS_NAME", "app", "business_name", "Sahana Clinic")))
    booking_rows = "".join(
        f"<tr><td>{b['id']}</td><td>{esc(b['name'])}</td><td>{esc(b['phone'] or '-')}</td>"
        f"<td>{esc(b['date'])}</td><td>{esc(b['time'])}</td><td><span class='badge {esc(b['status'])}'>{esc(b['status'])}</span></td></tr>"
        for b in bookings
    ) or "<tr><td colspan='6'>No bookings yet.</td></tr>"
    callback_rows = "".join(
        f"<tr><td>{c['id']}</td><td>{esc(c['name'] or '-')}</td><td>{esc(c['phone'] or '-')}</td>"
        f"<td>{esc(c['reason'])}</td><td>{esc(c['created_at'])}</td></tr>"
        for c in callbacks
    ) or "<tr><td colspan='5'>No staff callback requests.</td></tr>"
    call_rows = "".join(
        "<tr>"
        f"<td>{esc(str(c['started_at']))}</td>"
        f"<td>{esc(str(c['transport']))}</td>"
        f"<td>{esc('/'.join(str(v) for v in (c['providers'] or {}).values()))}</td>"
        f"<td>{esc(str(c['median_turn_latency_secs']) + 's' if c['median_turn_latency_secs'] is not None else '-')}</td>"
        f"<td>{esc('; '.join(c['alerts']) or 'OK')}</td>"
        f"<td>{len(c['transcript'])} turns</td>"
        "</tr>"
        for c in calls
    ) or "<tr><td colspan='6'>No recorded calls yet.</td></tr>"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{business} Admin</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1050px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}}
h1,h2{{margin:1.5rem 0 .6rem}} table{{width:100%;border-collapse:collapse;background:#1e293b;border-radius:8px;overflow:hidden}}
th,td{{padding:.6rem .75rem;border-bottom:1px solid #334155;text-align:left;font-size:.92rem}} th{{background:#0b1220;color:#94a3b8}}
.badge{{padding:.15rem .45rem;border-radius:4px;font-size:.8rem;font-weight:600}}
.booked{{background:#14532d;color:#86efac}} .cancelled{{background:#7f1d1d;color:#fca5a5}}
.stats{{display:flex;gap:1rem;flex-wrap:wrap}} .card{{background:#1e293b;padding:.8rem 1.2rem;border-radius:8px;min-width:160px}}
</style></head><body>
<h1>{business} — Reception Dashboard</h1>
<div class="stats">
  <div class="card"><strong>Active Bookings:</strong> {sum(1 for b in bookings if b['status'] == 'booked')}</div>
  <div class="card"><strong>Callback Requests:</strong> {len(callbacks)}</div>
  <div class="card"><strong>Recent Calls:</strong> {len(calls)}</div>
</div>
<h2>Appointments</h2><table><thead><tr><th>ID</th><th>Name</th><th>Phone</th><th>Date</th><th>Time</th><th>Status</th></tr></thead><tbody>{booking_rows}</tbody></table>
<h2>Staff Callback Requests</h2><table><thead><tr><th>ID</th><th>Name</th><th>Phone</th><th>Reason</th><th>Created</th></tr></thead><tbody>{callback_rows}</tbody></table>
<h2>Recent Calls &amp; Latency Alerts</h2><table><thead><tr><th>Started</th><th>Transport</th><th>Providers</th><th>Median Delay</th><th>Alerts</th><th>Transcript</th></tr></thead><tbody>{call_rows}</tbody></table>
</body></html>"""


def _configure_admin_routes(app) -> None:
    """Expose local clinic dashboard and read-only bookings/calls JSON endpoints."""
    from fastapi.responses import HTMLResponse

    @app.get("/api/bookings")
    async def api_bookings():
        _, b_path = _storage_paths()
        return {"bookings": list_bookings(bookings_file=b_path), "callbacks": list_callbacks(bookings_file=b_path)}

    @app.get("/api/calls")
    async def api_calls():
        return {"calls": _load_call_summaries()}

    @app.get("/admin", response_class=HTMLResponse)
    async def admin_dashboard():
        _, b_path = _storage_paths()
        return HTMLResponse(
            _render_admin_html(
                list_bookings(bookings_file=b_path),
                list_callbacks(bookings_file=b_path),
                _load_call_summaries(),
            )
        )


def _configure_webhook_guard(app) -> None:
    """Require WEBHOOK_SECRET on POST / and admin routes when exposing a public tunnel."""
    secret = os.getenv("WEBHOOK_SECRET", "").strip()
    if not secret:
        return

    from fastapi import Request
    from fastapi.responses import JSONResponse

    @app.middleware("http")
    async def verify_webhook_secret(request: Request, call_next):
        protected_webhook = request.url.path == "/" and request.method == "POST"
        protected_admin = request.url.path in {"/admin", "/api/bookings", "/api/calls"}
        if protected_webhook or protected_admin:
            token = request.query_params.get("token") or request.headers.get("x-webhook-token")
            if token != secret:
                return JSONResponse({"detail": "Invalid webhook token"}, status_code=403)
        return await call_next(request)


if __name__ == "__main__":
    from pipecat.runner.run import app, main

    stt_provider = str(_setting("STT_PROVIDER", "stt", "provider", "local")).strip().lower()
    llm_provider = str(_setting("LLM_PROVIDER", "llm", "provider", "ollama")).strip().lower()
    tts_provider = str(_setting("TTS_PROVIDER", "tts", "provider", "kokoro")).strip().lower()
    if llm_provider == "ollama":
        ok, msg = check_ollama_ready()
        (logger.info if ok else logger.error)(msg)
    if llm_provider == "groq" or stt_provider == "groq":
        ok, msg = check_groq_ready()
        (logger.info if ok else logger.error)(msg)
    if stt_provider == "sarvam" or tts_provider == "sarvam":
        ok, msg = check_sarvam_ready()
        (logger.info if ok else logger.error)(msg)
    if stt_provider == "tinyasr":
        ok, msg = check_tinyasr_ready()
        (logger.info if ok else logger.warning)(msg)

    _configure_admin_routes(app)
    _configure_webhook_guard(app)
    main()
