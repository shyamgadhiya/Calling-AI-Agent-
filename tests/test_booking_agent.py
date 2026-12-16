"""Scripted unit and Pipecat pipeline tests for the booking voice agent."""

from __future__ import annotations

import asyncio
import csv
import json
from datetime import date
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TranscriptionFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.error_observer import ErrorObserver
from pipecat.observers.service_metrics_observer import ServiceMetricsObserver
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.runner.types import RunnerArguments, WebSocketRunnerArguments
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.time import time_now_iso8601

import bot
from tools.booking import book_appointment, check_slots


@pytest.fixture
def booking_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    slots_path = tmp_path / "slots.json"
    bookings_path = tmp_path / "bookings.csv"
    slots_path.write_text(
        json.dumps(
            {
                "2026-12-15": ["09:30", "11:00", "14:30"],
                "2026-12-16": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SLOTS_FILE", str(slots_path))
    monkeypatch.setenv("BOOKINGS_FILE", str(bookings_path))
    return slots_path, bookings_path


def test_check_slots_and_book_appointment(booking_files):
    _, bookings_path = booking_files

    res = check_slots("2026-12-15")
    assert res["available_slots"] == ["09:30", "11:00", "14:30"]

    # Truthfulness: cannot book an unlisted slot or closed date.
    bad_slot = book_appointment("Asha Patel", "2026-12-15", "18:00")
    assert bad_slot["booked"] is False
    closed = book_appointment("Asha Patel", "2026-12-16", "09:30")
    assert closed["booked"] is False

    # Normalizes 9:30 -> 09:30 and writes to CSV.
    ok = book_appointment("Asha Patel", "2026-12-15", "9:30")
    assert ok == {"booked": True, "name": "Asha Patel", "date": "2026-12-15", "time": "09:30"}

    # Booked slot disappears from check_slots and blocks double-booking.
    assert check_slots("2026-12-15")["available_slots"] == ["11:00", "14:30"]
    dup = book_appointment("Ravi Shah", "2026-12-15", "09:30")
    assert dup["booked"] is False

    with bookings_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["name"] == "Asha Patel"
    assert rows[0]["date"] == "2026-12-15"
    assert rows[0]["time"] == "09:30"


def test_prompt_and_sample_rate_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BUSINESS_NAME", "Test Dental")
    prompt = bot.load_system_prompt(today=date(2026, 12, 14))
    assert "Hello, this is an AI assistant for Test Dental." in prompt
    assert 'ask "Is that correct?" before saving' in prompt
    assert "2026-12-14 (Monday)" in prompt

    assert bot.resolve_sample_rates(RunnerArguments()) == (16000, 24000)

    class _DummyWS:
        pass

    ws_args = WebSocketRunnerArguments(websocket=_DummyWS())
    assert bot.resolve_sample_rates(ws_args) == (8000, 8000)

    monkeypatch.setenv("PIPELINE_SAMPLE_RATE", "8000")
    assert bot.resolve_sample_rates(RunnerArguments()) == (8000, 8000)


def test_provider_selection_and_groq_fallback_switcher(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")

    switcher = bot.build_llm("Test prompt")
    assert isinstance(switcher, LLMSwitcher)
    assert [type(s).__name__ for s in switcher.llms] == [
        "GroqLLMService",
        "GroqLLMService",
        "GroqLLMService",
        "OLLamaLLMService",
    ]
    assert switcher.active_llm is switcher.llms[0]
    assert switcher.llms[0]._settings.temperature == 0.2

    async def _exercise_failover():
        # Application and transient malformed-tool-call errors do NOT trigger failover.
        app_err = ErrorFrame(
            error="bad tool args",
            processor=switcher.llms[0],
            category=ErrorCategory.APPLICATION,
        )
        assert await switcher.strategy.handle_error(app_err) is None
        tool_err = ErrorFrame(
            error="tool call validation failed: attempted to call tool 'check أوراق_slots'",
            processor=switcher.llms[0],
            category=ErrorCategory.UNKNOWN,
        )
        assert await switcher.strategy.handle_error(tool_err) is None
        assert switcher.active_llm is switcher.llms[0]

        # Free-tier 429 rate limit switches across Groq models first, then Ollama.
        rate_err_0 = ErrorFrame(
            error="Error 429 rate limit exceeded",
            processor=switcher.llms[0],
            category=ErrorCategory.RATE_LIMIT,
        )
        assert await switcher.strategy.handle_error(rate_err_0) is switcher.llms[1]
        assert switcher.active_llm is switcher.llms[1]

        rate_err_1 = ErrorFrame(
            error="Error 429 rate limit exceeded",
            processor=switcher.llms[1],
            category=ErrorCategory.RATE_LIMIT,
        )
        assert await switcher.strategy.handle_error(rate_err_1) is switcher.llms[2]
        assert switcher.active_llm is switcher.llms[2]

        rate_err_2 = ErrorFrame(
            error="Error 429 rate limit exceeded",
            processor=switcher.llms[2],
            category=ErrorCategory.RATE_LIMIT,
        )
        assert await switcher.strategy.handle_error(rate_err_2) is switcher.llms[3]
        assert switcher.active_llm is switcher.llms[3]

        # Subsequent failure on Ollama does not ping-pong back to failed Groq.
        ollama_err = ErrorFrame(
            error="connection refused",
            processor=switcher.llms[3],
            category=ErrorCategory.CONNECTIVITY,
        )
        assert await switcher.strategy.handle_error(ollama_err) is None

        # Disabled unreachable Ollama is skipped cleanly.
        switcher.strategy.reset_failed()
        switcher.strategy.disable_service(switcher.llms[3])
        assert await switcher.strategy.handle_error(rate_err_0) is switcher.llms[1]
        assert await switcher.strategy.handle_error(rate_err_1) is switcher.llms[2]
        assert await switcher.strategy.handle_error(rate_err_2) is None

    asyncio.run(_exercise_failover())

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        bot.build_llm("Test prompt")


def test_webhook_guard_middleware(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WEBHOOK_SECRET", "super-secret-token")
    app = FastAPI()

    @app.post("/")
    async def webhook():
        return {"ok": True}

    bot._configure_webhook_guard(app)
    client = TestClient(app)

    assert client.post("/").status_code == 403
    assert client.post("/?token=wrong").status_code == 403
    assert client.post("/?token=super-secret-token").status_code == 200
    assert client.post("/", headers={"x-webhook-token": "super-secret-token"}).status_code == 200


class _ScriptedBookingLLM(LLMService):
    """Minimal LLMService double that drives check_slots -> read-back -> book_appointment."""

    def __init__(self):
        super().__init__()
        self._step = 0

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_processing_metrics()
        await self.push_frame(
            MetricsFrame(data=[TTFBMetricsData(processor=self.name, model="scripted", value=0.05)])
        )

        last_role = frame.context.messages[-1].get("role") if frame.context.messages else None
        if self._step == 0:
            self._step += 1
            await self.push_frame(LLMTextFrame("Hello, this is an AI assistant for Sahana Clinic. What date works?"))
        elif self._step == 1 and last_role == "user":
            self._step += 1
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        context=frame.context,
                        tool_call_id="call_1",
                        function_name="check_slots",
                        arguments={"date": "2026-12-15"},
                    )
                ]
            )
            return
        elif self._step == 2 and last_role == "tool":
            self._step += 1
            await self.push_frame(LLMTextFrame("Open times are 09:30 and 11:00. May I have your name?"))
        elif self._step == 3 and last_role == "user":
            self._step += 1
            await self.push_frame(
                LLMTextFrame("Neha Verma on 2026-12-15 at 11:00. Is that correct?")
            )
        elif self._step == 4 and last_role == "user":
            self._step += 1
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        context=frame.context,
                        tool_call_id="call_2",
                        function_name="book_appointment",
                        arguments={"name": "Neha Verma", "date": "2026-12-15", "time": "11:00"},
                    )
                ]
            )
            return
        elif self._step == 5 and last_role == "tool":
            self._step += 1
            await self.push_frame(LLMTextFrame("Your appointment is booked for 11:00."))

        await self.stop_processing_metrics()
        await self.push_frame(LLMFullResponseEndFrame())


def test_scripted_pipeline_call_and_logs(booking_files, tmp_path: Path):
    _, bookings_path = booking_files
    logs_dir = tmp_path / "logs"

    async def _run_scripted_call():
        llm = _ScriptedBookingLLM()
        context = LLMContext(tools=bot.build_booking_tools())
        user_agg, assistant_agg = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(audio_idle_timeout=0.05),
        )
        recorder = bot.CallRecorder(
            session_id="scripted-1",
            transport="test",
            providers={"stt": "scripted", "llm": "scripted", "tts": "none"},
        )
        latency_observer = UserBotLatencyObserver()
        metrics_observer = ServiceMetricsObserver()

        @metrics_observer.event_handler("on_service_latency")
        async def on_service_latency(_obs, record):
            recorder.record_service_latency(record)

        @user_agg.event_handler("on_user_turn_stopped")
        async def on_user_turn(_agg, _strat, msg: UserTurnStoppedMessage):
            recorder.record_user_turn(msg)

        @assistant_agg.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn(_agg, msg: AssistantTurnStoppedMessage):
            recorder.record_assistant_turn(msg)

        worker = PipelineWorker(
            Pipeline([user_agg, llm, assistant_agg]),
            params=PipelineParams(enable_metrics=True),
            observers=[latency_observer, metrics_observer],
            enable_rtvi=False,
        )

        async def _drive_caller():
            await worker.queue_frames(
                [
                    LLMMessagesAppendFrame(
                        messages=[{"role": "user", "content": "Call connected."}],
                        run_llm=True,
                    )
                ]
            )
            await asyncio.sleep(0.15)
            for text in [
                "Check slots for 2026-12-15 please.",
                "Neha Verma, 11:00 please.",
                "Yes, that is correct.",
            ]:
                await worker.queue_frames(
                    [TranscriptionFrame(text=text, user_id="caller", timestamp=time_now_iso8601())]
                )
                await asyncio.sleep(0.25)
            await worker.queue_frames([EndFrame()])

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), _drive_caller())
        return recorder.save(logs_dir=logs_dir)

    log_path = asyncio.run(_run_scripted_call())
    assert log_path.exists()
    log_data = json.loads(log_path.read_text(encoding="utf-8"))
    assert any(m["role"] == "assistant" and "Is that correct?" in m["content"] for m in log_data["transcript"])
    assert len(log_data["stage_latencies"]) >= 1

    with bookings_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["name"] == "Neha Verma"
    assert rows[0]["date"] == "2026-12-15"
    assert rows[0]["time"] == "11:00"


class _RateLimitedLLM(LLMService):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_error("429 Too Many Requests", category=ErrorCategory.RATE_LIMIT)
        await self.push_frame(LLMFullResponseEndFrame())


class _FallbackLLM(LLMService):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame("Fallback Ollama answered."))
        await self.push_frame(LLMFullResponseEndFrame())


def test_pipeline_live_failover_reruns_turn():
    async def _run_failover():
        primary = _RateLimitedLLM()
        fallback = _FallbackLLM()
        switcher = LLMSwitcher(llms=[primary, fallback], strategy_type=bot.FreeTierFailoverStrategy)
        context = LLMContext()
        user_agg, assistant_agg = LLMContextAggregatorPair(context)
        seen_replies: list[str] = []

        @assistant_agg.event_handler("on_assistant_turn_stopped")
        async def on_reply(_agg, msg: AssistantTurnStoppedMessage):
            if msg.content:
                seen_replies.append(msg.content)

        worker = PipelineWorker(
            Pipeline([user_agg, switcher, assistant_agg]),
            enable_rtvi=False,
        )

        @switcher.strategy.event_handler("on_service_switched")
        async def on_switched(_strat, _service):
            await worker.queue_frames([LLMRunFrame()])

        async def _drive():
            await worker.queue_frames(
                [
                    LLMMessagesAppendFrame(
                        messages=[{"role": "user", "content": "Hello"}],
                        run_llm=True,
                    )
                ]
            )
            await asyncio.sleep(0.25)
            await worker.queue_frames([EndFrame()])

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), _drive())
        return switcher.active_llm, seen_replies

    active, replies = asyncio.run(_run_failover())
    assert type(active).__name__ == "_FallbackLLM"
    assert replies == ["Fallback Ollama answered."]


class _StubTTS(TTSService):
    def __init__(self):
        super().__init__(sample_rate=24000, push_start_frame=True, push_stop_frames=True)
        self.spoken: list[str] = []

    async def run_tts(self, text: str, context_id: str):
        self.spoken.append(text)
        yield TTSAudioRawFrame(audio=b"\x00\x00" * 120, sample_rate=24000, num_channels=1, context_id=context_id)


def test_tts_speak_greeting_and_ollama_health_check(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STT_LANGUAGE", "auto")
    assert bot._optional_language("STT_LANGUAGE") is None
    monkeypatch.setenv("STT_LANGUAGE", "en")
    assert bot._optional_language("STT_LANGUAGE") == Language.EN
    monkeypatch.setenv("WHISPER_COMPUTE_TYPE", "")
    assert bot._resolve_whisper_compute_type() in {"int8", "default"}

    ok, msg = bot.check_ollama_ready(base_url="http://127.0.0.1:1/v1", model="qwen2.5:7b")
    assert ok is False
    assert "Ollama is unreachable" in msg

    ok_groq, msg_groq = bot.check_groq_ready(api_key="gs")
    assert ok_groq is False
    assert "incomplete" in msg_groq

    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen3.8-27B")
    assert bot._resolve_groq_model() == "qwen/qwen3.8-27b"
    assert bot._resolve_groq_reasoning_effort("qwen/qwen3.8-27b") == "low"
    monkeypatch.setenv("LLM_MODEL", "qwen3.8:27b")
    assert bot._resolve_groq_model() == "qwen/qwen3.8-27b"
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    assert bot._resolve_groq_model() == "openai/gpt-oss-20b"
    assert bot._resolve_groq_reasoning_effort("openai/gpt-oss-20b") == "low"

    async def _run_greeting():
        llm = _FallbackLLM()
        tts = _StubTTS()
        context = LLMContext()
        user_agg, assistant_agg = LLMContextAggregatorPair(context)
        worker = PipelineWorker(Pipeline([user_agg, llm, tts, assistant_agg]), enable_rtvi=False)

        async def _drive():
            await worker.queue_frames(
                [TTSSpeakFrame("Hello, this is an AI assistant for Sahana Clinic. How can I help you?")]
            )
            await asyncio.sleep(0.15)
            await worker.queue_frames([EndFrame()])

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), _drive())
        return tts.spoken, context.messages

    spoken, messages = asyncio.run(_run_greeting())
    assert spoken == ["Hello, this is an AI assistant for Sahana Clinic. How can I help you?"]
    assert any(
        m.get("role") == "assistant" and "Sahana Clinic" in str(m.get("content", ""))
        for m in messages
    )


def test_safe_groq_stt_skips_silence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STT_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_for_unit_test_123456")
    monkeypatch.delenv("GROQ_STT_MODEL", raising=False)
    stt = bot.build_stt()
    assert stt._settings.model == "whisper-large-v3"
    assert stt._settings.temperature == 0.0

    called = False

    async def _fake_transcribe(_audio: bytes):
        nonlocal called
        called = True
        raise AssertionError("Should not call Groq STT on near-silent audio")

    monkeypatch.setattr(stt, "_transcribe", _fake_transcribe)

    async def _run_silence():
        silent_wav = b"RIFF" + (b"\x00" * 40) + (b"\x00\x00" * 1600)
        return [f async for f in stt.run_stt(silent_wav)]

    assert asyncio.run(_run_silence()) == []
    assert called is False


def test_sarvam_stt_config_and_health_check(monkeypatch: pytest.MonkeyPatch):
    ok, msg = bot.check_sarvam_ready(api_key="")
    assert ok is False
    assert "SARVAM_API_KEY" in msg

    monkeypatch.setenv("STT_PROVIDER", "sarvam")
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam_test_key_123")
    monkeypatch.setenv("STT_LANGUAGE", "en")
    stt_en = bot.build_stt()
    assert type(stt_en).__name__ == "SarvamSTTService"
    assert stt_en._settings.model == "saaras:v4"
    assert stt_en._settings.language == "en-IN"
    assert "appointment" in (stt_en._keyterms or [])

    monkeypatch.setenv("STT_LANGUAGE", "auto")
    stt_auto = bot.build_stt()
    assert stt_auto._settings.language is None


def test_config_yaml_settings_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = tmp_path / "custom.yaml"
    cfg_path.write_text(
        """
app:
  business_name: Custom Dental
  sample_rate: 8000
stt:
  provider: groq
  language: hi
  groq_model: whisper-large-v3-turbo
  groq_temperature: 0.1
llm:
  provider: groq
  model: qwen/qwen3.8-27b
  temperature: 0.3
  groq_fallback_models:
    - qwen/qwen3.8-27b
    - openai/gpt-oss-20b
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("CONFIG_FILE", str(cfg_path))
    monkeypatch.delenv("BUSINESS_NAME", raising=False)
    monkeypatch.delenv("PIPELINE_SAMPLE_RATE", raising=False)
    monkeypatch.delenv("STT_PROVIDER", raising=False)
    monkeypatch.delenv("GROQ_STT_MODEL", raising=False)
    monkeypatch.delenv("STT_LANGUAGE", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_for_unit_test_123456")

    assert "Custom Dental" in bot.load_system_prompt(today=date(2026, 12, 15))
    assert bot.resolve_sample_rates(RunnerArguments()) == (8000, 8000)

    stt = bot.build_stt()
    assert stt._settings.model == "whisper-large-v3-turbo"
    assert stt._settings.language == "hi"
    assert stt._settings.temperature == 0.1

    switcher = bot.build_llm("Prompt")
    assert [s._settings.model for s in switcher.llms[:2]] == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]
    assert switcher.llms[0]._settings.temperature == 0.3

    # Env vars still override config.yaml when set.
    monkeypatch.setenv("BUSINESS_NAME", "Env Override Clinic")
    assert "Env Override Clinic" in bot.load_system_prompt(today=date(2026, 12, 15))
