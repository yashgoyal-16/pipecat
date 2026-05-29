"""bot.py — Dynamic Pipecat voice agent pipeline.

Loads agent configuration (system prompt, voice, LLM, STT) from Supabase
and builds the Pipecat pipeline accordingly. Collects transcripts and
updates call status in Supabase on disconnect.
"""

import asyncio
import json
import os
import re
import time
import urllib.request
from datetime import datetime

import aiohttp
from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EndFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.serializers.vobiz import VobizFrameSerializer
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

load_dotenv(override=True)

# --------------- Pre-load Silero VAD model at startup --------------- #
# This is a real warmup — the Silero model is downloaded/loaded into memory
# on first instantiation, so creating it once at module load avoids paying
# that cost on the first call.
logger.info("Pre-loading Silero VAD model...")
SileroVADAnalyzer()
logger.info("Silero VAD pre-loaded")

# Shared aiohttp session for outbound tool calls (reused across calls for
# connection pooling).
_shared_aiohttp_session: aiohttp.ClientSession | None = None


def get_shared_session() -> aiohttp.ClientSession:
    global _shared_aiohttp_session
    if _shared_aiohttp_session is None or _shared_aiohttp_session.closed:
        _shared_aiohttp_session = aiohttp.ClientSession()
    return _shared_aiohttp_session


# --------------- Function-text stripper ---------------------------------- #
# Some LLMs (notably Groq's llama-3.1-* and other models not fine-tuned for
# strict OpenAI tool-calling) emit function calls as plain text instead of
# structured tool_calls — e.g.:
#     (function=check_slot_availability>{"specialty": "Cardiology"})</function>
#     <function>{"name":"verify_patient","arguments":{...}}</function>
#     <tool_call> ... </tool_call>
# Without filtering, TTS reads these aloud to the caller. This processor sits
# between the LLM and the TTS and scrubs those patterns from streaming text.

_FUNCTION_PATTERNS = [
    re.compile(r"<function[^>]*>.*?</function>", re.DOTALL),
    re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL),
    # llama-3.1 style: (function=NAME>{...})</function>   (closing tag optional)
    re.compile(r"\(function=[^>]+>\{.*?\}\)?(?:</function>)?", re.DOTALL),
    # JSON-style attempts: {"function": "name", "arguments": {...}}
    re.compile(
        r'\{\s*["\']?function["\']?\s*:\s*["\'][^"\']+["\']\s*,\s*'
        r'["\']?(?:args|arguments|parameters)["\']?\s*:\s*\{.*?\}\s*\}',
        re.DOTALL,
    ),
    # Orphan closing tags from chunk-split function calls.
    re.compile(r"</function>"),
    re.compile(r"</tool_call>"),
]

# Start markers — if any appear, we hold back from that position until the
# corresponding end arrives, so we don't leak a partial call to TTS.
_SUSPECT_STARTS = (
    "<function",
    "<tool_call",
    "(function=",
    '{"function"',
    "{'function'",
)


def _strip_complete_patterns(text: str) -> str:
    for pat in _FUNCTION_PATTERNS:
        text = pat.sub("", text)
    return text


class FunctionTextStripperProcessor(FrameProcessor):
    """Strips function-call text from streaming LLM output before it reaches TTS.

    Streaming-aware: maintains a hold-back buffer so partial markers like `(func`
    don't leak through. Once a complete start marker appears, everything from
    that position is held until the end marker arrives.
    """

    def __init__(self):
        super().__init__()
        self._pending = ""

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._pending = ""
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            if self._pending:
                cleaned = _strip_complete_patterns(self._pending)
                if cleaned.strip():
                    await self.push_frame(TextFrame(cleaned), direction)
                self._pending = ""
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TextFrame):
            self._pending += frame.text
            to_emit, self._pending = self._extract_emittable(self._pending)
            if to_emit:
                await self.push_frame(TextFrame(to_emit), direction)
            return

        await self.push_frame(frame, direction)

    @staticmethod
    def _extract_emittable(buf: str) -> tuple[str, str]:
        """Split buf into (safe_to_emit, hold_back).

        - Complete function patterns are removed.
        - If a SUSPECT start marker is present, hold from its position onward.
        - If only a partial marker prefix is at the tail, hold just that suffix.
        """
        cleaned = _strip_complete_patterns(buf)

        earliest = len(cleaned)
        for marker in _SUSPECT_STARTS:
            idx = cleaned.find(marker)
            if 0 <= idx < earliest:
                earliest = idx

        if earliest < len(cleaned):
            return cleaned[:earliest], cleaned[earliest:]

        hold_len = 0
        for marker in _SUSPECT_STARTS:
            for i in range(min(len(marker), len(cleaned)), 0, -1):
                if cleaned.endswith(marker[:i]):
                    hold_len = max(hold_len, i)
                    break
        if hold_len > 0:
            return cleaned[:-hold_len], cleaned[-hold_len:]
        return cleaned, ""


# --------------- Supabase client --------------- #

from supabase import create_client, Client

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
sb: Client = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None

# Agent config + tools cached with a short TTL so dashboard changes take effect.
_agent_cache: dict[str, dict] = {}
_tools_cache: dict[str, dict] = {}
AGENT_CACHE_TTL = 60  # seconds


def get_agent_config(agent_id: str) -> dict:
    """Fetch agent config from Supabase with 60s TTL cache."""
    if not agent_id or not sb:
        return {}

    cached = _agent_cache.get(agent_id)
    if cached and (time.time() - cached["fetched_at"]) < AGENT_CACHE_TTL:
        return cached["config"]

    try:
        resp = sb.table("agents").select("*").eq("id", agent_id).single().execute()
        config = resp.data or {}
        _agent_cache[agent_id] = {"config": config, "fetched_at": time.time()}
        logger.info(f"Loaded agent: {config.get('name', 'unknown')}")
        return config
    except Exception as e:
        logger.warning(f"Could not load agent {agent_id}: {e}")
        if cached:
            return cached["config"]
        return {}


def get_agent_tools(agent_id: str) -> list[dict]:
    """Fetch the agent's tools (tools + agent_tools join) with 60s TTL cache."""
    if not agent_id or not sb:
        return []

    cached = _tools_cache.get(agent_id)
    if cached and (time.time() - cached["fetched_at"]) < AGENT_CACHE_TTL:
        return cached["tools"]

    try:
        link_resp = sb.table("agent_tools").select("tool_id").eq("agent_id", agent_id).execute()
        tool_ids = [r["tool_id"] for r in (link_resp.data or [])]
        if not tool_ids:
            _tools_cache[agent_id] = {"tools": [], "fetched_at": time.time()}
            return []
        t_resp = sb.table("tools").select("*").in_("id", tool_ids).execute()
        tools = t_resp.data or []
        _tools_cache[agent_id] = {"tools": tools, "fetched_at": time.time()}
        logger.info(f"Loaded {len(tools)} tools for agent {agent_id}")
        return tools
    except Exception as e:
        logger.warning(f"Could not load tools for {agent_id}: {e}")
        return cached["tools"] if cached else []


def trigger_post_call(call_id: str):
    """Fire-and-forget HTTP call to the worker-post-call edge function."""
    if not call_id:
        return
    try:
        edge_url = f"{SUPABASE_URL}/functions/v1/worker-post-call"
        payload = json.dumps({"call_id": call_id}).encode()
        req = urllib.request.Request(
            edge_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {SUPABASE_KEY}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            logger.info(f"Post-call triggered for {call_id}: {resp.status}")
    except Exception as e:
        logger.warning(f"Could not trigger post-call edge function: {e}")


def update_call_status(call_id: str, payload: dict):
    """Update both `status` and `call_status` columns in sync."""
    if not call_id or not sb:
        return

    status_map = {
        "in_progress": "ongoing",
        "completed": "ended",
        "failed": "failed",
        "pending": "pending",
    }
    if "status" in payload and "call_status" not in payload:
        payload["call_status"] = status_map.get(payload["status"], payload["status"])

    payload["updated_at"] = datetime.now().isoformat()

    try:
        sb.table("calls").update(payload).eq("id", call_id).execute()
    except Exception as e:
        logger.warning(f"Could not update call {call_id}: {e}")


# --------------- STT / LLM / TTS builders --------------- #

# Sarvam bulbul v2/v3 supports these 11 Indic languages. Used by build_tts AND
# the built-in language_change tool handler.
def sarvam_lang_to_enum(lang_code: str):
    """Convert 'hi-IN' / 'bn-IN' / etc. to the Pipecat Language enum. Falls back to HI_IN."""
    from pipecat.transcriptions.language import Language
    _MAP = {
        "hi-IN": Language.HI_IN, "en-IN": Language.EN_IN, "bn-IN": Language.BN_IN,
        "ta-IN": Language.TA_IN, "te-IN": Language.TE_IN, "gu-IN": Language.GU_IN,
        "mr-IN": Language.MR_IN, "kn-IN": Language.KN_IN, "ml-IN": Language.ML_IN,
        "pa-IN": Language.PA_IN, "od-IN": Language.OR_IN,  # Pipecat uses OR_IN for Odia
    }
    return _MAP.get(lang_code, Language.HI_IN)


SARVAM_LANG_LABEL = {
    "hi-IN": "Hindi", "en-IN": "English (India)", "bn-IN": "Bengali",
    "ta-IN": "Tamil", "te-IN": "Telugu", "gu-IN": "Gujarati",
    "mr-IN": "Marathi", "kn-IN": "Kannada", "ml-IN": "Malayalam",
    "pa-IN": "Punjabi", "od-IN": "Odia",
}


def build_stt(stt_config: dict):
    """Build STT service from agent config."""
    provider = stt_config.get("provider", "deepgram")
    model = stt_config.get("model", "nova-2")
    language = stt_config.get("language", None)

    if provider == "elevenlabs":
        from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService
        return ElevenLabsRealtimeSTTService(
            api_key=os.getenv("ELEVENLABS_API_KEY"),
            model=model or "scribe_v2_realtime",
        )

    if provider == "sarvam":
        from pipecat.services.sarvam.stt import SarvamSTTService
        return SarvamSTTService(
            api_key=os.getenv("SARVAM_API"),
            settings=SarvamSTTService.Settings(
                model=model or "saarika:v2.5",
                language=language or "hi-IN",
            ),
        )

    if provider == "groq":
        from pipecat.services.groq.stt import GroqSTTService
        from pipecat.transcriptions.language import Language
        lang = Language.HI if language == "hi" else None
        kwargs = {"api_key": os.getenv("GROQ_API_KEY")}
        if lang:
            kwargs["language"] = lang
        return GroqSTTService(**kwargs)

    from pipecat.services.deepgram.stt import DeepgramSTTService
    language = stt_config.get("language", "en")
    settings = DeepgramSTTService.Settings(
        model=model,
        language=language,
        smart_format=True,
    )
    # ttfs_p99_latency must be >= VAD stop_secs (0.5s) + small margin, otherwise
    # Pipecat's stt_wait_timeout collapses to 0 and the turn detector won't wait
    # for STT to finish transcribing the user's last word.
    return DeepgramSTTService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        settings=settings,
        ttfs_p99_latency=0.7,
    )


def build_llm(llm_config: dict):
    """Build LLM service from agent config."""
    provider = llm_config.get("provider", os.getenv("LLM_PROVIDER", "groq"))
    model = llm_config.get("model", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))

    if provider == "groq":
        from pipecat.services.groq.llm import GroqLLMService
        return GroqLLMService(api_key=os.getenv("GROQ_API_KEY"), model=model)

    if provider == "google":
        from pipecat.services.google.llm import GoogleLLMService
        return GoogleLLMService(api_key=os.getenv("GOOGLE_API_KEY"), model=model)

    if provider == "openrouter":
        # OpenRouter is OpenAI-compatible — point OpenAILLMService at it.
        # Models look like "openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet", etc.
        from pipecat.services.openai.llm import OpenAILLMService
        api_key = os.getenv("OPEN_ROUTER") or os.getenv("OPENROUTER_API_KEY", "")
        return OpenAILLMService(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            model=model,
        )

    from pipecat.services.openai.llm import OpenAILLMService
    return OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY", ""), model=model)


def build_tts(voice_config: dict, aiohttp_session: aiohttp.ClientSession):
    """Build TTS service from agent config."""
    provider = voice_config.get("provider", os.getenv("TTS_PROVIDER", "deepgram"))
    voice_id = voice_config.get("voice_id", None)
    speed = float(voice_config.get("speed", 1.0))  # 0.5 = slow, 1.0 = normal, 2.0 = fast
    speed_changed = abs(speed - 1.0) > 0.01

    if provider == "groq":
        from pipecat.services.groq.tts import GroqTTSService
        return GroqTTSService(
            api_key=os.getenv("GROQ_API_KEY"),
            voice_id=voice_id or "Arista-PlayAI",
            model_name=voice_config.get("model", "playai-tts"),
            sample_rate=48000,
        )

    if provider == "cartesia":
        from pipecat.services.cartesia.tts import CartesiaTTSService
        kwargs = {
            "api_key": os.getenv("CARTESIA_API_KEY"),
            "voice_id": voice_id or "bec003e2-3cb3-429c-8468-206a393c67ad",  # Parvati (Hindi female) default
            "model": voice_config.get("model", "sonic-3"),
        }
        if speed_changed:
            # Cartesia speed: -1.0 (slow) to 1.0 (fast); map our 0.5-2.0 range.
            cartesia_speed = max(-1.0, min(1.0, (speed - 1.0)))
            kwargs["params"] = CartesiaTTSService.InputParams(speed=cartesia_speed)
        return CartesiaTTSService(**kwargs)

    if provider == "sarvam":
        from pipecat.services.sarvam.tts import SarvamTTSService
        lang_code = voice_config.get("language") or "hi-IN"
        lang_enum = sarvam_lang_to_enum(lang_code)
        settings_kwargs = {"language": lang_enum}
        if speed_changed:
            settings_kwargs["pace"] = max(0.3, min(3.0, speed))
        return SarvamTTSService(
            api_key=os.getenv("SARVAM_API"),
            voice_id=voice_id or "anushka",
            model=voice_config.get("model", "bulbul:v2"),
            sample_rate=24000,
            settings=SarvamTTSService.Settings(**settings_kwargs),
        )

    if provider == "elevenlabs":
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
        return ElevenLabsTTSService(
            api_key=os.getenv("ELEVENLABS_API_KEY"),
            voice_id=voice_id or "21m00Tcm4TlvDq8ikWAM",  # Rachel default
            model=voice_config.get("model", "eleven_flash_v2_5"),
        )

    if provider in ("google", "gemini"):
        # Pipecat's GeminiTTSService requires a service-account JSON via
        # `credentials` (not the AIzaSy... API key).
        gcreds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
        if not gcreds:
            raise RuntimeError(
                "Google TTS requires a service-account JSON, not an API key. "
                "Set GOOGLE_APPLICATION_CREDENTIALS_JSON env var or use a different provider."
            )
        from pipecat.services.google.tts import GeminiTTSService
        return GeminiTTSService(
            credentials=gcreds,
            voice_id=voice_id or "Kore",
            model=voice_config.get("model", "gemini-2.5-flash-preview-tts"),
            sample_rate=24000,
        )

    from pipecat.services.deepgram.tts import DeepgramTTSService
    kwargs = {"api_key": os.getenv("DEEPGRAM_API_KEY")}
    if voice_id:
        kwargs["voice"] = voice_id
    return DeepgramTTSService(**kwargs)


# --------------- Main bot entry point --------------- #

async def run_bot(
    transport: BaseTransport,
    handle_sigint: bool,
    call_id: str,
    agent_config: dict,
    dynamic_variables: dict,
    aiohttp_session: aiohttp.ClientSession,
    call_uuid: str = "",
):
    """Build and run the Pipecat pipeline with the given agent configuration."""

    stt_config = agent_config.get("stt_config", {}) or {}
    llm_config = agent_config.get("llm_config", {}) or {}
    voice_config = agent_config.get("voice_config", {}) or {}
    first_message = agent_config.get("first_message") or "Hello! How can I help you today?"
    first_message_mode = agent_config.get("first_message_mode") or "agent-speaks-first"
    sys_prompt = llm_config.get("system_prompt") or "You are a helpful voice assistant."

    # Apply dynamic variable substitution
    for k, v in (dynamic_variables or {}).items():
        sys_prompt = sys_prompt.replace(f"{{{{{k}}}}}", str(v))
        first_message = first_message.replace(f"{{{{{k}}}}}", str(v))

    # Replace any LEFTOVER {{...}} placeholders so test calls don't read them
    # aloud or cause the LLM to hallucinate. Common keys get sensible defaults;
    # everything else falls back to a generic word.
    DEFAULTS = {
        "brand_name": "our company",
        "company_name": "our company",
        "customer_name": "the customer",
        "name": "the customer",
        "full_name": "the customer",
        "first_name": "there",
        "product_name": "your order",
        "order_id": "your order",
        "order_amount": "the amount",
        "delivery_address": "your address",
        "delivery_date": "the scheduled date",
        "order_date": "recently",
    }

    def _fill(text: str) -> str:
        return re.sub(r"\{\{(\w+)\}\}", lambda m: DEFAULTS.get(m.group(1), "[unknown]"), text)

    sys_prompt = _fill(sys_prompt)
    first_message = _fill(first_message)

    # Load tools once — used both for the language_change auto-config and
    # for the LLM tool registration below.
    agent_id = agent_config.get("id", "")
    agent_tools = get_agent_tools(agent_id) if agent_id else []

    # Multilingual switch: if the agent has a language_change tool, set Sarvam
    # STT to auto-detect ("unknown") so the caller can speak any allowed
    # language. Also append a system-prompt hint telling the LLM how to use it.
    lang_change_tool = next(
        (t for t in agent_tools if (t.get("type") or "").lower() == "language_change"),
        None,
    )
    if lang_change_tool and stt_config.get("provider") == "sarvam":
        if stt_config.get("language") != "unknown":
            logger.info("language_change tool detected — forcing Sarvam STT to language=unknown")
            stt_config = {**stt_config, "language": "unknown"}
    if lang_change_tool:
        allowed = ((lang_change_tool.get("parameters") or {}).get("properties") or {}) \
                   .get("language", {}).get("enum") or []
        allowed_labels = ", ".join(f"{SARVAM_LANG_LABEL.get(l, l)} ({l})" for l in allowed)
        tool_name = lang_change_tool.get("name") or "language_change"
        sys_prompt += (
            "\n\n## LANGUAGE SWITCHING\n"
            f"You can switch the conversation's spoken language at any time using the `{tool_name}` tool. "
            f"Allowed languages: {allowed_labels}.\n"
            "Call this tool whenever the caller explicitly requests another language "
            "(e.g. \"Bengali mein baat karo\", \"talk to me in Tamil\") OR when the caller "
            "consistently speaks in a different supported language. After calling the tool, "
            "always reply in that language for the rest of the call (until switched again)."
        )

    stt = build_stt(stt_config)
    llm = build_llm(llm_config)
    tts = build_tts(voice_config, aiohttp_session)

    logger.info(
        f"Pipeline: STT={stt_config.get('provider', 'deepgram')}, "
        f"LLM={llm_config.get('provider', 'groq')}:{llm_config.get('model', '')}, "
        f"TTS={voice_config.get('provider', 'deepgram')}"
    )

    # Register the agent's tools as LLM-callable functions.
    tools_schema = None
    if agent_tools:
        from pipecat.adapters.schemas.tools_schema import ToolsSchema
        from pipecat.adapters.schemas.function_schema import FunctionSchema

        fn_schemas = []
        for t in agent_tools:
            params = t.get("parameters") or {}
            fn_schemas.append(FunctionSchema(
                name=t["name"],
                description=t.get("description") or "",
                properties=params.get("properties", {}) or {},
                required=params.get("required", []) or [],
            ))
        tools_schema = ToolsSchema(standard_tools=fn_schemas)

        def _extract_path(obj, path: str):
            """Walk a dot-separated path (e.g. 'slots.0.doctor_name') through nested dicts/lists."""
            if not path or obj is None:
                return None
            cur = obj
            for p in path.split("."):
                if isinstance(cur, dict):
                    cur = cur.get(p)
                elif isinstance(cur, list):
                    try:
                        cur = cur[int(p)]
                    except (ValueError, IndexError):
                        return None
                else:
                    return None
                if cur is None:
                    return None
            return cur

        # Captured by tool handlers below to push frames into the pipeline.
        _task_ref: dict = {}

        async def _speak_exec_msg(tool: dict):
            msg = (tool.get("execution_message") or "").strip()
            if not msg:
                return
            tref = _task_ref.get("task")
            if tref:
                try:
                    await tref.queue_frame(TTSSpeakFrame(text=msg))
                except Exception as e:
                    logger.warning(f"Could not speak execution_message for {tool.get('name')}: {e}")

        def _make_webhook_handler(tool: dict):
            name = tool["name"]
            url = tool.get("webhook_url") or ""
            method = (tool.get("http_method") or "POST").upper()
            timeout_secs = (tool.get("timeout_ms") or 120000) / 1000.0
            extra_headers = tool.get("headers") or {}
            exec_msg = (tool.get("execution_message") or "").strip()
            resp_vars = tool.get("response_variables") or {}

            async def handler(params):
                args = getattr(params, "arguments", {}) or {}
                logger.info(f"Tool call: {name} [{method}] ({args})")

                if exec_msg:
                    try:
                        tref = _task_ref.get("task")
                        if tref:
                            await tref.queue_frame(TTSSpeakFrame(text=exec_msg))
                    except Exception as e:
                        logger.warning(f"Could not speak execution_message for {name}: {e}")

                headers = {"Content-Type": "application/json", **extra_headers}
                req_kwargs = {"headers": headers, "timeout": aiohttp.ClientTimeout(total=timeout_secs)}
                if method in ("GET", "DELETE"):
                    req_kwargs["params"] = {k: str(v) for k, v in args.items()}
                else:
                    req_kwargs["json"] = args

                try:
                    async with aiohttp_session.request(method, url, **req_kwargs) as resp:
                        text_body = await resp.text()
                        try:
                            result = json.loads(text_body) if text_body else {}
                        except Exception:
                            result = {"status": "ok" if resp.status < 400 else "error", "raw": text_body}
                        if resp.status >= 400:
                            result = {
                                "status": "error",
                                "http_status": resp.status,
                                **(result if isinstance(result, dict) else {"raw": result}),
                            }
                except Exception as e:
                    logger.warning(f"Tool {name} failed: {e}")
                    result = {"status": "error", "error": str(e)}

                # Retell-style response variable extraction — prepend the named
                # values to the result so the LLM can reference them by short name.
                if resp_vars and isinstance(result, dict):
                    extracted = {}
                    for var_name, json_path in resp_vars.items():
                        val = _extract_path(result, json_path)
                        if val is not None:
                            extracted[var_name] = val
                    if extracted:
                        result = {**extracted, **result}

                logger.info(f"Tool {name} -> {str(result)[:200]}")
                await params.result_callback(result)

            return handler

        def _make_end_call_handler(tool: dict):
            async def handler(params):
                args = getattr(params, "arguments", {}) or {}
                logger.info(f"Tool call: end_call({args})")
                await _speak_exec_msg(tool)
                await params.result_callback({"status": "ending_call"})

                # Give the LLM/TTS ~2s to speak the closing line before tearing down.
                async def _delayed_end():
                    await asyncio.sleep(2.0)
                    task = _task_ref.get("task")
                    if task:
                        try:
                            await task.queue_frame(EndFrame())
                        except Exception as e:
                            logger.warning(f"end_call: failed to push EndFrame: {e}")

                asyncio.create_task(_delayed_end())

            return handler

        def _make_language_change_handler(tool: dict):
            """Built-in handler for tool type=language_change.

            Reads the requested BCP-47 language code, validates it against the
            tool's allowed enum, then pushes a TTSUpdateSettingsFrame so the
            Sarvam TTS WebSocket reconnects with the new target language.
            """
            allowed = set(
                ((tool.get("parameters") or {}).get("properties") or {})
                .get("language", {}).get("enum") or []
            )

            async def handler(params):
                args = getattr(params, "arguments", {}) or {}
                target = (args.get("language") or "").strip()
                logger.info(f"Tool call: language_change(language={target}, allowed={sorted(allowed)})")

                if not target:
                    await params.result_callback({"status": "error", "error": "missing 'language' argument"})
                    return
                if allowed and target not in allowed:
                    await params.result_callback({
                        "status": "error",
                        "error": f"language '{target}' is not allowed for this tool",
                        "allowed": sorted(allowed),
                    })
                    return

                await _speak_exec_msg(tool)

                tref = _task_ref.get("task")
                if tref:
                    try:
                        lang_enum = sarvam_lang_to_enum(target)
                        await tref.queue_frame(
                            TTSUpdateSettingsFrame(settings={"language": lang_enum})
                        )
                    except Exception as e:
                        logger.warning(f"language_change: failed to push TTSUpdateSettingsFrame: {e}")
                        await params.result_callback({"status": "error", "error": str(e)})
                        return

                label = SARVAM_LANG_LABEL.get(target, target)
                await params.result_callback({
                    "status": "success",
                    "language": target,
                    "instruction": f"From now on, reply in {label} until switched again.",
                })

            return handler

        # Per-tool registration with try/except — a single bad tool must not
        # break the agent. Failed tools are also pruned from the advertised
        # schema so the LLM doesn't try to call them.
        registered_count = 0
        for t in agent_tools:
            ttype = (t.get("type") or "function").lower()
            try:
                if ttype == "end_call":
                    llm.register_function(t["name"], _make_end_call_handler(t))
                elif ttype == "language_change":
                    llm.register_function(t["name"], _make_language_change_handler(t))
                else:
                    if not t.get("webhook_url"):
                        logger.warning(f"Tool {t['name']} has no webhook_url — skipping registration")
                        continue
                    llm.register_function(t["name"], _make_webhook_handler(t))
                registered_count += 1
            except Exception as e:
                logger.warning(f"Failed to register tool {t.get('name')}: {e}")
                tools_schema.standard_tools = [
                    f for f in (tools_schema.standard_tools or []) if f.name != t.get("name")
                ]

        logger.info(f"Registered {registered_count}/{len(agent_tools)} tools with LLM")

    messages = [{"role": "system", "content": sys_prompt}]

    # Production-grade turn detection for telephony (echo + background voice):
    #
    #   1. AlwaysUserMuteStrategy — while the bot is speaking, user-mic input
    #      is DROPPED before VAD/STT see it. This kills the telephony echo
    #      loop where the bot's own TTS leaks back into the mic and triggers
    #      a false "user started speaking" interruption.
    #
    #   2. MinWordsUserTurnStartStrategy(min_words=2) — a user turn only opens
    #      after STT has transcribed >=2 actual words. Pure VAD activations
    #      (coughs, "uh-huh", babbling kids in the background) don't produce
    #      real words → no false turn start.
    #
    #   3. SpeechTimeoutUserTurnStopStrategy(0.5s) — once a real turn has
    #      started, 500ms of silence ends it.
    #
    # Trade-off: caller can no longer barge in with a single word while the
    # bot is speaking. For outbound automated calls this is the right trade —
    # echo false-interrupts were destroying calls. Real interruption ("wait
    # stop") still works because that's 2 words.
    from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
    from pipecat.turns.user_turn_strategies import UserTurnStrategies
    from pipecat.turns.user_start.min_words_user_turn_start_strategy import MinWordsUserTurnStartStrategy
    from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import SpeechTimeoutUserTurnStopStrategy
    from pipecat.turns.user_mute import AlwaysUserMuteStrategy

    context = LLMContext(messages, tools=tools_schema) if tools_schema else LLMContext(messages)
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[MinWordsUserTurnStartStrategy(min_words=2, use_interim=True)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.5)],
            ),
            user_mute_strategies=[AlwaysUserMuteStrategy()],
        ),
    )

    # Strips any function-call text the LLM might emit as plain text before
    # it reaches TTS (see FunctionTextStripperProcessor docstring).
    function_text_stripper = FunctionTextStripperProcessor()

    pipeline = Pipeline([
        transport.input(),
        stt,
        context_aggregator.user(),
        llm,
        function_text_stripper,
        tts,
        transport.output(),
        context_aggregator.assistant(),
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=24000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    if agent_tools:
        _task_ref["task"] = task

    # Transcript collection
    transcript_entries: list[dict] = []
    call_start_ts = int(time.time() * 1000)
    disconnect_handled = False  # guard against double disconnect

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        if first_message_mode == "agent-speaks-first" and first_message:
            await task.queue_frames([TTSSpeakFrame(text=first_message)])
        # Update call status in background (non-blocking)
        if call_id:
            import threading
            threading.Thread(
                target=update_call_status,
                args=(call_id, {
                    "status": "in_progress",
                    "call_status": "ongoing",
                    "start_timestamp": call_start_ts,
                }),
                daemon=True,
            ).start()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        nonlocal disconnect_handled
        if disconnect_handled:
            logger.debug("Disconnect already handled, skipping duplicate")
            return
        disconnect_handled = True

        logger.info("Client disconnected — ending pipeline")

        for msg in context.messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                transcript_entries.append({
                    "role": "user" if role == "user" else "agent",
                    "content": content,
                })

        if call_id:
            end_ts = int(time.time() * 1000)
            duration_ms = end_ts - call_start_ts

            transcript_text = "\n".join(
                f"{e['role']}: {e['content']}" for e in transcript_entries
            ) if transcript_entries else None

            payload = {
                "status": "completed",
                "call_status": "ended",
                "end_timestamp": end_ts,
                "duration_ms": duration_ms,
            }
            if transcript_entries:
                payload["transcript_object"] = transcript_entries
            if transcript_text:
                payload["transcript"] = transcript_text

            logger.info(
                f"Call {call_id} ended. Duration: {duration_ms // 1000}s. "
                f"Transcript entries: {len(transcript_entries)}"
            )

            import threading

            def _save_and_post_call():
                update_call_status(call_id, payload)
                trigger_post_call(call_id)

            threading.Thread(target=_save_and_post_call, daemon=True).start()

        await task.cancel()

    runner = PipelineRunner(handle_sigint=handle_sigint)
    await runner.run(task)


async def bot(
    runner_args: RunnerArguments,
    call_id: str = "",
    stream_id: str = "",
    agent_id: str = "",
    dynamic_variables: dict = None,
    call_uuid: str = "",
):
    """Main bot entry point called from server.py."""

    logger.info(f"Bot starting — call_id={call_id}, stream_id={stream_id}, agent_id={agent_id}, call_uuid={call_uuid}")

    agent_config = get_agent_config(agent_id)
    if not agent_config:
        logger.warning("No agent config loaded — using default pipeline settings")

    serializer = VobizFrameSerializer(
        stream_id=stream_id,
        call_id=call_id,
        auth_id=os.getenv("VOBIZ_AUTH_ID", ""),
        auth_token=os.getenv("VOBIZ_AUTH_TOKEN", ""),
        params=VobizFrameSerializer.InputParams(
            vobiz_sample_rate=8000,
            sample_rate=None,
            auto_hang_up=True,
        ),
    )

    from pipecat.audio.vad.vad_analyzer import VADParams
    transport = FastAPIWebsocketTransport(
        websocket=runner_args.websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=serializer,
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(
                    confidence=0.85,    # higher bar — rejects background voices/echo
                    start_secs=0.4,     # 400ms sustained voice before counting as speech start
                    stop_secs=0.5,      # 500ms of silence to end a turn
                    min_volume=0.75,    # ignore quieter background noise
                ),
            ),
        ),
    )

    await run_bot(
        transport=transport,
        handle_sigint=runner_args.handle_sigint,
        call_id=call_id,
        agent_config=agent_config,
        dynamic_variables=dynamic_variables or {},
        aiohttp_session=get_shared_session(),
        call_uuid=call_uuid,
    )
