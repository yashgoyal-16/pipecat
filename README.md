# Pipecat Voice Agent

A production voice-agent worker built on [Pipecat](https://github.com/pipecat-ai/pipecat). It runs outbound phone calls over the **Vobiz** telephony provider, streams audio through a real-time STT → LLM → TTS pipeline, and persists call state and transcripts to **Supabase**. Agent configuration (system prompt, voice, model, tools) is dynamic — fetched per-call from the database, so a single deployed worker can host many distinct agents.

This repo contains the worker only (`server.py` + `bot.py`). The dashboard, edge functions, and database schema live separately.

---

## Architecture

```
┌────────────────────┐    POST /start         ┌──────────────────────────┐
│  Dashboard /       │ ─────────────────────► │   FastAPI server.py      │
│  Edge function     │                        │   (this worker)          │
└────────────────────┘                        │                          │
                                              │  • makes Vobiz REST call │
                                              │  • inserts `calls` row   │
                                              └──────────┬───────────────┘
                                                         │ POST /Call
                                                         ▼
                                              ┌──────────────────────────┐
                                              │   Vobiz Telephony        │
                                              │   (PSTN dial-out)        │
                                              └──────────┬───────────────┘
                                                         │ callee answers
                                       GET /answer ◄─────┘
                                              │
                                              │  returns XML:
                                              │    <Record callback=…>
                                              │    <Stream ws=wss://…>
                                              ▼
                                              ┌──────────────────────────┐
                                              │   WebSocket /voice/ws    │
                                              │   (mulaw 8kHz bidi)      │
                                              └──────────┬───────────────┘
                                                         │
                                                         ▼
                  ┌──────────────────────────────────────────────────────┐
                  │                Pipecat Pipeline (bot.py)             │
                  │                                                      │
                  │  transport.in ─► STT ─► UserAggregator               │
                  │                          │                           │
                  │                          ▼                           │
                  │              LLM (Groq / OpenAI / Gemini / OR)       │
                  │              + tools schema  ──► webhook handlers    │
                  │                          │                           │
                  │                          ▼                           │
                  │              FunctionTextStripper                    │
                  │                          │                           │
                  │                          ▼                           │
                  │              TTS (Deepgram / Cartesia / Sarvam /     │
                  │                   ElevenLabs / Gemini)               │
                  │                          │                           │
                  │                          ▼                           │
                  │                  transport.out                       │
                  └──────────────────────────────────────────────────────┘
                                              │
                              call ends       │     /webhook/call-event
                                              ▼            (Vobiz hangup)
                                  ┌──────────────────────┐
                                  │   Supabase           │
                                  │   • calls (status,   │
                                  │     transcript,      │
                                  │     duration, …)     │
                                  │   • Storage:         │
                                  │     recordings/…wav  │
                                  └──────────────────────┘
```

### Two-process model

| Process       | Role                                                                                    |
|---------------|-----------------------------------------------------------------------------------------|
| `server.py`   | FastAPI HTTP + WebSocket server. Talks to Vobiz REST, accepts call lifecycle webhooks, hosts the WebSocket the bot pipeline runs on. |
| `bot.py`      | Pipecat pipeline factory. Loads agent config from Supabase, wires up STT/LLM/TTS, registers tools, runs the pipeline for a single call. |

`server.py` imports `bot.bot` and calls it per WebSocket connection. They run in the same Python process; the split is purely structural.

---

## End-to-end call flow

1. **`POST /start`** — dashboard or scheduler calls this with `{ phone_number, agent_id, call_id?, dynamic_variables? }`.
   - If `call_id` is absent, a row is inserted into Supabase `calls`.
   - Vobiz REST API is invoked with `answer_url` and `hangup_url` pointing back at this worker.
   - The internal `call_id` ↔ Vobiz `call_uuid` mapping is persisted so later webhooks can find the row.

2. **`POST /answer`** — Vobiz hits this when the callee picks up. The worker returns XML:
   - A `<Record>` element that triggers `/recording-ready` later with the WAV file URL.
   - A `<Stream>` element that opens `wss://<host>/voice/ws?body=<base64-json>`, where `body` carries `agent_id`, `call_id`, and any `dynamic_variables` through to the bot.

3. **`WebSocket /voice/ws`** — first frame is Vobiz's `start` event; we capture `streamId` and `callId`, then hand off to `bot.bot()`. The pipeline runs until either side disconnects.

4. **`POST /webhook/call-event`** — Vobiz fires this on Ring / StartApp / Hangup. On Hangup the worker:
   - Updates the `calls` row (status, duration, disconnect reason).
   - If the call was no-answer/busy, increments `retry_count` and reschedules up to 3 retries.
   - Spawns the call-dispatcher edge function in the background to refill the freed concurrency slot. (Note: post-call analysis is fired separately from `bot.py`'s disconnect handler — that's authoritative for answered calls.)

5. **`POST /recording-ready`** — Vobiz delivers the final WAV. The worker downloads it (auth'd), uploads to Supabase Storage `recordings/<call_id>/recording.wav`, generates a 30-day signed URL, and writes it back to `calls.recording_url`. A local backup copy is saved under `recordings/` on disk.

6. **`POST /hangup`** — manual force-end. Issues `DELETE` to the Vobiz REST call resource and marks the row completed.

---

## Pipecat pipeline (bot.py)

The pipeline is rebuilt per call from the agent's config row:

```python
Pipeline([
    transport.input(),         # mulaw 8kHz from Vobiz
    stt,                       # Deepgram / Sarvam / ElevenLabs / Groq
    context_aggregator.user(),
    llm,                       # Groq / OpenAI / Gemini / OpenRouter
    function_text_stripper,    # scrub LLM-as-text tool calls
    tts,                       # Deepgram / Cartesia / Sarvam / ElevenLabs / Gemini
    transport.output(),        # 24kHz back to Vobiz
    context_aggregator.assistant(),
])
```

### Notable pieces

- **`FunctionTextStripperProcessor`** — some LLMs (notably Groq's llama-3.1) emit tool calls as plain text instead of structured `tool_calls`. Without filtering, TTS would read `(function=check_slot>{...})` aloud. This processor sits between the LLM and TTS with a streaming hold-back buffer that scrubs complete patterns and holds partial ones until the closer arrives.

- **Turn detection tuned for telephony** — three strategies stacked to survive PSTN echo and background voices:
  1. `AlwaysUserMuteStrategy` — drops user audio while the bot is speaking. Kills the echo loop where the bot's own TTS leaks back through the PSTN and trips VAD.
  2. `MinWordsUserTurnStartStrategy(min_words=2)` — a turn only opens after STT transcribes ≥2 real words. Coughs and background chatter never produce ≥2 words.
  3. `SpeechTimeoutUserTurnStopStrategy(0.5s)` — once a turn is open, 500ms of silence closes it.

  Trade-off: callers can't barge in with a single word while the bot is speaking. For outbound automated calls this is the right trade — echo false-interrupts were destroying calls. Real interruption ("wait stop") still works.

- **Dynamic tools** — agents have a many-to-many `agent_tools` join to a `tools` table. Three built-in tool types are recognized; everything else is treated as a webhook tool:

  | `type`             | Handler                                                                                  |
  |--------------------|------------------------------------------------------------------------------------------|
  | `end_call`         | Speaks the configured closing line, waits 2s for TTS to flush, pushes `EndFrame`.        |
  | `language_change`  | Validates the requested BCP-47 code against the tool's `enum`, pushes `TTSUpdateSettingsFrame` so Sarvam TTS reconnects in the new language. Also injects a system-prompt section listing allowed languages, and forces Sarvam STT to `language=unknown` (auto-detect) so the caller can speak any allowed language. |
  | (anything else)    | Webhook handler — POST/GET to `webhook_url`, optional `execution_message` spoken to the caller as filler, Retell-style `response_variables` extraction by dot-path.                       |

  Each tool registers under a try/except — a single broken tool config can't take the agent down.

- **Dynamic variable substitution** — `{{var_name}}` placeholders in `first_message` and `system_prompt` are filled from the `dynamic_variables` payload at call start. Anything leftover falls back to safe defaults (e.g. `{{customer_name}}` → "the customer") so test calls never read raw placeholders aloud.

- **Agent config cache** — `agents` and `agent_tools` rows are cached in-process with a 60-second TTL, so dashboard changes propagate within a minute without restarting the worker.

---

## Configuration

All configuration is environment-variable driven. See [`.env.example`](.env.example) for the full list. The important ones:

| Variable                        | Purpose                                                                          |
|---------------------------------|----------------------------------------------------------------------------------|
| `PUBLIC_URL`                    | Public HTTPS URL of this worker. Used to build `answer_url` / `hangup_url` / WS URL. |
| `PORT`                          | FastAPI bind port (default 7860).                                                |
| `CORS_ORIGINS`                  | Comma-separated allowed origins. Use `*` for local dev only.                     |
| `VOBIZ_AUTH_ID` / `VOBIZ_AUTH_TOKEN` | Vobiz REST credentials.                                                     |
| `VOBIZ_PHONE_NUMBER`            | Default outbound caller ID.                                                      |
| `SUPABASE_URL` / `SUPABASE_SERVICE_ROLE_KEY` | DB + Storage + edge functions.                                      |
| STT keys                        | `DEEPGRAM_API_KEY`, `SARVAM_API`, `ELEVENLABS_API_KEY`                           |
| LLM keys                        | `GROQ_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `OPEN_ROUTER`                |
| TTS keys                        | `CARTESIA_API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS_JSON` (Gemini TTS)           |

Per-agent provider choices (`stt_config`, `llm_config`, `voice_config`) are stored on the `agents` row and override the env defaults.

---

## Running locally

```bash
# Python 3.11+
python -m venv .venv
source .venv/bin/activate            # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

cp .env.example .env                 # then fill in keys
python server.py
```

The server listens on `0.0.0.0:7860` by default. For Vobiz to reach `/answer` and `/webhook/call-event` you need a publicly reachable URL — use ngrok or similar for local testing and set `PUBLIC_URL=https://<your-ngrok>.ngrok.io`.

### Triggering a test call

```bash
curl -X POST http://localhost:7860/start \
  -H 'Content-Type: application/json' \
  -d '{
    "phone_number": "+1XXXXXXXXXX",
    "agent_id": "<uuid-from-agents-table>",
    "dynamic_variables": { "customer_name": "Alex" }
  }'
```

---

## Deployment (AWS)

The worker is stateless apart from in-memory `active_calls` (call lifecycle metadata; safe to lose on restart — Supabase is authoritative). Production runs:

- **EC2** behind an ALB terminating TLS, with WebSocket support enabled on the listener.
- **PM2** as the process manager (auto-restart on crash, log rotation).
- `PUBLIC_URL` set to the ALB hostname.
- `CORS_ORIGINS` locked to the dashboard's origin.
- `.env` deployed out-of-band; never committed.

For multi-instance deployment, move `active_calls` to Redis and route webhooks through a shared store — currently a Hangup webhook arriving at a different instance than the one that took the call will still work (DB fallback by `call_uuid`), but `/active-calls` will only show per-instance state.

---

## File layout

```
pipecat-voice-agent/
├── server.py          # FastAPI HTTP + WebSocket; Vobiz orchestration
├── bot.py             # Pipecat pipeline builder + tool handlers
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Tech stack

- **Pipecat 0.0.86+** — real-time audio pipeline framework
- **FastAPI / Uvicorn** — HTTP + WebSocket
- **Vobiz** — telephony / PSTN
- **Supabase** — Postgres + Storage + Edge Functions
- **STT**: Deepgram (default), Sarvam (Indic), ElevenLabs, Groq Whisper
- **LLM**: Groq, OpenAI, Google Gemini, OpenRouter (any OpenAI-compatible model)
- **TTS**: Deepgram (default), Cartesia, Sarvam (Indic), ElevenLabs, Google Gemini
