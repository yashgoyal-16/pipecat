"""server.py — Pipecat Voice Agent Server

FastAPI server that handles:
  - POST /start            — initiate outbound calls via Vobiz REST API
  - POST /answer           — return XML instructing Vobiz to stream audio to WebSocket
  - WebSocket /voice/ws    — bidirectional audio streaming with the Pipecat bot
  - POST /recording-ready  — Vobiz recording-ready callback (uploaded to Supabase Storage)
  - POST /webhook/call-event — Vobiz call lifecycle webhook (Ring / StartApp / Hangup)
  - POST /hangup           — force-end a call via Vobiz API
  - GET  /active-calls     — list active calls
  - GET  /health           — health check
"""

import asyncio
import base64
import json
import os
import urllib.parse
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import aiohttp
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger

load_dotenv(override=True)

# Pre-import pipecat modules at startup to avoid cold-import delay on first call
from bot import bot  # noqa: E402
from pipecat.runner.types import WebSocketRunnerArguments  # noqa: E402

from supabase import create_client

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
sb = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None

# Active calls tracking (in-memory; use Redis for multi-instance deployments)
active_calls: dict[str, dict] = {}

# Strong references for fire-and-forget background tasks so they aren't GC'd
# before completion (a known asyncio gotcha).
_bg_tasks: set[asyncio.Task] = set()


def _spawn_bg(coro) -> None:
    t = asyncio.create_task(coro)
    _bg_tasks.add(t)
    t.add_done_callback(_bg_tasks.discard)


# --------------- Helpers --------------- #

async def make_vobiz_call(
    session: aiohttp.ClientSession,
    to_number: str,
    from_number: str,
    answer_url: str,
    hangup_url: str | None = None,
):
    """Make an outbound call using the Vobiz REST API."""
    auth_id = os.getenv("VOBIZ_AUTH_ID")
    auth_token = os.getenv("VOBIZ_AUTH_TOKEN")

    if not auth_id or not auth_token:
        raise ValueError("Missing VOBIZ_AUTH_ID or VOBIZ_AUTH_TOKEN")

    headers = {
        "Content-Type": "application/json",
        "X-Auth-ID": auth_id,
        "X-Auth-Token": auth_token,
    }
    data = {
        "to": to_number,
        "from": from_number,
        "answer_url": answer_url,
        "answer_method": "POST",
    }
    if hangup_url:
        data["hangup_url"] = hangup_url
        data["hangup_method"] = "POST"

    url = f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/"
    logger.info(f"Vobiz API call: to={to_number}, from={from_number}")

    async with session.post(url, headers=headers, json=data) as response:
        response_text = await response.text()
        if response.status != 201:
            logger.error(f"Vobiz API error ({response.status}): {response_text}")
            raise Exception(f"Vobiz API error ({response.status}): {response_text}")

        result = json.loads(response_text)
        uuid = result.get("request_uuid") or result.get("call_uuid") or result.get("RequestUUID") or "N/A"
        logger.info(f"Vobiz call initiated: UUID={uuid}")
        return result


def get_host_and_protocol(request: Request | None = None):
    """Resolve host and protocol, prioritising PUBLIC_URL env var."""
    public_url = os.getenv("PUBLIC_URL")

    if public_url:
        if public_url.startswith("https://"):
            return public_url.replace("https://", "").rstrip("/"), "https"
        if public_url.startswith("http://"):
            return public_url.replace("http://", "").rstrip("/"), "http"
        return public_url.rstrip("/"), "https"

    if request is None:
        raise ValueError("Request object required when PUBLIC_URL is not set")

    host = request.headers.get("host")
    if not host:
        raise ValueError("Cannot determine server host")

    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    if forwarded_proto:
        protocol = forwarded_proto
    else:
        protocol = "http" if host.startswith(("localhost", "127.0.0.1")) else "https"

    return host, protocol


# --------------- FastAPI App --------------- #

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.session = aiohttp.ClientSession()
    yield
    await app.state.session.close()


app = FastAPI(lifespan=lifespan)

# CORS: comma-separated origins from env (e.g. "https://dashboard.example.com").
# Defaults to "*" for local dev; tighten in production.
_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------- POST /start --------------- #

@app.post("/start")
async def initiate_outbound_call(request: Request) -> JSONResponse:
    """Initiate an outbound call via Vobiz. Called by edge functions or the dashboard."""
    data = await request.json()

    phone_number = data.get("phone_number")
    if not phone_number:
        raise HTTPException(status_code=400, detail="Missing 'phone_number'")

    agent_id = data.get("agent_id", "")
    call_id = data.get("call_id", "")
    dynamic_variables = data.get("dynamic_variables", {})
    from_number = data.get("from_number") or os.getenv("VOBIZ_PHONE_NUMBER") or os.getenv("VOBIZ_OUTBOUND_NUMBER")

    # Pre-warm agent config cache so bot() doesn't block on Supabase later
    from bot import get_agent_config
    if agent_id:
        get_agent_config(agent_id)

    if not from_number:
        raise HTTPException(status_code=400, detail="No from_number provided and VOBIZ_PHONE_NUMBER not set")

    # If no call_id provided, create a call record in Supabase
    if not call_id and sb:
        try:
            org_id = None
            if agent_id:
                agent_resp = sb.table("agents").select("org_id").eq("id", agent_id).single().execute()
                org_id = agent_resp.data.get("org_id") if agent_resp.data else None

            call_resp = sb.table("calls").insert({
                "org_id": org_id,
                "agent_id": agent_id or None,
                "contact_number": phone_number,
                "from_number": from_number,
                "call_status": "queued",
                "direction": "outbound",
            }).execute()
            if call_resp.data:
                call_id = call_resp.data[0]["id"]
                logger.info(f"Created call record: {call_id}")
        except Exception as e:
            logger.warning(f"Could not create call record: {e}")

    # Build answer URL with metadata
    host, protocol = get_host_and_protocol(request)
    body_data = {
        "agent_id": agent_id,
        "call_id": call_id,
        "dynamic_variables": dynamic_variables,
    }
    body_encoded = urllib.parse.quote(json.dumps(body_data))
    answer_url = f"{protocol}://{host}/answer?body_data={body_encoded}"
    hangup_url = f"{protocol}://{host}/webhook/call-event"

    try:
        call_result = await make_vobiz_call(
            session=request.app.state.session,
            to_number=phone_number,
            from_number=from_number,
            answer_url=answer_url,
            hangup_url=hangup_url,
        )
        call_uuid = call_result.get("request_uuid") or call_result.get("call_uuid") or call_result.get("RequestUUID") or ""

        # Store Vobiz UUID in the DB so webhook can find this call later
        if call_id and call_uuid and sb:
            try:
                sb.table("calls").update({"call_id": call_uuid}).eq("id", call_id).execute()
            except Exception as e:
                logger.warning(f"Could not persist call_uuid {call_uuid}: {e}")

        active_calls[call_uuid] = {
            "status": "initiated",
            "call_id": call_id,
            "agent_id": agent_id,
            "started_at": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to initiate call: {e}")
        if call_id and sb:
            try:
                sb.table("calls").update({
                    "call_status": "failed",
                    "status": "failed",
                    "disconnect_reason": str(e),
                }).eq("id", call_id).execute()
            except Exception as inner:
                logger.warning(f"Could not mark call {call_id} failed: {inner}")
        raise HTTPException(status_code=500, detail=f"Failed to initiate call: {str(e)}")

    return JSONResponse({
        "call_uuid": call_uuid,
        "call_id": call_id,
        "status": "call_initiated",
        "phone_number": phone_number,
    })


# --------------- POST /answer --------------- #

@app.api_route("/answer", methods=["GET", "POST"])
async def get_answer_xml(
    request: Request,
    CallUUID: str = Query(None),
    body_data: str = Query(None),
) -> HTMLResponse:
    """Return XML telling Vobiz to start recording and stream audio to our WebSocket."""

    parsed_body_data = {}
    if body_data:
        try:
            parsed_body_data = json.loads(body_data)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse body_data: {body_data}")

    host, protocol = get_host_and_protocol(request)

    query_params = []
    if parsed_body_data:
        body_json = json.dumps(parsed_body_data)
        body_b64 = base64.b64encode(body_json.encode("utf-8")).decode("utf-8")
        query_params.append(f"body={body_b64}")

    ws_url = f"wss://{host}/voice/ws"
    if query_params:
        ws_url = f"{ws_url}?{'&'.join(query_params)}"

    record_element = f"""
    <Record fileFormat="wav" maxLength="3600" recordSession="true" callbackUrl="{protocol}://{host}/recording-ready" callbackMethod="POST">
    </Record>"""

    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
{record_element}
    <Stream bidirectional="true" audioTrack="inbound" contentType="audio/x-mulaw;rate=8000" keepCallAlive="true">
        {ws_url}
    </Stream>
</Response>"""

    logger.info(f"Answer XML — WebSocket URL: {ws_url}")
    return HTMLResponse(content=xml_content, media_type="application/xml")


# --------------- Recording callback --------------- #

@app.api_route("/recording-ready", methods=["GET", "POST"])
async def recording_ready(request: Request) -> HTMLResponse:
    """Called by Vobiz when the call recording is ready to download."""
    data = await request.form()

    recording_url = data.get("RecordUrl")
    recording_id = data.get("RecordingID")
    call_uuid = data.get("CallUUID")

    logger.info(f"Recording ready: UUID={call_uuid}, ID={recording_id}")

    if not (recording_url and recording_id and sb):
        return HTMLResponse(content="<Response></Response>", media_type="application/xml")

    try:
        auth_id = os.getenv("VOBIZ_AUTH_ID")
        auth_token = os.getenv("VOBIZ_AUTH_TOKEN")
        headers = {"X-Auth-ID": auth_id, "X-Auth-Token": auth_token}

        # Resolve internal call_id BEFORE downloading audio.
        # Vobiz typically sends /recording-ready AFTER the WebSocket has closed,
        # so active_calls is usually empty by then — fall back to DB lookup.
        internal_call_id = None
        if call_uuid and call_uuid in active_calls:
            internal_call_id = active_calls[call_uuid].get("call_id")
        if not internal_call_id and call_uuid:
            try:
                resp = sb.table("calls").select("id").eq("call_id", call_uuid).limit(1).execute()
                if resp.data:
                    internal_call_id = resp.data[0]["id"]
                    logger.info(f"Recovered call_id {internal_call_id} via DB lookup for {call_uuid}")
            except Exception as e:
                logger.warning(f"DB lookup for {call_uuid} failed: {e}")

        session = request.app.state.session
        async with session.get(recording_url, headers=headers) as resp:
            if resp.status != 200:
                logger.warning(f"Failed to download recording: HTTP {resp.status}")
                return HTMLResponse(content="<Response></Response>", media_type="application/xml")

            audio_data = await resp.read()

            if internal_call_id:
                try:
                    sb.storage.from_("recordings").upload(
                        f"{internal_call_id}/recording.wav",
                        audio_data,
                        {"content-type": "audio/wav"},
                    )
                    logger.info(f"Uploaded recording for call {internal_call_id}")
                    try:
                        signed = sb.storage.from_("recordings").create_signed_url(
                            f"{internal_call_id}/recording.wav", 3600 * 24 * 30
                        )
                        signed_url = signed.get("signedURL") or signed.get("signedUrl")
                        if signed_url:
                            sb.table("calls").update({"recording_url": signed_url}).eq("id", internal_call_id).execute()
                    except Exception as e:
                        logger.warning(f"Failed to persist recording_url: {e}")
                except Exception as e:
                    logger.warning(f"Failed to upload recording to Supabase: {e}")
            else:
                logger.warning(f"No internal call_id for Vobiz UUID {call_uuid} — recording saved locally only")

            os.makedirs("recordings", exist_ok=True)
            with open(f"recordings/{recording_id}.wav", "wb") as f:
                f.write(audio_data)
            logger.info(f"Saved recording locally: recordings/{recording_id}.wav")
    except Exception as e:
        logger.error(f"Error handling recording: {e}")

    return HTMLResponse(content="<Response></Response>", media_type="application/xml")


# --------------- Hangup --------------- #

@app.post("/hangup")
async def hangup_call(request: Request) -> JSONResponse:
    """Force-end a call via Vobiz API. Called by edge functions for force-end."""
    data = await request.json()
    call_uuid = data.get("call_uuid")
    call_id = data.get("call_id")

    if not call_uuid and call_id:
        for uuid, info in active_calls.items():
            if info.get("call_id") == call_id:
                call_uuid = uuid
                break

    if not call_uuid:
        raise HTTPException(status_code=404, detail="Call not found")

    auth_id = os.getenv("VOBIZ_AUTH_ID")
    auth_token = os.getenv("VOBIZ_AUTH_TOKEN")

    vobiz_url = f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/{call_uuid}/"
    headers = {"X-Auth-ID": auth_id, "X-Auth-Token": auth_token}

    session = request.app.state.session
    async with session.delete(vobiz_url, headers=headers) as resp:
        if resp.status in (200, 204):
            if call_id and sb:
                try:
                    sb.table("calls").update({
                        "call_status": "ended",
                        "status": "completed",
                        "disconnect_reason": "api_force_ended",
                    }).eq("id", call_id).execute()
                except Exception as e:
                    logger.warning(f"Could not mark call {call_id} ended: {e}")
            return JSONResponse({"status": "ended", "call_uuid": call_uuid})

        response_text = await resp.text()
        raise HTTPException(status_code=resp.status, detail=f"Hangup failed: {response_text}")


# --------------- Vobiz Call Event Webhook --------------- #

async def trigger_dispatcher(session: aiohttp.ClientSession):
    """Fire-and-forget call to call-dispatcher edge function to refill slots."""
    try:
        await session.post(
            f"{SUPABASE_URL}/functions/v1/call-dispatcher",
            headers={"Content-Type": "application/json"},
            json={},
            timeout=aiohttp.ClientTimeout(total=10),
        )
        logger.info("Dispatcher triggered for slot refill")
    except Exception as e:
        logger.warning(f"Failed to trigger dispatcher: {e}")


@app.api_route("/webhook/call-event", methods=["GET", "POST"])
async def vobiz_call_event(request: Request):
    """Receives Vobiz call lifecycle webhooks: Ring, StartApp, Hangup.

    On Hangup: updates call status in Supabase and triggers the dispatcher
    to refill the freed slot. Post-call analysis is fired by bot.py's
    on_client_disconnected handler (authoritative for answered calls).
    """
    content_type = request.headers.get("content-type", "")
    if "form" in content_type:
        form = await request.form()
        data = {k: str(v) for k, v in form.items()}
    else:
        data = await request.json() if content_type else {}

    event = data.get("Event", "")
    call_uuid = data.get("CallUUID", "")
    duration = data.get("Duration", "")
    hangup_cause = data.get("HangupCause", "")
    call_status = data.get("CallStatus", "")

    # When hit by hangup_url, Vobiz may omit Event — treat absence as implicit
    # hangup since hangup_url is only called when the call ends.
    if not event and (hangup_cause or call_status or duration):
        event = "Hangup"

    logger.info(f"Vobiz webhook: event={event}, uuid={call_uuid}, cause={hangup_cause}, status={call_status}")

    if not call_uuid:
        return JSONResponse({"status": "ignored", "reason": "no CallUUID"})

    internal_call_id = None
    if call_uuid in active_calls:
        internal_call_id = active_calls[call_uuid].get("call_id")

    if not internal_call_id and sb:
        try:
            resp = sb.table("calls").select("id, batch_call_id, call_status").eq("call_id", call_uuid).limit(1).execute()
            if resp.data:
                internal_call_id = resp.data[0]["id"]
        except Exception as e:
            logger.warning(f"DB lookup for {call_uuid} failed: {e}")

    if event == "Ring":
        logger.info(f"Call {call_uuid} ringing")

    elif event == "StartApp":
        logger.info(f"Call {call_uuid} answered")

    elif event == "Hangup":
        logger.info(f"Call {call_uuid} hung up: cause={hangup_cause}, duration={duration}")

        if internal_call_id and sb:
            try:
                resp = sb.table("calls").select("call_status, batch_call_id").eq("id", internal_call_id).single().execute()
                current = resp.data

                if current and current.get("call_status") not in ("ended", "completed"):
                    duration_int = int(duration) if duration else None
                    no_answer = hangup_cause in ("NO_ANSWER", "BUSY", "ORIGINATOR_CANCEL", "NO_USER_RESPONSE")

                    if no_answer:
                        call_resp = sb.table("calls").select("retry_count").eq("id", internal_call_id).single().execute()
                        retry_count = (call_resp.data or {}).get("retry_count", 0)
                        new_retry = retry_count + 1

                        if new_retry >= 3:
                            sb.table("calls").update({
                                "call_status": "failed",
                                "status": "failed",
                                "retry_count": new_retry,
                                "disconnect_reason": hangup_cause,
                                "updated_at": datetime.now().isoformat(),
                            }).eq("id", internal_call_id).execute()

                            if current.get("batch_call_id"):
                                sb.rpc("increment_failed", {"p_batch_call_id": current["batch_call_id"]}).execute()
                        else:
                            retry_at = (datetime.now() + timedelta(seconds=30)).isoformat()
                            sb.table("calls").update({
                                "status": "pending",
                                "call_status": "pending",
                                "retry_count": new_retry,
                                "call_id": None,
                                "dispatched_at": None,
                                "scheduled_at": retry_at,
                                "disconnect_reason": hangup_cause,
                                "updated_at": datetime.now().isoformat(),
                            }).eq("id", internal_call_id).execute()
                    else:
                        sb.table("calls").update({
                            "call_status": "ended",
                            "status": "completed",
                            "end_timestamp": int(datetime.now().timestamp() * 1000),
                            "duration": duration_int,
                            "disconnect_reason": hangup_cause or "normal_hangup",
                            "updated_at": datetime.now().isoformat(),
                        }).eq("id", internal_call_id).execute()

                        if current.get("batch_call_id"):
                            sb.rpc("increment_completed", {"p_batch_call_id": current["batch_call_id"]}).execute()

                    logger.info(f"Call {internal_call_id} updated: {hangup_cause}")

            except Exception as e:
                logger.error(f"Error updating call {internal_call_id}: {e}")

        _spawn_bg(trigger_dispatcher(request.app.state.session))

    return JSONResponse({"status": "received"})


# --------------- Active calls --------------- #

@app.get("/active-calls")
async def get_active_calls() -> JSONResponse:
    """List all currently active calls."""
    calls_info = {
        call_uuid: {
            "status": call_data.get("status"),
            "call_id": call_data.get("call_id"),
            "agent_id": call_data.get("agent_id"),
            "started_at": call_data.get("started_at"),
        }
        for call_uuid, call_data in active_calls.items()
    }
    return JSONResponse({"active_calls": list(active_calls.keys()), "count": len(active_calls), "calls": calls_info})


# --------------- WebSocket handlers --------------- #

async def handle_vobiz_websocket(websocket: WebSocket, path: str, body: str | None = None):
    """Common handler for Vobiz WebSocket audio connections."""
    logger.info(f"WebSocket connection on {path}")

    try:
        await websocket.accept()
    except Exception as e:
        logger.error(f"Failed to accept WebSocket: {e}")
        raise

    # Decode body parameter (base64-encoded JSON from /answer)
    body_data = {}
    if body:
        try:
            decoded_json = base64.b64decode(body).decode("utf-8")
            body_data = json.loads(decoded_json)
        except Exception as e:
            logger.warning(f"Error decoding body: {e}")

    agent_id = body_data.get("agent_id", "")
    call_id = body_data.get("call_id", "")
    dynamic_variables = body_data.get("dynamic_variables", {})

    call_uuid = None
    stream_id = ""

    try:
        # First WebSocket message is Vobiz's "start" event
        first_msg_raw = await websocket.receive_text()
        first_msg = json.loads(first_msg_raw)

        if first_msg.get("event") == "start":
            start_data = first_msg.get("start", {})
            stream_id = start_data.get("streamId", "")
            call_uuid = start_data.get("callId", "")
            logger.info(f"Stream started: stream_id={stream_id}, call_uuid={call_uuid}")

        if call_uuid:
            if call_uuid in active_calls:
                active_calls[call_uuid]["status"] = "active"
                active_calls[call_uuid]["path"] = path
            else:
                active_calls[call_uuid] = {
                    "status": "active",
                    "call_id": call_id,
                    "agent_id": agent_id,
                    "started_at": datetime.now().isoformat(),
                    "path": path,
                }

        runner_args = WebSocketRunnerArguments(websocket=websocket)
        runner_args.handle_sigint = False

        await bot(
            runner_args,
            call_id=call_id,
            stream_id=stream_id,
            agent_id=agent_id,
            dynamic_variables=dynamic_variables,
            call_uuid=call_uuid or "",
        )

    except Exception as e:
        logger.error(f"Error in WebSocket handler: {e}")
        try:
            await websocket.close()
        except Exception:
            pass
    finally:
        if call_uuid and call_uuid in active_calls:
            del active_calls[call_uuid]
            logger.info(f"Call {call_uuid} removed from active calls")


@app.websocket("/voice/ws")
async def websocket_voice_ws(websocket: WebSocket, body: str = Query(None)):
    await handle_vobiz_websocket(websocket, "/voice/ws", body)


@app.websocket("/ws")
async def websocket_ws(websocket: WebSocket, body: str = Query(None)):
    await handle_vobiz_websocket(websocket, "/ws", body)


@app.websocket("/stream")
async def websocket_stream(websocket: WebSocket, body: str = Query(None)):
    await handle_vobiz_websocket(websocket, "/stream", body)


# --------------- Health check --------------- #

@app.get("/health")
async def health():
    return {"status": "ok", "active_calls": len(active_calls)}


# --------------- Main --------------- #

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
