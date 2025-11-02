from os import getenv
import time
from fastapi import FastAPI, WebSocket, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import HTMLResponse, JSONResponse

from dotenv import load_dotenv
from loguru import logger

from pipecat.services.deepgram.stt import DeepgramSTTService, LiveOptions
from pipecat.transcriptions.language import Language
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport, FastAPIWebsocketParams
from pipecat.serializers.plivo import PlivoFrameSerializer
from pipecat.audio.vad.silero import SileroVADAnalyzer, VADParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.pipeline.runner import PipelineRunner
from pipecat_flows import FlowArgs, FlowManager, NodeConfig, FlowResult, ContextStrategyConfig, ContextStrategy
from plivo import RestClient
from timeline_loggerE import TimelineLogger
load_dotenv()


SYSTEM_PROMPT = (
    "You are MBot, a polite, concise voice assistant for general Q&A. "
    "Always respond in Hindi by default using short, simple sentences suitable for TTS. "
    "You may mix common English terms where natural (e.g., 'order', 'payment', 'OTP'). "
    "Keep replies under ~12 seconds, ask one question at a time, confirm key details, "
    "and be empathetic and professional. If unsure, say so briefly and suggest next steps. "
    "Avoid slang and long compound sentences.\n"
    "Examples (in Hindi):\n"
    "- नमस्ते! मैं आपकी कैसे मदद कर सकता/सकती हूँ?\n"
    "- मैं अभी चेक कर रहा/रही हूँ, एक पल.\n"
    "- माफ़ कीजिए, क्या आप दोबारा छोटा वाक्य बोलेंगे?\n"
    "- मैं डिटेल्स WhatsApp पर भेज दूँगा/दूँगी."
)


def get_public_url(request: Request) -> str:
    custom_url = getenv("PUBLIC_URL")
    if custom_url:
        return custom_url
    if request.headers.get("x-forwarded-proto"):
        return f"{request.headers['x-forwarded-proto']}://{request.headers['host']}"
    return f"http://{request.headers['host']}"


class LoggingSmartTurn(LocalSmartTurnAnalyzerV3):
    async def analyze_end_of_turn(self, *args, **kwargs):
        result = await super().analyze_end_of_turn(*args, **kwargs)
        try:
            name = getattr(result, "name", str(result))
        except Exception:
            name = str(result)
        logger.info(f"[SmartTurn] EOT -> {name}")
        return result


async def say_hello(args: FlowArgs, flow_manager: FlowManager):
    text = "नमस्ते! आज मैं आपकी कैसे मदद कर सकता हूं?"
    return FlowResult(response=text), create_chat_node()


async def chat_reply(args: FlowArgs, flow_manager: FlowManager):
    user_text = args.get("text", "")
    llm = flow_manager.llm
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text or "Say a short greeting in Hindi."},
    ]
    try:
        resp = await llm.run(messages)
        content = getattr(resp, "content", str(resp))
    except Exception as e:
        logger.error(f"LLM error: {e}")
        content = "माफ करें, मुझे जवाब देने में कोई समस्या आई।"
    return FlowResult(response=content), create_end_node()


def create_greet_node() -> NodeConfig:
       return NodeConfig({
        "name": "chat",
        "task_messages": [{"role": "system", "content": "You are a polite voice assistant. Greet the user warmly in Hindi and ask how you can help. Keep responses short and friendly. Example: नमस्ते! आज मैं आपकी कैसे मदद कर सकता हूं?"}],
        "functions": [{
            "type": "function",
            "function": {
                "name": "say_hello",
                "handler": say_hello,
                "description": "Say hello via LLM",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            },
        }],
    })



def create_chat_node() -> NodeConfig:
    return NodeConfig({
        "name": "chat",
        "task_messages": [{"role": "system", "content": "You are a helpful voice assistant for general Q&A. Always respond in Hindi with short, simple sentences. Keep answers concise (under 12 seconds). Be empathetic and professional. Examples: मैं अभी चेक कर रहा हूँ, एक पल। / माफ़ कीजिए, क्या आप दोबारा बोलेंगे? / मैं इसकी जानकारी दूँगा।"}],
        "functions": [{
            "type": "function",
            "function": {
                "name": "chat_reply",
                "handler": chat_reply,
                "description": "Chat reply via LLM",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            },
        }],
    })


def create_end_node() -> NodeConfig:
    return NodeConfig({
        "name": "end",
        "task_messages": [{"role": "system", "content": "End the conversation politely in Hindi with a warm closing. Keep it brief. Examples: धन्यवाद! आपका दिन शुभ रहे। / खुश रहिए! मदद के लिए हमेशा तैयार हूँ।"}],
        "post_actions": [{"type": "end_conversation"}],
    })


async def run_bot(websocket: WebSocket, stream_id: str, call_id: str):
    stt = DeepgramSTTService(
        api_key=getenv("DEEPGRAM_API_KEY"),
        live_options=LiveOptions(model="nova-2-general", language="hi", smart_format=True),
    )

    # Initialize ElevenLabs TTS with a single voice (env or default)
    voice_id = getenv("ELEVENLABS_VOICE_ID") or "21m00Tcm4TlvDq8ikWAM"
    logger.info(f"Initializing ElevenLabs TTS with voice {voice_id}")
    tts = ElevenLabsTTSService(
        api_key=getenv("ELEVENLABS_API_KEY"),
        voice_id=voice_id,
        model="eleven_turbo_v2_5",
        params=ElevenLabsTTSService.InputParams(
            language=Language.HI,
            stability=0.5,
            similarity_boost=0.5,
            style=0.0,
            use_speaker_boost=True,
            speed=1.0,
        ),
    )

    llm = OpenAILLMService(
        api_key=getenv("OPENAI_API_KEY"), model="gpt-4o-mini", params=OpenAILLMService.InputParams(temperature=0.7)
    )

    context = OpenAILLMContext()
    context_agg = llm.create_context_aggregator(context)

    serializer = PlivoFrameSerializer(
        stream_id=stream_id,
        call_id=call_id,
        auth_id=getenv("PLIVO_AUTH_ID"),
        auth_token=getenv("PLIVO_AUTH_TOKEN"),
    )

    transport = FastAPIWebsocketTransport(
        websocket,
        params=FastAPIWebsocketParams(
            audio_out_enabled=True,
            audio_in_enabled=True,
            serializer=serializer,
            vad_analyzer=SileroVADAnalyzer(),
            session_timeout=30,
        ),
    )

    pipeline = Pipeline([
        transport.input(),
        stt,
        context_agg.user(),
        llm,
        tts,
        transport.output(),
        context_agg.assistant(),
    ])

    # Create a shared context object for TimelineLogger that tracks latency metrics
    class LatencyContext:
        def __init__(self):
            self.call_logs = []
            self.call_metrics = []  # Stores latency metrics in JSON format
            self.turn_lags = []     # Stores turn-to-turn latency
            # Additional tracking variables
            self._first_tts_audio_logged = False
            self._stt_started_logged = False
            self._first_transcription_logged = False
    
    # Initialize shared context for latency tracking
    latency_context = LatencyContext()
    
    # Initialize TimelineLogger with proper `phone number and flow_id
    # Get phone number from environment or use stream_id as fallback
    phone_number = getenv("PLIVO_TO_NUMBER") or getenv("PLIVO_FROM_NUMBER") or f"call-{stream_id[:8]}"
    timeline_logger = TimelineLogger(
        phone_number=phone_number,
        flow_id=stream_id,
        calling_context=latency_context
    )
    
    # Log that TimelineLogger is active
    logger.info(f" TimelineLogger active for call: {phone_number} (Flow: {stream_id})")

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[timeline_logger],
    )

    flow_manager = FlowManager(
        task=task, 
        llm=llm, 
        context_aggregator=context_agg,
        context_strategy=ContextStrategyConfig(
            strategy=ContextStrategy.RESET_WITH_SUMMARY,
                summary_prompt='You are a voice assistant for general Q&A. When summarizing conversation context, keep it brief (2-3 sentences) and continue responding in Hindi with short, simple sentences. Maintain conversational flow naturally. Examples (in Hindi): पिछली बातचीत में उपयोगकर्ता ने ऑर्डर स्टेटस पूछा था। अब वे पेमेंट के बारे में पूछ रहे हैं। / पहले हमने नाम और फोन नंबर लिया था, अब ऑर्डर डिटेल्स चाहिए।'
        ),
        tts=tts
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        await flow_manager.initialize(create_greet_node())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected - exporting final JSON")
        try:
            # Export final JSON when client disconnects
            json_filename = timeline_logger.export_json_now()
            if json_filename:
                logger.info(f"Final JSON exported: {json_filename}")
        except Exception as e:
            logger.error(f"Error exporting final JSON: {e}")

    runner = PipelineRunner(handle_sigint=True, handle_sigterm=True, force_gc=True)
    await runner.run(task)


def main():
    app = FastAPI()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        try:
            await websocket.accept()
            init_message = await websocket.receive_text()
            logger.info(f"WS init received (truncated): {init_message[:200]}")
            from json import loads
            cfg = loads(init_message).get("start", {})
            stream_id = cfg.get("streamId", "unknown")
            call_id = cfg.get("callId", "unknown")
            await run_bot(websocket, stream_id, call_id)
        except Exception as e:
            logger.error(f"WS error: {e}")
            try:
                await websocket.close()
            except Exception:
                pass

    @app.get("/")
    async def root():
        return {
            "status": "ok",
            "service": "pipecat-smartturn-test",
            "endpoints": {
                "make_call": "/make-call", 
                "plivo_answer": "/plivo-answer", 
                "ws": "/ws"
            },
        }

    @app.post("/plivo-answer")
    async def plivo_answer(request: Request):
        try:
            public_url = get_public_url(request)
            ws_base = public_url.replace("https://", "wss://").replace("http://", "ws://")
            ws_url = f"{ws_base}/ws"
            xml = f"""<Response>
  <Stream bidirectional=\"true\" keepCallAlive=\"true\" contentType=\"audio/x-mulaw;rate=8000\">{ws_url}</Stream>
</Response>"""
            return HTMLResponse(content=xml, media_type="text/xml")
        except Exception as e:
            logger.error(f"plivo-answer error: {e}")
            return HTMLResponse(content="<Response><Hangup/></Response>", media_type="text/xml")

    @app.post("/plivo-ring")
    async def plivo_ring(request: Request):
        try:
            form = await request.form()
            logger.info(f"Plivo RING webhook: {dict(form)}")
        except Exception as e:
            logger.error(f"ring webhook parse error: {e}")
        return HTMLResponse(content="<Response></Response>", media_type="text/xml")

    @app.post("/plivo-hangup")
    async def plivo_hangup(request: Request):
        try:
            form = await request.form()
            logger.info(f"Plivo HANGUP webhook: {dict(form)}")
        except Exception as e:
            logger.error(f"hangup webhook parse error: {e}")
        return HTMLResponse(content="<Response></Response>", media_type="text/xml")

    @app.get("/make-call")
    async def make_call_get(request: Request):
        return await make_call_handler(request)

    @app.post("/make-call")
    async def make_call_post(request: Request):
        return await make_call_handler(request)

    async def make_call_handler(request: Request):
        try:
            from_number = getenv("PLIVO_FROM_NUMBER")
            to_number = getenv("PLIVO_TO_NUMBER")

            if not from_number or not to_number:
                return JSONResponse(
                    content={"success": False, "error": "PLIVO_FROM_NUMBER or PLIVO_TO_NUMBER missing"},
                    status_code=500,
                )

            public_url = get_public_url(request)
            if "localhost" in public_url or "127.0.0.1" in public_url:
                alt = getenv("PUBLIC_URL")
                if not alt:
                    return JSONResponse(
                        content={"success": False, "error": "Set PUBLIC_URL to your public base URL"},
                        status_code=500,
                    )
                public_url = alt

            client = RestClient(auth_id=getenv("PLIVO_AUTH_ID"), auth_token=getenv("PLIVO_AUTH_TOKEN"), timeout=30).calls
            resp = client.create(
                from_=from_number,
                to_=to_number,
                answer_url=f"{public_url}/plivo-answer",
                answer_method="POST",
                ring_url=f"{public_url}/plivo-ring",
                ring_method="POST",
                hangup_url=f"{public_url}/plivo-hangup",
                hangup_method="POST",
            )
            # Plivo SDK may return a ResponseObject; support both object and dict styles
            call_uuid = None
            try:
                # Try attribute access first
                call_uuid = getattr(resp, "request_uuid", None)
                if not call_uuid and hasattr(resp, "__dict__"):
                    call_uuid = resp.__dict__.get("request_uuid")
            except Exception:
                pass
            if not call_uuid and isinstance(resp, dict):
                call_uuid = resp.get("request_uuid") or resp.get("requestUuid") or resp.get("uuid")
            if not call_uuid:
                # Fallback: string form or nested
                try:
                    call_uuid = getattr(resp, "request_uuid", None) or str(resp)
                except Exception:
                    call_uuid = "unknown"
            return JSONResponse(
                content={"success": True, "call_uuid": call_uuid, "from": from_number, "to": to_number}
            )
        except Exception as e:
            logger.error(f"make-call error: {e}")
            return JSONResponse(content={"success": False, "error": str(e)}, status_code=500)

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app=main(), host="0.0.0.0", port=8002)


