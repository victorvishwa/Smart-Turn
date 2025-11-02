# smart_turn_example.py
import os
import asyncio
import aiohttp
from loguru import logger

# pip install pipecat-ai pipecat-ai-flows loguru aiohttp
from pipecat.audio.turn.smart_turn.fal_smart_turn import FalSmartTurnAnalyzer
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
# If you prefer local analyzer:
# from pipecat.audio.turn.smart_turn.local_v3 import LocalSmartTurnAnalyzerV3

FAL_URL = os.getenv("REMOTE_SMART_TURN_URL", "https://fal.run/fal-ai/smart-turn")
FAL_API_KEY = os.getenv("FAL_API_KEY")  # set in your env/.env

async def init_smart_turn(session: aiohttp.ClientSession) -> FalSmartTurnAnalyzer:
    analyzer = FalSmartTurnAnalyzer(
        url=FAL_URL,
        params=SmartTurnParams(
            stop_secs=3.0,
            pre_speech_ms=0.0,
            max_duration_secs=8.0
        ),
        aiohttp_session=session
    )
    return analyzer

# If using local analyzer instead:
# async def init_smart_turn(session: aiohttp.ClientSession) -> LocalSmartTurnAnalyzerV3:
#     return LocalSmartTurnAnalyzerV3(
#         params=SmartTurnParams(
#             stop_secs=3.0,
#             pre_speech_ms=0.0,
#             max_duration_secs=8.0
#         )
#     )

async def main() -> None:
    headers = None
    # Some FAL endpoints expect "Key", some expect "Bearer". Try "Bearer" first.
    if FAL_API_KEY:
        headers = {"Authorization": f"Bearer {FAL_API_KEY}"}

    async with aiohttp.ClientSession(headers=headers) as session:
        # Optional: quick probe to confirm HTTP works on the current loop/session
        try:
            async with session.get(FAL_URL) as resp:
                logger.info(f"Probe {FAL_URL} -> {resp.status}")
        except Exception as e:
            logger.warning(f"Probe failed: {e}")

        # Initialize Smart Turn INSIDE the async function with the same session
        analyzer = await init_smart_turn(session)
        logger.info("Smart Turn initialized successfully")

        # At this point you can wire `analyzer` into your pipeline/transport,
        # and you will NOT hit “no running event loop” because:
        # - We’re inside asyncio.run(...)
        # - ClientSession is created in async context
        # - Analyzer uses the provided session bound to this loop

if __name__ == "__main__":
    # Ensure all async code runs inside an event loop
    asyncio.run(main())