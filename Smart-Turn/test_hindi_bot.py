#!/usr/bin/env python3
"""
Test script for Hindi/Hinglish bot functionality
"""

import asyncio
from pipecat.services.deepgram.stt import DeepgramSTTService, LiveOptions
from pipecat.transcriptions.language import Language
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.openai.llm import OpenAILLMService
from os import getenv

async def test_hindi_services():
    """Test Hindi STT, TTS, and LLM services"""
    
    print("🔍 Testing Hindi/Hinglish Bot Services...")
    
    # Test STT Service
    print("\n📢 Testing STT Service (Hindi)...")
    try:
        stt = DeepgramSTTService(
            api_key=getenv("DEEPGRAM_API_KEY"),
            live_options=LiveOptions(model="nova-2-phonecall", language=Language.HI_IN, smart_format=True),
        )
        print("✅ STT Service initialized successfully with Hindi language")
    except Exception as e:
        print(f"❌ STT Service error: {e}")
    
    # Test TTS Service
    print("\n🔊 Testing TTS Service (Hindi)...")
    try:
        voice_id = getenv("ELEVENLABS_VOICE_ID") or "21m00Tcm4TlvDq8ikWAM"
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
        print("✅ TTS Service initialized successfully with Hindi language")
    except Exception as e:
        print(f"❌ TTS Service error: {e}")
    
    # Test LLM Service
    print("\n🤖 Testing LLM Service...")
    try:
        llm = OpenAILLMService(
            api_key=getenv("OPENAI_API_KEY"), 
            model="gpt-4o-mini", 
            params=OpenAILLMService.InputParams(temperature=0.7)
        )
        
        # Test Hindi prompt
        hindi_prompt = "आप एक मददगार और दोस्ताना सहायक हैं। फोन ऑडियो के लिए जवाब छोटे रखें। आप हिंदी और अंग्रेजी दोनों में बात कर सकते हैं।"
        
        messages = [
            {"role": "system", "content": hindi_prompt},
            {"role": "user", "content": "नमस्ते! आप कैसे हैं?"},
        ]
        
        resp = await llm.run(messages)
        content = getattr(resp, "content", str(resp))
        print(f"✅ LLM Response: {content}")
        
    except Exception as e:
        print(f"❌ LLM Service error: {e}")
    
    print("\n🎉 Hindi/Hinglish bot services test completed!")

if __name__ == "__main__":
    asyncio.run(test_hindi_services())
