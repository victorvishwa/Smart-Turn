import time
import os
import json
from loguru import logger
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.frames.frames import (
    Frame, TranscriptionFrame, StartInterruptionFrame, FunctionCallResultFrame,
    LLMMessagesFrame, EndFrame, InputAudioRawFrame, LLMFullResponseEndFrame,
    BotSpeakingFrame, BotStoppedSpeakingFrame, LLMFullResponseStartFrame,
    TTSStartedFrame, TTSAudioRawFrame, STTMuteFrame, BotStartedSpeakingFrame,
    UserStartedSpeakingFrame, UserStoppedSpeakingFrame, TTSStoppedFrame
)
from pipecat.processors.aggregators.openai_llm_context import (
    OpenAILLMContextFrame
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport

# Use loguru logger directly
log = logger

class TimelineLogger(BaseObserver):
    """Observer to track and log the timeline of events in a conversation.
    
    Monitors various frames and events in the conversation pipeline to provide
    detailed logging of the conversation flow, including:
    - User speech events
    - STT processing
    - LLM processing
    - TTS processing
    - Bot speech events
    """

    def __init__(self, phone_number, flow_id, calling_context):
        """Initialize the timeline logger.
        
        Args:
            phone_number: Phone number associated with the call
            flow_id: Flow ID associated with the call
            calling_context: Context object containing conversation state
        """
        super().__init__()  # Initialize base class first
        self._name = "TimelineLogger"  # Set the name attribute required by BaseObserver
        self._phone_number = phone_number
        self._flow_id = flow_id
        self._log = log
        self._calling_context = calling_context
        self._llm_start_time = 0
        self._llm_context_start_time = 0  # Track when LLM context frame starts processing
        self._call_start_time = time.time()  # Record call start time
        self._last_user_speech_end = None  # Track when user stops speaking
        self._stored_logs = []  # Store logs in memory
        self._log.info(f"[{self._phone_number}] Call started at {self._call_start_time}")
        self._log.info(f"[{self._phone_number}] TimelineLogger initialized - JSON export enabled")
        self._is_between_user_and_bot = False  # Track if we're between user speech end and bot speech start
        self._user_stopped_time = None  # Track when user stops speaking to track processing start time
        self._tts_start_time = None  # Track TTS start time
        self._llm_to_tts_start_time = None  # Track LLM to TTS start time
        self._tts_ttfb_start_time = None  # Track TTS TTFB start time
        self._tts_first_byte_time = None  # Track when first TTS byte is received
        self._stt_start_time = None  # Track STT start time
        self._stt_ttfb_start_time = None  # Track STT TTFB start time
        self._stt_first_transcription_time = None  # Track when first STT transcription is received
        self._rag_start_time = None  # Track RAG start time
        self._rag_ttfb_start_time = None  # Track RAG TTFB start time
        self._rag_first_result_time = None  # Track when first RAG result is received
        self._llm_start_time = None  # Track LLM start time
        self._llm_ttfb_start_time = None  # Track LLM TTFB start time
        self._llm_first_response_time = None  # Track when first LLM response is received

        # Initialize logs in calling context if not exists
        if not hasattr(self._calling_context, 'call_logs'):
            self._calling_context.call_logs = []
        
        # Initialize call metrics in calling context if not exists
        if not hasattr(self._calling_context, 'call_metrics'):
            self._calling_context.call_metrics = []
        
        # Initialize turn lags array in calling context if not exists
        if not hasattr(self._calling_context, 'turn_lags'):
            self._calling_context.turn_lags = []

    def _get_elapsed_time(self):
        """Helper to get elapsed time since call start"""
        return time.time() - self._call_start_time

    def _store_log(self, message):
        """Store log message in memory and calling context"""
        self._stored_logs.append(message)
        if hasattr(self._calling_context, 'call_logs'):
            self._calling_context.call_logs.append(message)

    def _store_metric(self, service, metric_type, time_value):
        """Store metric in calling context with structured format
        
        Args:
            service: Service name (e.g., 'TTS', 'LLM', 'STT')
            metric_type: Type of metric (e.g., 'TTFB', 'PROCESSING_TIME')
            time_value: Time value in seconds
        """
        metric = {
            'service': service,
            'type': metric_type,
            'time': time_value,
            'timestamp': time.time()
        }
        if hasattr(self._calling_context, 'call_metrics'):
            self._calling_context.call_metrics.append(metric)

    async def write_logs_to_file(self):
        """Write stored logs to a file"""
        try:
            # Create logs directory if it doesn't exist
            log_dir = os.path.join(os.getcwd(), 'call_logs1')
            os.makedirs(log_dir, exist_ok=True)

            # Create filename with timestamp and phone number
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(log_dir, f"call_log_{self._phone_number}_{timestamp}.txt")

            # Write logs to file
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(f"Call Log for {self._phone_number}\n")
                f.write(f"Flow ID: {self._flow_id}\n")
                f.write(f"Start Time: {time.ctime(self._call_start_time)}\n")
                f.write(f"End Time: {time.ctime(time.time())}\n")
                f.write("-" * 50 + "\n\n")
                for log in self._stored_logs:
                    f.write(log + "\n")

            self._log.info(f"Call logs written to {filename}")
            return filename
        except Exception as e:
            self._log.error(f"Error writing logs to file: {e}")
            return None

    async def export_metrics_json(self):
        """Export metrics and logs as structured JSON"""
        try:
            # Create logs directory if it doesn't exist
            log_dir = os.path.join(os.getcwd(), 'call_logs1')
            os.makedirs(log_dir, exist_ok=True)

            # Create filename with timestamp and phone number
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            json_filename = os.path.join(log_dir, f"timeline_metrics_{self._phone_number}_{timestamp}.json")

            # Prepare structured data
            call_data = {
                "call_info": {
                    "phone_number": self._phone_number,
                    "flow_id": self._flow_id,
                    "start_time": self._call_start_time,
                    "end_time": time.time(),
                    "duration": time.time() - self._call_start_time
                },
                "logs": self._stored_logs,
                "metrics": [],
                "turn_lags": [],
                "summary": {
                    "total_turns": 0,
                    "avg_turn_lag": 0.0,
                    "service_metrics": {}
                }
            }

            # Add metrics if available
            if hasattr(self._calling_context, 'call_metrics'):
                call_data["metrics"] = self._calling_context.call_metrics
                
                # Summarize metrics by service
                service_summary = {}
                for metric in self._calling_context.call_metrics:
                    service = metric.get('service', 'Unknown')
                    metric_type = metric.get('type', 'Unknown')
                    time_value = metric.get('time', 0)
                    
                    if service not in service_summary:
                        service_summary[service] = {}
                    if metric_type not in service_summary[service]:
                        service_summary[service][metric_type] = []
                    service_summary[service][metric_type].append(time_value)
                
                # Calculate averages
                for service, metrics in list(service_summary.items()):
                    for metric_type, values in list(metrics.items()):
                        service_summary[service][f"{metric_type}_avg"] = sum(values) / len(values)
                        service_summary[service][f"{metric_type}_count"] = len(values)
                        service_summary[service][f"{metric_type}_total"] = sum(values)
                
                call_data["summary"]["service_metrics"] = service_summary

            # Add turn lags if available
            if hasattr(self._calling_context, 'turn_lags'):
                call_data["turn_lags"] = self._calling_context.turn_lags
                if self._calling_context.turn_lags:
                    call_data["summary"]["total_turns"] = len(self._calling_context.turn_lags)
                    call_data["summary"]["avg_turn_lag"] = sum(self._calling_context.turn_lags) / len(self._calling_context.turn_lags)

            # Write JSON to file
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(call_data, f, indent=2, ensure_ascii=False)

            self._log.info(f"Timeline metrics JSON written to {json_filename}")
            return json_filename
        except Exception as e:
            self._log.error(f"Error writing timeline metrics JSON: {e}")
            return None

    def export_json_now(self):
        """Synchronously export JSON metrics immediately"""
        try:
            # Create logs directory if it doesn't exist
            log_dir = os.path.join(os.getcwd(), 'call_logs1')
            os.makedirs(log_dir, exist_ok=True)

            # Create filename with timestamp and phone number
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            json_filename = os.path.join(log_dir, f"timeline_metrics_{self._phone_number}_{timestamp}.json")

            # Prepare structured data
            call_data = {
                "call_info": {
                    "phone_number": self._phone_number,
                    "flow_id": self._flow_id,
                    "start_time": self._call_start_time,
                    "end_time": time.time(),
                    "duration": time.time() - self._call_start_time
                },
                "logs": self._stored_logs,
                "metrics": [],
                "turn_lags": [],
                "summary": {
                    "total_turns": 0,
                    "avg_turn_lag": 0.0,
                    "service_metrics": {}
                }
            }

            # Add metrics if available
            if hasattr(self._calling_context, 'call_metrics'):
                call_data["metrics"] = self._calling_context.call_metrics
                
                # Summarize metrics by service
                service_summary = {}
                for metric in self._calling_context.call_metrics:
                    service = metric.get('service', 'Unknown')
                    metric_type = metric.get('type', 'Unknown')
                    time_value = metric.get('time', 0)
                    
                    if service not in service_summary:
                        service_summary[service] = {}
                    if metric_type not in service_summary[service]:
                        service_summary[service][metric_type] = []
                    service_summary[service][metric_type].append(time_value)
                
                # Calculate averages
                for service, metrics in list(service_summary.items()):
                    for metric_type, values in list(metrics.items()):
                        service_summary[service][f"{metric_type}_avg"] = sum(values) / len(values)
                        service_summary[service][f"{metric_type}_count"] = len(values)
                        service_summary[service][f"{metric_type}_total"] = sum(values)
                
                call_data["summary"]["service_metrics"] = service_summary

            # Add turn lags if available
            if hasattr(self._calling_context, 'turn_lags'):
                call_data["turn_lags"] = self._calling_context.turn_lags
                if self._calling_context.turn_lags:
                    call_data["summary"]["total_turns"] = len(self._calling_context.turn_lags)
                    call_data["summary"]["avg_turn_lag"] = sum(self._calling_context.turn_lags) / len(self._calling_context.turn_lags)

            # Write JSON to file
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(call_data, f, indent=2, ensure_ascii=False)

            self._log.info(f"Timeline metrics JSON written to {json_filename}")
            return json_filename
        except Exception as e:
            self._log.error(f"Error writing timeline metrics JSON: {e}")
            return None

    async def on_push_frame(self, data: FramePushed):
        """Handle frame push events and log relevant information.
        
        Args:
            data: FramePushed object containing frame information
        """
        source = data.source
        destination = data.destination
        frame = data.frame
        direction = data.direction
        elapsed = self._get_elapsed_time()
        
        # Log that we're receiving frames (but not too frequently)
        if not hasattr(self, '_last_frame_log_time') or time.time() - self._last_frame_log_time > 5:
            self._log.info(f"[{self._phone_number}] TimelineLogger receiving frames - {len(self._stored_logs)} logs collected")
            self._last_frame_log_time = time.time()

        # TTS SERVICE LOGGING
        # Log when TTS audio generation starts (check for any TTS service)
        if hasattr(source, '__class__') and 'TTS' in source.__class__.__name__ and isinstance(frame, TTSStartedFrame):
            self._tts_start_time = time.time()
            self._tts_ttfb_start_time = time.time()  # Start TTFB timer
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] TTS AUDIO GENERATION STARTED"
            #self._log.info(log_msg)
            self._store_log(log_msg)
        
        # Log when first TTS audio frame is generated (TTFB)
        if hasattr(source, '__class__') and 'TTS' in source.__class__.__name__ and isinstance(frame, TTSAudioRawFrame):
            if not hasattr(self._calling_context, '_first_tts_audio_logged') or not self._calling_context._first_tts_audio_logged:
                # Calculate TTFB
                if self._tts_ttfb_start_time:
                    ttfb_time = time.time() - self._tts_ttfb_start_time
                    self._tts_first_byte_time = time.time()
                    # Store TTFB metric
                    self._store_metric('TTS', 'TTFB', ttfb_time)
                else:
                    ttfb_time = 0.0
                
                # Calculate time since LLM to TTS if available
                if hasattr(self, '_llm_to_tts_start_time') and self._llm_to_tts_start_time is not None:
                    tts_first_frame_time = time.time() - self._llm_to_tts_start_time
                    log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] FIRST TTS AUDIO FRAME GENERATED - TTFB: {ttfb_time:.4f}s - Time since LLM to TTS: {tts_first_frame_time:.4f}s"
                else:
                    log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] FIRST TTS AUDIO FRAME GENERATED - TTFB: {ttfb_time:.4f}s"
                #self._log.info(log_msg)
                self._store_log(log_msg)
                self._calling_context._first_tts_audio_logged = True
                self._llm_to_tts_start_time = None
        
        # Log when TTS audio generation stops
        if hasattr(source, '__class__') and 'TTS' in source.__class__.__name__ and isinstance(frame, TTSStoppedFrame):
            total_processing_time = 0.0
            ttfb_time = 0.0
            
            if self._tts_start_time:
                total_processing_time = time.time() - self._tts_start_time
                # Store processing time metric
                self._store_metric('TTS', 'PROCESSING_TIME', total_processing_time)
            
            if self._tts_ttfb_start_time and self._tts_first_byte_time:
                ttfb_time = self._tts_first_byte_time - self._tts_ttfb_start_time
            
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] TTS AUDIO GENERATION STOPPED - TTFB: {ttfb_time:.4f}s - Total Processing Time: {total_processing_time:.4f}s"
            #self._log.info(log_msg)
            self._store_log(log_msg)
            self._tts_start_time = None
            self._tts_ttfb_start_time = None
            self._tts_first_byte_time = None

        # BOT SPEAKING LOGGING
        # Log when bot starts speaking
        if isinstance(source, FastAPIWebsocketTransport) and isinstance(frame, BotStartedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
            if hasattr(self, '_user_stopped_time') and self._user_stopped_time:
                total_lag = time.time() - self._user_stopped_time
                # Store bot lag metric
                self._store_metric('BotLag', 'PROCESSING_TIME', total_lag)
                # Append to turn_lags array in calling context
                if hasattr(self._calling_context, 'turn_lags'):
                    self._calling_context.turn_lags.append(total_lag)
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] BOT STARTED SPEAKING - Total lag since user stopped: {total_lag:.4f}s"
            else:
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] BOT STARTED SPEAKING - First audio frame being sent to client"
            #self._log.info(log_msg)
            self._store_log(log_msg)
        
        # Log when bot is speaking
        if isinstance(source, FastAPIWebsocketTransport) and isinstance(frame, BotSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] BOT SPEAKING - Audio frame being sent to client"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # Log when bot stops speaking
        if isinstance(source, FastAPIWebsocketTransport) and isinstance(frame, BotStoppedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] BOT STOPPED SPEAKING - Last audio frame sent to client"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # STT SERVICE LOGGING
        # Log when STT processing starts (first audio input)
        if isinstance(destination, DeepgramSTTService) and isinstance(frame, InputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            if not hasattr(self._calling_context, '_stt_started_logged') or not self._calling_context._stt_started_logged:
                self._stt_start_time = time.time()
                self._stt_ttfb_start_time = time.time()  # Start TTFB timer
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] STT PROCESSING STARTED - First audio input received"
                #self._log.info(log_msg)
                self._store_log(log_msg)
                self._calling_context._stt_started_logged = True

        # STT LOGGING
        # Log when first transcription frame is received
        if isinstance(source, DeepgramSTTService) and isinstance(frame, TranscriptionFrame):
            # Update user stopped time on every transcription received (latest input)
            self._user_stopped_time = time.time()
            
            if not hasattr(self._calling_context, '_first_transcription_logged') or not self._calling_context._first_transcription_logged:
                # Calculate TTFB for first transcription only
                if self._stt_ttfb_start_time:
                    ttfb_time = time.time() - self._stt_ttfb_start_time
                    self._stt_first_transcription_time = time.time()
                    # Store TTFB metric
                    self._store_metric('STT', 'TTFB', ttfb_time)
                else:
                    ttfb_time = 0.0
                
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] FIRST TRANSCRIPTION RECEIVED - STT processing started - TTFB: {ttfb_time:.4f}s"
                #self._log.info(log_msg)
                self._store_log(log_msg)
                self._calling_context._first_transcription_logged = True
            else:
                # Log subsequent transcriptions (multiple inputs)
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] TRANSCRIPTION UPDATED - STT processing continued - Latest input received"
                #self._log.info(log_msg)
                self._store_log(log_msg)

        # Log when STT unmute happens
        if isinstance(frame, STTMuteFrame) and hasattr(frame, 'mute') and not frame.mute:
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] STT UNMUTED - Ready to listen to user again"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # Log when final transcription is complete
        if isinstance(source, DeepgramSTTService) and isinstance(frame, TranscriptionFrame) and hasattr(frame, 'text'):
            total_processing_time = 0.0
            ttfb_time = 0.0
            
            if self._stt_start_time:
                total_processing_time = time.time() - self._stt_start_time
                # Store processing time metric
                self._store_metric('STT', 'PROCESSING_TIME', total_processing_time)
            
            if self._stt_ttfb_start_time and self._stt_first_transcription_time:
                ttfb_time = self._stt_first_transcription_time - self._stt_ttfb_start_time
            
            # Use the latest user stopped time for processing time calculation
            if hasattr(self, '_user_stopped_time') and self._user_stopped_time:
                stt_processing_time = time.time() - self._user_stopped_time
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] STT TRANSCRIPTION COMPLETE - Text: '{frame.text}' - TTFB: {ttfb_time:.4f}s - Total Processing Time: {total_processing_time:.4f}s - STT Time: {stt_processing_time:.4f}s"
            else:
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] STT TRANSCRIPTION COMPLETE - Text: '{frame.text}' - TTFB: {ttfb_time:.4f}s - Total Processing Time: {total_processing_time:.4f}s"
            #self._log.info(log_msg)
            self._store_log(log_msg)
            
            # Reset STT timing variables for next turn
            self._stt_start_time = None
            self._stt_ttfb_start_time = None
            self._stt_first_transcription_time = None
            if hasattr(self._calling_context, '_stt_started_logged'):
                self._calling_context._stt_started_logged = False

        # CONTEXT AGGREGATION LOGGING
        # Log when context aggregation creates LLM context frame
        if isinstance(frame, OpenAILLMContextFrame) and hasattr(destination, '__class__') and 'RAG' in destination.__class__.__name__ and direction == FrameDirection.DOWNSTREAM:
            if hasattr(self, '_user_stopped_time') and self._user_stopped_time:
                context_aggregation_time = time.time() - self._user_stopped_time
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] CONTEXT AGGREGATION COMPLETE - Messages: {len(frame.context.messages) if frame.context else 0} - Time: {context_aggregation_time:.4f}s"
            else:
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] CONTEXT AGGREGATION COMPLETE - Messages: {len(frame.context.messages) if frame.context else 0}"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # RAG CONTEXT LOGGING
        # Log when RAG context processing starts
        if hasattr(destination, '__class__') and 'RAG' in destination.__class__.__name__ and isinstance(frame, OpenAILLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._rag_start_time = time.time()  # Start RAG processing timer
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] RAG CONTEXT PROCESSING STARTED - Injecting relevant context"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # Log when RAG context processing completes
        if hasattr(source, '__class__') and 'RAG' in source.__class__.__name__ and isinstance(frame, OpenAILLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            total_processing_time = 0.0
            
            if self._rag_start_time:
                total_processing_time = time.time() - self._rag_start_time
                # Store processing time metric
                self._store_metric('RAG', 'PROCESSING_TIME', total_processing_time)
            
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] RAG CONTEXT PROCESSING COMPLETED - Enriched context sent to LLM - Processing Time: {total_processing_time:.4f}s"
            #self._log.info(log_msg)
            self._store_log(log_msg)
            
            # Reset RAG timing variable for next turn
            self._rag_start_time = None

        # LLM LOGGING
        # Log when LLM context processing starts (check for any LLM service)
        if hasattr(destination, '__class__') and 'LLM' in destination.__class__.__name__ and isinstance(frame, OpenAILLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._llm_context_start_time = time.time()
            self._llm_start_time = time.time()  # Start LLM processing timer
            self._llm_ttfb_start_time = time.time()  # Start TTFB timer
            context_messages_count = len(frame.context.messages) if frame.context else 0
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] LLM CONTEXT PROCESSING STARTED - Context Messages: {context_messages_count}"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # Log when LLM starts generating response
        if hasattr(source, '__class__') and 'LLM' in source.__class__.__name__ and isinstance(frame, LLMFullResponseStartFrame):
            # Calculate TTFB
            if self._llm_ttfb_start_time:
                ttfb_time = time.time() - self._llm_ttfb_start_time
                self._llm_first_response_time = time.time()
                # Store TTFB metric
                self._store_metric('LLM', 'TTFB', ttfb_time)
            else:
                ttfb_time = 0.0
            
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] LLM RESPONSE GENERATION STARTED - TTFB: {ttfb_time:.4f}s"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # Log when LLM finishes generating response
        if hasattr(source, '__class__') and 'LLM' in source.__class__.__name__ and isinstance(frame, LLMFullResponseEndFrame):
            total_processing_time = 0.0
            ttfb_time = 0.0
            
            if self._llm_start_time:
                total_processing_time = time.time() - self._llm_start_time
                # Store processing time metric
                self._store_metric('LLM', 'PROCESSING_TIME', total_processing_time)
            
            if self._llm_ttfb_start_time and self._llm_first_response_time:
                ttfb_time = self._llm_first_response_time - self._llm_ttfb_start_time
            
            if self._llm_context_start_time:
                llm_processing_time = time.time() - self._llm_context_start_time
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] LLM RESPONSE GENERATION COMPLETED - TTFB: {ttfb_time:.4f}s - Total Processing Time: {total_processing_time:.4f}s - Context Processing Time: {llm_processing_time:.4f}s"
            else:
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] LLM RESPONSE GENERATION COMPLETED - TTFB: {ttfb_time:.4f}s - Total Processing Time: {total_processing_time:.4f}s"
            #self._log.info(log_msg)
            self._store_log(log_msg)

            # Reset flags for next turn
            self._llm_context_start_time = 0
            self._llm_start_time = None
            self._llm_ttfb_start_time = None
            self._llm_first_response_time = None
            if hasattr(self._calling_context, '_first_tts_audio_logged'):
                self._calling_context._first_tts_audio_logged = False

        # Log when LLM response generation completes and text is sent to TTS
        if (hasattr(source, '__class__') and 'LLM' in source.__class__.__name__ and 
            hasattr(destination, '__class__') and 'TTS' in destination.__class__.__name__ and 
            hasattr(frame, 'text')):
            self._llm_to_tts_start_time = time.time()
            if hasattr(self, '_user_stopped_time') and self._user_stopped_time:
                total_processing_time = time.time() - self._user_stopped_time
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] LLM TO TTS - Response text sent to TTS - Total processing time: {total_processing_time:.4f}s"
            else:
                log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] LLM TO TTS - Response text sent to TTS"
            #self._log.info(log_msg)
            self._store_log(log_msg)

        # Handle conversation end - export JSON automatically
        if isinstance(frame, EndFrame):
            # Set end time
            self._call_end_time = time.time()
            log_msg = f"[{self._phone_number}] [{elapsed:.4f}s] CONVERSATION ENDED - Duration: {self._call_end_time - self._call_start_time:.4f}s"
            self._store_log(log_msg)
            
            # Export JSON automatically when conversation ends
            try:
                json_filename = self.export_json_now()
                if json_filename:
                    self._log.info(f"✅ Conversation ended - JSON exported to: {json_filename}")
                else:
                    self._log.error("❌ Failed to export JSON on conversation end")
            except Exception as e:
                self._log.error(f"❌ Error exporting JSON on conversation end: {e}")

        # Also export JSON periodically or on significant events to ensure we don't lose data
        # Export every 30 seconds or when we have significant data
        if elapsed > 30 and len(self._stored_logs) > 5 and not hasattr(self, '_periodic_export_done'):
            try:
                json_filename = self.export_json_now()
                if json_filename:
                    self._log.info(f"📊 Periodic JSON export: {json_filename}")
                    self._periodic_export_done = True
            except Exception as e:
                self._log.error(f"❌ Error in periodic JSON export: {e}")



