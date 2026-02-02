"""Transcriber and Emotion Analyzer Agent for speech-to-text and emotion analysis."""

import os
import json
import tempfile
from pathlib import Path
from loguru import logger
from langchain.agents import Tool
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatOpenAI
import speech_recognition as sr

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    logger.warning("Whisper not available. Will use Google Speech API for transcription.")

import config
from utils.audio_processing import load_audio


class TranscriberAgent:
    """Agent responsible for transcribing audio and analyzing emotions."""
    
    def __init__(self):
        """Initialize the Transcriber Agent."""
        self.name = "Transcriber & Emotion Analyzer Agent"
        self.version = "1.0"
        self.transcriber_config = config.AGENT_CONFIG["transcriber"]
        self.emotion_config = config.AGENT_CONFIG["emotion_analyzer"]
        
        # Initialize LLM for emotion analysis
        self.llm = ChatOpenAI(
            model_name=config.LLM_CONFIG["openai"]["model"],
            temperature=0.3,
            api_key=config.OPENAI_API_KEY
        )
        
        # Initialize Whisper model if available
        if WHISPER_AVAILABLE and self.transcriber_config["model"] == "whisper":
            self.whisper_model = whisper.load_model(self.transcriber_config["whisper_model_size"])
        else:
            self.whisper_model = None
        
        # Create emotion analysis chain
        self.emotion_chain = self._create_emotion_chain()
        
        logger.info(f"Initialized {self.name} v{self.version}")
    
    def _create_emotion_chain(self):
        """Create a chain for analyzing emotions in text."""
        template = """
        You are an expert in analyzing emotions and sentiment in conversation transcripts.
        Analyze the following transcript from a phone call and identify the emotions present.
        
        Transcript:
        {transcript}
        
        Analyze the emotional content of this conversation. Consider both the customer and employee sides.
        Focus on these emotions: {emotions}
        
        Provide your analysis in the following JSON format:
        ```json
        {{
            "primary_emotion": "the dominant emotion in the conversation",
            "emotion_scores": {{
                "emotion1": score (0.0-1.0),
                "emotion2": score (0.0-1.0),
                ...
            }},
            "sentiment": "overall sentiment (positive, negative, or neutral)",
            "customer_emotions": "description of customer's emotional state",
            "employee_emotions": "description of employee's emotional state",
            "emotional_progression": "how emotions changed throughout the conversation"
        }}
        ```
        
        Provide ONLY the JSON response without any additional text.
        """
        
        prompt = PromptTemplate(
            input_variables=["transcript", "emotions"],
            template=template
        )
        
        return LLMChain(llm=self.llm, prompt=prompt)
    
    def transcribe(self, file_path):
        """Transcribe an audio file to text.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            dict: Transcription results
        """
        logger.info(f"Transcribing audio file: {file_path}")
        
        try:
            # Choose transcription method based on configuration
            if self.whisper_model and self.transcriber_config["model"] == "whisper":
                return self._transcribe_with_whisper(file_path)
            else:
                return self._transcribe_with_google(file_path)
                
        except Exception as e:
            logger.error(f"Error transcribing audio file {file_path}: {e}")
            return {
                "text": "",
                "language": "en",
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _transcribe_with_whisper(self, file_path):
        """Transcribe using OpenAI's Whisper model.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            dict: Transcription results
        """
        # Load audio file
        result = self.whisper_model.transcribe(
            file_path,
            language=self.transcriber_config["language"],
            fp16=False  # Use fp16=True if you have GPU support
        )
        
        return {
            "text": result["text"],
            "language": result["language"],
            "confidence": float(result.get("confidence", 0.8)),  # Whisper doesn't always provide confidence
            "segments": result.get("segments", [])
        }
    
    def _transcribe_with_google(self, file_path):
        """Transcribe using Google Speech Recognition API.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            dict: Transcription results
        """
        recognizer = sr.Recognizer()
        
        # Convert audio to WAV format if needed
        audio = load_audio(file_path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = temp_file.name
            audio.export(temp_path, format="wav")
        
        try:
            with sr.AudioFile(temp_path) as source:
                audio_data = recognizer.record(source)
                
                result = recognizer.recognize_google(
                    audio_data,
                    language=self.transcriber_config["language"],
                    show_all=True
                )
                
                if not result or "alternative" not in result:
                    raise ValueError("No transcription result returned")
                
                # Get the most likely transcription
                transcript = result["alternative"][0]["transcript"]
                confidence = float(result["alternative"][0].get("confidence", 0.8))
                
                return {
                    "text": transcript,
                    "language": self.transcriber_config["language"],
                    "confidence": confidence
                }
                
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    def analyze_emotions(self, transcript):
        """Analyze emotions in the transcript.
        
        Args:
            transcript: Text transcript of the conversation
            
        Returns:
            dict: Emotion analysis results
        """
        logger.info("Analyzing emotions in transcript")
        
        try:
            # Run emotion analysis chain
            emotions_str = ", ".join(self.emotion_config["emotions"])
            result = self.emotion_chain.run(
                transcript=transcript,
                emotions=emotions_str
            )
            
            # Parse the JSON result
            # The LLM might include markdown code block markers, so we need to clean that up
            result = result.strip()
            if result.startswith("```json"):
                result = result[7:]
            if result.endswith("```"):
                result = result[:-3]
            
            emotion_data = json.loads(result.strip())
            
            # Ensure all expected emotions have scores
            for emotion in self.emotion_config["emotions"]:
                if emotion not in emotion_data.get("emotion_scores", {}):
                    emotion_data.setdefault("emotion_scores", {})[emotion] = 0.0
            
            return emotion_data
            
        except Exception as e:
            logger.error(f"Error analyzing emotions: {e}")
            return {
                "primary_emotion": "neutral",
                "emotion_scores": {emotion: 0.0 for emotion in self.emotion_config["emotions"]},
                "sentiment": "neutral",
                "error": str(e)
            }
    
    def process(self, audio_validation_result):
        """Process an audio file for transcription and emotion analysis.
        
        Args:
            audio_validation_result: Result from the Audio Validator Agent
            
        Returns:
            dict: Processing results including transcription and emotion analysis
        """
        if not audio_validation_result.get("is_valid", False):
            logger.warning(f"Skipping invalid audio: {audio_validation_result.get('reason')}")
            return {
                "call_id": audio_validation_result.get("call_id"),
                "file_path": audio_validation_result.get("file_path"),
                "transcriber": {
                    "text": "",
                    "language": "en",
                    "confidence": 0.0,
                    "error": "Invalid audio file"
                },
                "emotion_analyzer": {
                    "primary_emotion": "neutral",
                    "emotion_scores": {emotion: 0.0 for emotion in self.emotion_config["emotions"]},
                    "sentiment": "neutral",
                    "error": "Invalid audio file"
                },
                "version": self.version
            }
        
        try:
            # Transcribe the audio
            file_path = audio_validation_result["file_path"]
            transcription = self.transcribe(file_path)
            
            # Skip emotion analysis if transcription failed
            if not transcription.get("text"):
                logger.warning(f"Skipping emotion analysis due to empty transcription")
                emotion_data = {
                    "primary_emotion": "neutral",
                    "emotion_scores": {emotion: 0.0 for emotion in self.emotion_config["emotions"]},
                    "sentiment": "neutral",
                    "error": "Empty transcription"
                }
            else:
                # Analyze emotions in the transcript
                emotion_data = self.analyze_emotions(transcription["text"])
            
            # Prepare result
            result = {
                "call_id": audio_validation_result.get("call_id"),
                "file_path": file_path,
                "transcriber": transcription,
                "emotion_analyzer": emotion_data,
                "version": self.version
            }
            
            logger.info(f"Completed transcription and emotion analysis for {file_path}")
            return result
            
        except Exception as e:
            logger.error(f"Error in transcription/emotion analysis pipeline: {e}")
            return {
                "call_id": audio_validation_result.get("call_id"),
                "file_path": audio_validation_result.get("file_path"),
                "error": str(e),
                "version": self.version
            }
    
    def get_langchain_tools(self):
        """Get LangChain tools for this agent.
        
        Returns:
            list: LangChain Tool objects
        """
        return [
            Tool(
                name="transcribe_audio",
                func=self.transcribe,
                description="Transcribes an audio file to text"
            ),
            Tool(
                name="analyze_emotions",
                func=self.analyze_emotions,
                description="Analyzes emotions in a text transcript"
            ),
            Tool(
                name="process_audio",
                func=self.process,
                description="Processes an audio file for transcription and emotion analysis"
            )
        ]