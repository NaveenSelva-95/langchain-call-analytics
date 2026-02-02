"""Audio Validator Agent for validating audio quality and content."""

import os
import uuid
from pathlib import Path
from loguru import logger
from langchain.agents import Tool
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatOpenAI

from utils.audio_processing import (
    load_audio,
    check_audio_quality,
    detect_human_speech,
    calculate_audio_features
)
import config


class AudioValidatorAgent:
    """Agent responsible for validating audio files before processing."""
    
    def __init__(self):
        """Initialize the Audio Validator Agent."""
        self.name = "Audio Validator Agent"
        self.version = "1.0"
        self.config = config.AGENT_CONFIG["audio_validator"]
        
        # Initialize LLM for decision making
        self.llm = ChatOpenAI(
            model_name=config.LLM_CONFIG["openai"]["model"],
            temperature=0.2,  # Low temperature for more deterministic responses
            api_key=config.OPENAI_API_KEY
        )
        
        # Create decision chain for complex cases
        self.decision_chain = self._create_decision_chain()
        
        logger.info(f"Initialized {self.name} v{self.version}")
    
    def _create_decision_chain(self):
        """Create a chain for making decisions about audio quality."""
        template = """
        You are an AI assistant specializing in audio quality assessment.
        You need to determine if an audio file is suitable for transcription and analysis.
        
        Audio file information:
        - Duration: {duration} seconds
        - Sample rate: {sample_rate} Hz
        - Channels: {channels}
        - RMS volume: {rms:.4f}
        - Peak amplitude: {peak:.4f}
        - Dynamic range: {dynamic_range:.4f}
        - Contains human speech: {has_speech}
        - Non-silent percentage: {non_silent_percentage:.2f}%
        
        Quality checks:
        - Minimum duration required: {min_duration} seconds
        - Maximum silence allowed: {max_silence_percentage:.2f}%
        - Minimum speech quality: {min_speech_quality:.2f}
        
        Based on this information, is the audio file suitable for transcription and analysis?
        Respond with YES or NO, followed by a brief explanation.
        """
        
        prompt = PromptTemplate(
            input_variables=[
                "duration", "sample_rate", "channels", "rms", "peak", 
                "dynamic_range", "has_speech", "non_silent_percentage",
                "min_duration", "max_silence_percentage", "min_speech_quality"
            ],
            template=template
        )
        
        return LLMChain(llm=self.llm, prompt=prompt)
    
    def process(self, file_path):
        """Process an audio file and determine if it's valid for further analysis.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            dict: Processing results including validation status
        """
        logger.info(f"Processing audio file: {file_path}")
        
        try:
            # Generate a unique ID for this call
            call_id = str(uuid.uuid4())[:8]
            
            # Load the audio file
            audio = load_audio(file_path)
            
            # Basic quality check
            is_valid, reason = check_audio_quality(
                audio,
                min_duration_seconds=self.config["min_duration_seconds"],
                max_silence_percentage=self.config["max_silence_percentage"]
            )
            
            # Check for human speech
            has_speech = detect_human_speech(audio) if is_valid else False
            
            # Calculate audio features
            features = calculate_audio_features(audio)
            
            # For borderline cases, use LLM to make a decision
            if is_valid and has_speech:
                quality_score = self._calculate_quality_score(features, has_speech)
                final_decision = quality_score >= self.config["min_speech_quality"]
            else:
                quality_score = 0.0
                final_decision = False
            
            # If it's a complex case, use the LLM for a more nuanced decision
            if 0.3 <= quality_score <= 0.7:
                decision_result = self.decision_chain.run(
                    duration=features["duration"],
                    sample_rate=features["sample_rate"],
                    channels=features["channels"],
                    rms=features["rms"],
                    peak=features["peak"],
                    dynamic_range=features["dynamic_range"],
                    has_speech=has_speech,
                    non_silent_percentage=(1 - self.config["max_silence_percentage"]) * 100,
                    min_duration=self.config["min_duration_seconds"],
                    max_silence_percentage=self.config["max_silence_percentage"] * 100,
                    min_speech_quality=self.config["min_speech_quality"]
                )
                
                final_decision = decision_result.strip().startswith("YES")
                reason = decision_result.strip()
            
            # Prepare result
            result = {
                "call_id": call_id,
                "file_path": file_path,
                "is_valid": final_decision,
                "reason": reason,
                "has_speech": has_speech,
                "quality_score": quality_score,
                "duration": features["duration"],
                "sample_rate": features["sample_rate"],
                "channels": features["channels"],
                "version": self.version
            }
            
            logger.info(f"Audio validation result: {result['is_valid']} - {result['reason']}")
            return result
            
        except Exception as e:
            logger.error(f"Error processing audio file {file_path}: {e}")
            return {
                "call_id": str(uuid.uuid4())[:8],
                "file_path": file_path,
                "is_valid": False,
                "reason": f"Error: {str(e)}",
                "has_speech": False,
                "quality_score": 0.0,
                "version": self.version
            }
    
    def _calculate_quality_score(self, features, has_speech):
        """Calculate a quality score for the audio.
        
        Args:
            features: Audio features dictionary
            has_speech: Whether human speech was detected
            
        Returns:
            float: Quality score between 0 and 1
        """
        if not has_speech:
            return 0.0
        
        # Calculate score based on audio features
        duration_score = min(1.0, features["duration"] / 30)  # Normalize up to 30 seconds
        volume_score = min(1.0, features["rms"] * 10)  # Normalize RMS
        
        # Combine scores with weights
        score = (
            0.4 * duration_score +
            0.4 * volume_score +
            0.2 * (1.0 if has_speech else 0.0)
        )
        
        return max(0.0, min(1.0, score))  # Clamp between 0 and 1
    
    def get_langchain_tools(self):
        """Get LangChain tools for this agent.
        
        Returns:
            list: LangChain Tool objects
        """
        return [
            Tool(
                name="validate_audio",
                func=self.process,
                description="Validates an audio file for quality and content"
            )
        ]