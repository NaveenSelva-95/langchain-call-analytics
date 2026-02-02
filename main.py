"""Main entry point for the LangChain Multi-Agent System for Phone Call Analysis."""

import os
import time
import uuid
from pathlib import Path
from datetime import datetime
from loguru import logger

# Configure logging
import config
logger.remove()  # Remove default handler
logger.add(
    config.LOG_FILE,
    level=config.LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)
logger.add(lambda msg: print(msg), level=config.LOG_LEVEL)  # Also log to console

# Import agents
from agents.audio_validator import AudioValidatorAgent
from agents.transcriber import TranscriberAgent
from agents.strategy_generator import StrategyGeneratorAgent
from agents.final_validator import FinalValidatorAgent

# Import utilities
from utils.file_monitor import FileMonitor


class AgentPipeline:
    """Orchestrates the multi-agent pipeline for processing phone calls."""
    
    def __init__(self):
        """Initialize the agent pipeline."""
        logger.info("Initializing Agent Pipeline")
        
        # Initialize agents
        self.audio_validator = AudioValidatorAgent()
        self.transcriber = TranscriberAgent()
        self.strategy_generator = StrategyGeneratorAgent()
        self.final_validator = FinalValidatorAgent()
        
        # Track processing state
        self.processing_calls = set()
        
        logger.info("Agent Pipeline initialized successfully")
    
    def process_call(self, file_path):
        """Process a phone call through the entire agent pipeline.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            dict: Final processing results
        """
        # Generate a unique ID for this call if not already in the filename
        call_id = os.path.splitext(os.path.basename(file_path))[0]
        if not call_id.startswith("call_"):
            call_id = f"call_{str(uuid.uuid4())[:8]}"
        
        # Check if already processing
        if file_path in self.processing_calls:
            logger.warning(f"Already processing {file_path}, skipping")
            return None
        
        # Mark as processing
        self.processing_calls.add(file_path)
        
        try:
            start_time = time.time()
            logger.info(f"Starting pipeline for call {call_id} ({file_path})")
            
            # Step 1: Audio Validation
            logger.info(f"Step 1: Audio Validation for {call_id}")
            audio_result = self.audio_validator.process(file_path)
            
            if not audio_result.get("is_valid", False):
                logger.warning(f"Audio validation failed for {call_id}: {audio_result.get('reason')}")
                processing_time = time.time() - start_time
                return {
                    "call_id": call_id,
                    "file_path": file_path,
                    "audio_validator": audio_result,
                    "status": "failed",
                    "stage": "audio_validation",
                    "processing_time": processing_time
                }
            
            # Step 2: Transcription and Emotion Analysis
            logger.info(f"Step 2: Transcription and Emotion Analysis for {call_id}")
            transcription_result = self.transcriber.process(audio_result)
            
            # Step 3: Strategy Generation
            logger.info(f"Step 3: Strategy Generation for {call_id}")
            strategy_result = self.strategy_generator.process(transcription_result)
            
            # Combine results for final validation
            pipeline_result = {
                "call_id": call_id,
                "file_path": file_path,
                "audio_validator": audio_result,
                "transcriber": transcription_result.get("transcriber", {}),
                "emotion_analyzer": transcription_result.get("emotion_analyzer", {}),
                "improvement_points": strategy_result.get("improvement_points", []),
                "sales_opportunities": strategy_result.get("sales_opportunities", []),
                "operational_suggestions": strategy_result.get("operational_suggestions", []),
                "priority_action": strategy_result.get("priority_action", ""),
                "reasoning": strategy_result.get("reasoning", "")
            }
            
            # Step 4: Final Validation
            logger.info(f"Step 4: Final Validation for {call_id}")
            final_result = self.final_validator.process(pipeline_result)
            
            # Check if we need to retry any component
            max_retries = 2
            retry_count = 0
            
            while final_result.get("needs_retry", False) and retry_count < max_retries:
                retry_count += 1
                retry_component = final_result.get("retry_component")
                logger.info(f"Retrying {retry_component} for {call_id} (attempt {retry_count})")
                
                if retry_component == "transcription":
                    # Retry transcription with different parameters
                    transcription_result = self.transcriber.process(audio_result)
                    strategy_result = self.strategy_generator.process(transcription_result)
                elif retry_component == "emotion_analysis":
                    # Retry emotion analysis with the same transcription
                    emotion_data = self.transcriber.analyze_emotions(transcription_result.get("transcriber", {}).get("text", ""))
                    transcription_result["emotion_analyzer"] = emotion_data
                    strategy_result = self.strategy_generator.process(transcription_result)
                elif retry_component == "strategy_generation":
                    # Retry strategy generation with the same transcription and emotion data
                    strategy_result = self.strategy_generator.process(transcription_result)
                
                # Update pipeline result
                pipeline_result = {
                    "call_id": call_id,
                    "file_path": file_path,
                    "audio_validator": audio_result,
                    "transcriber": transcription_result.get("transcriber", {}),
                    "emotion_analyzer": transcription_result.get("emotion_analyzer", {}),
                    "improvement_points": strategy_result.get("improvement_points", []),
                    "sales_opportunities": strategy_result.get("sales_opportunities", []),
                    "operational_suggestions": strategy_result.get("operational_suggestions", []),
                    "priority_action": strategy_result.get("priority_action", ""),
                    "reasoning": strategy_result.get("reasoning", "")
                }
                
                # Validate again
                final_result = self.final_validator.process(pipeline_result)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            final_result["processing_time"] = processing_time
            final_result["status"] = "completed"
            
            logger.info(f"Completed pipeline for call {call_id} in {processing_time:.2f} seconds")
            return final_result
            
        except Exception as e:
            logger.error(f"Error processing call {call_id}: {e}")
            processing_time = time.time() - start_time
            return {
                "call_id": call_id,
                "file_path": file_path,
                "status": "error",
                "error": str(e),
                "processing_time": processing_time
            }
        finally:
            # Remove from processing set
            self.processing_calls.discard(file_path)


def main():
    """Main entry point for the application."""
    logger.info("Starting LangChain Multi-Agent System for Phone Call Analysis")
    
    # Create agent pipeline
    pipeline = AgentPipeline()
    
    # Define callback for new audio files
    def process_audio_file(file_path):
        logger.info(f"New audio file detected: {file_path}")
        result = pipeline.process_call(file_path)
        if result:
            status = result.get("status", "unknown")
            if status == "completed":
                logger.info(f"Successfully processed {file_path}")
                logger.info(f"Report saved to {result.get('report_path', 'unknown')}")
            else:
                logger.warning(f"Failed to process {file_path}: {result.get('error', 'unknown error')}")
    
    # Start file monitor
    monitor = FileMonitor(
        directory_path=config.CALLS_DIR,
        callback=process_audio_file,
        file_extensions=[".mp3", ".wav", ".ogg", ".flac"]
    )
    
    try:
        monitor.start()
        logger.info(f"Monitoring {config.CALLS_DIR} for new audio files")
        logger.info("Press Ctrl+C to stop")
        
        # Keep the main thread running
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("Stopping the application")
        monitor.stop()
        logger.info("Application stopped")


if __name__ == "__main__":
    main()