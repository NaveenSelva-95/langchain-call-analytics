"""Example script to demonstrate the LangChain Multi-Agent System."""

import os
import sys
import time
from pathlib import Path
from loguru import logger

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the agent pipeline
from main import AgentPipeline
import config


def process_example_file():
    """Process an example audio file to demonstrate the system."""
    # Check if example file exists
    example_file = Path(config.CALLS_DIR) / "example_call.wav"
    
    if not example_file.exists():
        logger.warning(f"Example file {example_file} not found. Please add an audio file to the calls directory.")
        logger.info("You can use any .mp3, .wav, .ogg, or .flac file for testing.")
        logger.info(f"Place the file in {config.CALLS_DIR} and rename it to 'example_call.wav' or update this script.")
        return
    
    logger.info(f"Processing example file: {example_file}")
    
    # Create agent pipeline
    pipeline = AgentPipeline()
    
    # Process the call
    result = pipeline.process_call(str(example_file))
    
    if result:
        status = result.get("status", "unknown")
        if status == "completed":
            logger.info(f"Successfully processed {example_file}")
            logger.info(f"Report saved to {result.get('report_path', 'unknown')}")
            
            # Display some key insights
            print("\n" + "=" * 50)
            print("CALL ANALYSIS SUMMARY")
            print("=" * 50)
            
            # Transcription excerpt (first 200 chars)
            transcript = result.get("transcriber", {}).get("text", "")
            print(f"\nTranscription excerpt:")
            print(f"{transcript[:200]}..." if len(transcript) > 200 else transcript)
            
            # Emotional analysis
            emotion_data = result.get("emotion_analyzer", {})
            print(f"\nPrimary emotion: {emotion_data.get('primary_emotion', 'unknown')}")
            print(f"Overall sentiment: {emotion_data.get('sentiment', 'unknown')}")
            
            # Top strategies
            print(f"\nTop improvement point:")
            improvement_points = result.get("improvement_points", [])
            if improvement_points:
                print(f"- {improvement_points[0]}")
            else:
                print("None identified")
                
            print(f"\nTop sales opportunity:")
            sales_opportunities = result.get("sales_opportunities", [])
            if sales_opportunities:
                print(f"- {sales_opportunities[0]}")
            else:
                print("None identified")
            
            print(f"\nPriority action:")
            print(f"{result.get('priority_action', 'None identified')}")
            
            print("\n" + "=" * 50)
            print(f"Full report available at: {result.get('report_path', 'unknown')}")
            print("=" * 50 + "\n")
        else:
            logger.warning(f"Failed to process {example_file}: {result.get('error', 'unknown error')}")
    else:
        logger.error(f"No result returned from pipeline")


def main():
    """Main entry point for the example script."""
    logger.info("Starting LangChain Multi-Agent System Example")
    
    # Process example file
    process_example_file()
    
    logger.info("Example completed")


if __name__ == "__main__":
    main()