# LangChain Multi-Agent System for Phone Call Analysis

This project implements a multi-agent system using LangChain to automate the analysis of in-store phone call recordings. The system consists of 4 intelligent agents working in a pipeline to process, analyze, and generate insights from phone conversations.

## System Architecture

The system consists of four specialized agents:

1. **Audio Validator Agent**: Monitors a folder for new recordings and validates audio quality
2. **Transcriber & Emotion Analyzer Agent**: Converts speech to text and analyzes emotional tone
3. **Strategy Generator Agent**: Generates business insights and improvement strategies
4. **Final Validator Agent**: Reviews all outputs and ensures quality

## Tech Stack

- LangChain for agent orchestration and memory management
- Whisper / Google Speech API for transcription
- OpenAI / Cohere / Hugging Face models for sentiment/emotion analysis and strategy generation
- FastAPI for optional API access to the system
- FileSystem & Watchdog for monitoring folder updates

## Setup Instructions

### Prerequisites

- Python 3.9+
- pip (Python package manager)

### Installation

1. Clone this repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set up environment variables in a `.env` file:
   ```
   OPENAI_API_KEY=your_openai_api_key
   # Add other API keys as needed
   ```

### Running the System

1. Start the agent pipeline:
   ```bash
   python main.py
   ```
2. Place audio files in the `calls/` directory for processing
3. Check the `reports/` directory for generated insights

## Project Structure

```
├── agents/
│   ├── audio_validator.py
│   ├── transcriber.py
│   ├── strategy_generator.py
│   └── final_validator.py
├── utils/
│   ├── audio_processing.py
│   ├── file_monitor.py
│   └── report_generator.py
├── config.py
├── main.py
├── requirements.txt
├── calls/
└── reports/
```

## Sample Output

The system generates comprehensive reports that include:
- Audio quality assessment
- Full conversation transcription
- Emotional analysis with confidence scores
- Actionable business strategies
- Validation summary

## Error Handling

The Final Validator agent implements robust error handling and retry mechanisms to ensure reliable processing. If issues are detected in any stage, the relevant data is redirected to the responsible agent for reprocessing.