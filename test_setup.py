"""Test script to verify the installation and dependencies."""

import os
import sys
import importlib.util
from pathlib import Path


def check_dependency(package_name):
    """Check if a Python package is installed."""
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        print(f"❌ {package_name} is NOT installed")
        return False
    else:
        print(f"✅ {package_name} is installed")
        return True


def check_api_key(env_var_name):
    """Check if an API key environment variable is set."""
    if os.environ.get(env_var_name):
        print(f"✅ {env_var_name} is set")
        return True
    else:
        print(f"❌ {env_var_name} is NOT set")
        return False


def check_directory(directory_path):
    """Check if a directory exists and is writable."""
    path = Path(directory_path)
    if not path.exists():
        print(f"❌ Directory {directory_path} does NOT exist")
        return False
    elif not os.access(path, os.W_OK):
        print(f"❌ Directory {directory_path} is NOT writable")
        return False
    else:
        print(f"✅ Directory {directory_path} exists and is writable")
        return True


def main():
    """Run the setup tests."""
    print("\n===== Testing LangChain Multi-Agent System Setup =====\n")
    
    # Add the project root to the Python path
    project_root = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, project_root)
    
    # Import config to check if it's valid
    try:
        import config
        print("✅ Config module imported successfully")
        
        # Check directories
        check_directory(config.CALLS_DIR)
        check_directory(config.REPORTS_DIR)
        
    except Exception as e:
        print(f"❌ Error importing config module: {e}")
        return
    
    # Check core dependencies
    print("\n----- Checking Core Dependencies -----")
    core_deps = [
        "langchain",
        "openai",
        "dotenv",
        "loguru",
    ]
    
    for dep in core_deps:
        check_dependency(dep)
    
    # Check audio processing dependencies
    print("\n----- Checking Audio Processing Dependencies -----")
    audio_deps = [
        "speech_recognition",
        "pydub",
        "numpy",
    ]
    
    for dep in audio_deps:
        check_dependency(dep)
    
    # Check optional Whisper dependency
    whisper_installed = check_dependency("whisper")
    if not whisper_installed:
        print("  Note: Whisper is optional. Will use Google Speech API for transcription.")
    
    # Check file monitoring dependencies
    print("\n----- Checking File Monitoring Dependencies -----")
    check_dependency("watchdog")
    
    # Check API dependencies
    print("\n----- Checking API Dependencies -----")
    api_deps = [
        "fastapi",
        "uvicorn",
    ]
    
    for dep in api_deps:
        check_dependency(dep)
    
    # Check NLP dependencies
    print("\n----- Checking NLP Dependencies -----")
    nlp_deps = [
        "transformers",
        "torch",
        "pandas",
    ]
    
    for dep in nlp_deps:
        check_dependency(dep)
    
    # Check API keys
    print("\n----- Checking API Keys -----")
    from dotenv import load_dotenv
    load_dotenv()
    
    check_api_key("OPENAI_API_KEY")
    check_api_key("GOOGLE_API_KEY")
    
    print("\n===== Setup Test Complete =====\n")


if __name__ == "__main__":
    main()