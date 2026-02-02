"""Utility functions for audio processing and analysis."""

import os
import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_nonsilent
import speech_recognition as sr


def load_audio(file_path):
    """Load an audio file and return an AudioSegment object.
    
    Args:
        file_path: Path to the audio file
        
    Returns:
        AudioSegment object
    """
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()[1:]  # Remove the dot and convert to lowercase
    
    if ext in ["mp3", "wav", "ogg", "flac"]:
        return AudioSegment.from_file(file_path, format=ext)
    else:
        raise ValueError(f"Unsupported audio format: {ext}")


def check_audio_quality(audio_segment, min_duration_seconds=5, max_silence_percentage=0.7):
    """Check if the audio meets quality standards.
    
    Args:
        audio_segment: AudioSegment object
        min_duration_seconds: Minimum duration in seconds
        max_silence_percentage: Maximum percentage of silence allowed
        
    Returns:
        tuple: (is_valid, reason)
    """
    # Check duration
    duration_seconds = len(audio_segment) / 1000
    if duration_seconds < min_duration_seconds:
        return False, f"Audio too short: {duration_seconds:.2f}s < {min_duration_seconds}s"
    
    # Check for silence
    non_silent_ranges = detect_nonsilent(
        audio_segment, 
        min_silence_len=500,
        silence_thresh=audio_segment.dBFS - 16
    )
    
    if not non_silent_ranges:
        return False, "No speech detected"
    
    total_non_silent_ms = sum((end - start) for start, end in non_silent_ranges)
    non_silent_percentage = total_non_silent_ms / len(audio_segment)
    
    if non_silent_percentage < (1 - max_silence_percentage):
        return False, f"Too much silence: {(1-non_silent_percentage)*100:.2f}% > {max_silence_percentage*100:.2f}%"
    
    return True, "Audio quality acceptable"


def detect_human_speech(audio_segment, sample_duration_ms=5000):
    """Detect if the audio contains human speech.
    
    Args:
        audio_segment: AudioSegment object
        sample_duration_ms: Duration of sample to check in milliseconds
        
    Returns:
        bool: True if human speech is detected
    """
    # Take a sample from the middle of the audio
    if len(audio_segment) <= sample_duration_ms:
        sample = audio_segment
    else:
        middle = len(audio_segment) // 2
        start = max(0, middle - (sample_duration_ms // 2))
        sample = audio_segment[start:start + sample_duration_ms]
    
    # Export sample to WAV for speech recognition
    sample_path = "temp_sample.wav"
    sample.export(sample_path, format="wav")
    
    # Use speech recognition to detect human speech
    recognizer = sr.Recognizer()
    with sr.AudioFile(sample_path) as source:
        audio_data = recognizer.record(source)
        
    try:
        # Just checking if speech is recognized, not using the result
        recognizer.recognize_google(audio_data, show_all=True)
        is_speech = True
    except sr.UnknownValueError:
        is_speech = False
    except Exception as e:
        print(f"Error detecting speech: {e}")
        is_speech = False
    
    # Clean up
    if os.path.exists(sample_path):
        os.remove(sample_path)
    
    return is_speech


def calculate_audio_features(audio_segment):
    """Calculate audio features for quality assessment.
    
    Args:
        audio_segment: AudioSegment object
        
    Returns:
        dict: Audio features
    """
    # Convert to numpy array for analysis
    samples = np.array(audio_segment.get_array_of_samples())
    
    # Normalize
    if audio_segment.sample_width == 2:  # 16-bit
        samples = samples / 32768.0
    elif audio_segment.sample_width == 4:  # 32-bit
        samples = samples / 2147483648.0
    
    # Calculate features
    features = {
        "duration": len(audio_segment) / 1000,  # seconds
        "sample_rate": audio_segment.frame_rate,
        "channels": audio_segment.channels,
        "rms": np.sqrt(np.mean(samples**2)),  # Root mean square (volume)
        "peak": np.max(np.abs(samples)),  # Peak amplitude
        "dynamic_range": np.max(samples) - np.min(samples),
    }
    
    return features