"""File monitoring utility to watch for new audio files."""

import time
import os
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from loguru import logger


class AudioFileHandler(FileSystemEventHandler):
    """Handler for audio file events in the monitored directory."""
    
    def __init__(self, callback, file_extensions=None):
        """Initialize the handler.
        
        Args:
            callback: Function to call when a new audio file is detected
            file_extensions: List of file extensions to monitor (e.g., ['.mp3', '.wav'])
        """
        self.callback = callback
        self.file_extensions = file_extensions or [".mp3", ".wav", ".ogg", ".flac"]
        self.processed_files = set()
        
    def on_created(self, event):
        """Handle file creation events."""
        if not event.is_directory:
            file_path = event.src_path
            _, ext = os.path.splitext(file_path)
            
            if ext.lower() in self.file_extensions:
                # Wait a moment to ensure the file is fully written
                self._wait_for_file_ready(file_path)
                
                if file_path not in self.processed_files:
                    logger.info(f"New audio file detected: {file_path}")
                    self.processed_files.add(file_path)
                    self.callback(file_path)
    
    def _wait_for_file_ready(self, file_path, timeout=10, check_interval=0.5):
        """Wait until the file is fully written and ready for processing.
        
        Args:
            file_path: Path to the file
            timeout: Maximum time to wait in seconds
            check_interval: Time between size checks in seconds
        """
        start_time = time.time()
        last_size = -1
        
        while time.time() - start_time < timeout:
            if not os.path.exists(file_path):
                time.sleep(check_interval)
                continue
                
            current_size = os.path.getsize(file_path)
            if current_size == last_size and current_size > 0:
                # File size has stabilized
                return True
            
            last_size = current_size
            time.sleep(check_interval)
        
        logger.warning(f"Timeout waiting for file to stabilize: {file_path}")
        return False


class FileMonitor:
    """Monitor a directory for new audio files."""
    
    def __init__(self, directory_path, callback, file_extensions=None):
        """Initialize the file monitor.
        
        Args:
            directory_path: Path to the directory to monitor
            callback: Function to call when a new audio file is detected
            file_extensions: List of file extensions to monitor
        """
        self.directory_path = Path(directory_path)
        self.callback = callback
        self.file_extensions = file_extensions
        self.observer = None
        
        # Create the directory if it doesn't exist
        self.directory_path.mkdir(exist_ok=True)
    
    def start(self):
        """Start monitoring the directory."""
        event_handler = AudioFileHandler(self.callback, self.file_extensions)
        self.observer = Observer()
        self.observer.schedule(event_handler, str(self.directory_path), recursive=False)
        self.observer.start()
        
        logger.info(f"Started monitoring directory: {self.directory_path}")
        
        # Process any existing files in the directory
        self._process_existing_files(event_handler)
    
    def _process_existing_files(self, event_handler):
        """Process any existing audio files in the directory."""
        for file_path in self.directory_path.glob("*"):
            if file_path.is_file() and file_path.suffix.lower() in event_handler.file_extensions:
                if str(file_path) not in event_handler.processed_files:
                    logger.info(f"Processing existing audio file: {file_path}")
                    event_handler.processed_files.add(str(file_path))
                    self.callback(str(file_path))
    
    def stop(self):
        """Stop monitoring the directory."""
        if self.observer:
            self.observer.stop()
            self.observer.join()
            logger.info(f"Stopped monitoring directory: {self.directory_path}")