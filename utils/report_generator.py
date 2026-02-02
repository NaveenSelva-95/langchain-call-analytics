"""Utility for generating and formatting analysis reports."""

import json
import os
from datetime import datetime
from pathlib import Path
import pandas as pd
from loguru import logger


class ReportGenerator:
    """Generate and format analysis reports from agent outputs."""
    
    def __init__(self, output_dir):
        """Initialize the report generator.
        
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def generate_report(self, call_data):
        """Generate a comprehensive report from the agent outputs.
        
        Args:
            call_data: Dictionary containing all data from the agent pipeline
            
        Returns:
            tuple: (report_path, report_data)
        """
        # Create a unique filename based on timestamp and call ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        call_id = call_data.get("call_id", "unknown")
        filename = f"report_{timestamp}_{call_id}.json"
        report_path = self.output_dir / filename
        
        # Format the report data
        report_data = self._format_report_data(call_data)
        
        # Save the report as JSON
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Generated report: {report_path}")
        
        # Generate a human-readable summary
        summary_path = report_path.with_suffix(".txt")
        self._generate_summary(report_data, summary_path)
        
        return str(report_path), report_data
    
    def _format_report_data(self, call_data):
        """Format the raw agent data into a structured report.
        
        Args:
            call_data: Dictionary containing all data from the agent pipeline
            
        Returns:
            dict: Formatted report data
        """
        # Extract data from each agent's output
        audio_data = call_data.get("audio_validator", {})
        transcription_data = call_data.get("transcriber", {})
        emotion_data = call_data.get("emotion_analyzer", {})
        strategy_data = call_data.get("strategy_generator", {})
        validation_data = call_data.get("final_validator", {})
        
        # Format into a structured report
        report = {
            "report_id": f"REP_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "timestamp": datetime.now().isoformat(),
            "call_details": {
                "call_id": call_data.get("call_id", "unknown"),
                "file_name": os.path.basename(call_data.get("file_path", "unknown")),
                "duration_seconds": audio_data.get("duration", 0),
                "quality_score": audio_data.get("quality_score", 0),
            },
            "transcription": {
                "full_text": transcription_data.get("text", ""),
                "language": transcription_data.get("language", "en"),
                "confidence": transcription_data.get("confidence", 0),
            },
            "emotional_analysis": {
                "primary_emotion": emotion_data.get("primary_emotion", "neutral"),
                "emotion_scores": emotion_data.get("emotion_scores", {}),
                "overall_sentiment": emotion_data.get("sentiment", "neutral"),
            },
            "business_strategies": {
                "improvement_points": strategy_data.get("improvement_points", []),
                "sales_opportunities": strategy_data.get("sales_opportunities", []),
                "operational_suggestions": strategy_data.get("operational_suggestions", []),
            },
            "validation": {
                "is_valid": validation_data.get("is_valid", False),
                "confidence_score": validation_data.get("confidence_score", 0),
                "validation_notes": validation_data.get("notes", ""),
                "retry_count": validation_data.get("retry_count", 0),
            },
            "processing_metadata": {
                "processing_time": call_data.get("processing_time", 0),
                "agent_versions": {
                    "audio_validator": audio_data.get("version", "1.0"),
                    "transcriber": transcription_data.get("version", "1.0"),
                    "emotion_analyzer": emotion_data.get("version", "1.0"),
                    "strategy_generator": strategy_data.get("version", "1.0"),
                    "final_validator": validation_data.get("version", "1.0"),
                },
            },
        }
        
        return report
    
    def _generate_summary(self, report_data, output_path):
        """Generate a human-readable summary of the report.
        
        Args:
            report_data: Formatted report data
            output_path: Path to save the summary
        """
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"CALL ANALYSIS REPORT\n")
            f.write(f"===================\n\n")
            
            # Call details
            f.write(f"Call ID: {report_data['call_details']['call_id']}\n")
            f.write(f"File: {report_data['call_details']['file_name']}\n")
            f.write(f"Duration: {report_data['call_details']['duration_seconds']:.2f} seconds\n")
            f.write(f"Quality Score: {report_data['call_details']['quality_score']:.2f}/1.0\n\n")
            
            # Transcription
            f.write(f"TRANSCRIPTION\n")
            f.write(f"--------------\n")
            f.write(f"{report_data['transcription']['full_text']}\n\n")
            
            # Emotional Analysis
            f.write(f"EMOTIONAL ANALYSIS\n")
            f.write(f"------------------\n")
            f.write(f"Primary Emotion: {report_data['emotional_analysis']['primary_emotion']}\n")
            f.write(f"Overall Sentiment: {report_data['emotional_analysis']['overall_sentiment']}\n")
            f.write(f"Emotion Scores:\n")
            
            for emotion, score in report_data['emotional_analysis']['emotion_scores'].items():
                f.write(f"  - {emotion}: {score:.2f}\n")
            f.write("\n")
            
            # Business Strategies
            f.write(f"BUSINESS STRATEGIES\n")
            f.write(f"-------------------\n")
            
            f.write(f"Improvement Points:\n")
            for i, point in enumerate(report_data['business_strategies']['improvement_points'], 1):
                f.write(f"  {i}. {point}\n")
            f.write("\n")
            
            f.write(f"Sales Opportunities:\n")
            for i, opp in enumerate(report_data['business_strategies']['sales_opportunities'], 1):
                f.write(f"  {i}. {opp}\n")
            f.write("\n")
            
            f.write(f"Operational Suggestions:\n")
            for i, sugg in enumerate(report_data['business_strategies']['operational_suggestions'], 1):
                f.write(f"  {i}. {sugg}\n")
            f.write("\n")
            
            # Validation
            f.write(f"VALIDATION\n")
            f.write(f"-----------\n")
            f.write(f"Valid: {'Yes' if report_data['validation']['is_valid'] else 'No'}\n")
            f.write(f"Confidence: {report_data['validation']['confidence_score']:.2f}/1.0\n")
            f.write(f"Notes: {report_data['validation']['validation_notes']}\n")
            
            # Footer
            f.write(f"\n\nGenerated on: {report_data['timestamp']}\n")
        
        logger.info(f"Generated summary report: {output_path}")
    
    def export_to_csv(self, report_paths, output_path=None):
        """Export multiple reports to a CSV file for analysis.
        
        Args:
            report_paths: List of paths to JSON report files
            output_path: Path to save the CSV file (optional)
            
        Returns:
            str: Path to the CSV file
        """
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.output_dir / f"report_summary_{timestamp}.csv"
        
        # Load all reports
        reports = []
        for path in report_paths:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    reports.append(json.load(f))
            except Exception as e:
                logger.error(f"Error loading report {path}: {e}")
        
        if not reports:
            logger.warning("No valid reports found for CSV export")
            return None
        
        # Extract key data for the CSV
        csv_data = []
        for report in reports:
            row = {
                "report_id": report.get("report_id", ""),
                "timestamp": report.get("timestamp", ""),
                "call_id": report.get("call_details", {}).get("call_id", ""),
                "file_name": report.get("call_details", {}).get("file_name", ""),
                "duration": report.get("call_details", {}).get("duration_seconds", 0),
                "quality_score": report.get("call_details", {}).get("quality_score", 0),
                "primary_emotion": report.get("emotional_analysis", {}).get("primary_emotion", ""),
                "sentiment": report.get("emotional_analysis", {}).get("overall_sentiment", ""),
                "is_valid": report.get("validation", {}).get("is_valid", False),
                "confidence_score": report.get("validation", {}).get("confidence_score", 0),
                "retry_count": report.get("validation", {}).get("retry_count", 0),
                "processing_time": report.get("processing_metadata", {}).get("processing_time", 0),
            }
            csv_data.append(row)
        
        # Create DataFrame and export to CSV
        df = pd.DataFrame(csv_data)
        df.to_csv(output_path, index=False)
        
        logger.info(f"Exported {len(csv_data)} reports to CSV: {output_path}")
        return str(output_path)