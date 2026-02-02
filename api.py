"""FastAPI server for the LangChain Multi-Agent System."""

import os
import json
from typing import List, Optional
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger

import config
from main import AgentPipeline

# Initialize FastAPI app
app = FastAPI(
    title="Phone Call Analysis API",
    description="API for the LangChain Multi-Agent System for Phone Call Analysis",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Initialize agent pipeline
pipeline = AgentPipeline()

# Track background tasks
processing_tasks = {}


class ProcessingStatus(BaseModel):
    """Model for processing status response."""
    call_id: str
    status: str
    stage: Optional[str] = None
    error: Optional[str] = None
    processing_time: Optional[float] = None
    report_path: Optional[str] = None


class ReportSummary(BaseModel):
    """Model for report summary response."""
    report_id: str
    call_id: str
    timestamp: str
    file_name: str
    primary_emotion: str
    sentiment: str
    is_valid: bool
    confidence_score: float


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Phone Call Analysis API is running"}


@app.post("/upload", response_model=ProcessingStatus)
async def upload_audio(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload and process an audio file."""
    try:
        # Generate a unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"call_{timestamp}_{file.filename}"
        file_path = os.path.join(config.CALLS_DIR, filename)
        
        # Save the uploaded file
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())
        
        # Generate call ID
        call_id = f"call_{timestamp}"
        
        # Process in background
        background_tasks.add_task(process_audio_file, file_path, call_id)
        
        # Return initial status
        return ProcessingStatus(
            call_id=call_id,
            status="processing",
            stage="upload_complete"
        )
        
    except Exception as e:
        logger.error(f"Error uploading file: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def process_audio_file(file_path: str, call_id: str):
    """Process an audio file in the background."""
    try:
        # Update status
        processing_tasks[call_id] = {"status": "processing", "stage": "audio_validation"}
        
        # Process the call
        result = pipeline.process_call(file_path)
        
        # Update status
        if result:
            processing_tasks[call_id] = {
                "status": result.get("status", "unknown"),
                "stage": "completed" if result.get("status") == "completed" else result.get("stage", "unknown"),
                "error": result.get("error"),
                "processing_time": result.get("processing_time"),
                "report_path": result.get("report_path")
            }
        else:
            processing_tasks[call_id] = {"status": "failed", "error": "Processing returned no result"}
            
    except Exception as e:
        logger.error(f"Error processing file: {e}")
        processing_tasks[call_id] = {"status": "error", "error": str(e)}


@app.get("/status/{call_id}", response_model=ProcessingStatus)
async def get_status(call_id: str):
    """Get the processing status for a call."""
    if call_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Call ID not found")
    
    task_status = processing_tasks[call_id]
    return ProcessingStatus(
        call_id=call_id,
        **task_status
    )


@app.get("/reports", response_model=List[ReportSummary])
async def list_reports(limit: int = Query(10, ge=1, le=100)):
    """List available reports."""
    try:
        reports = []
        report_files = list(Path(config.REPORTS_DIR).glob("*.json"))[:limit]
        
        for report_file in report_files:
            try:
                with open(report_file, "r", encoding="utf-8") as f:
                    report_data = json.load(f)
                
                reports.append(ReportSummary(
                    report_id=report_data.get("report_id", ""),
                    call_id=report_data.get("call_details", {}).get("call_id", ""),
                    timestamp=report_data.get("timestamp", ""),
                    file_name=report_data.get("call_details", {}).get("file_name", ""),
                    primary_emotion=report_data.get("emotional_analysis", {}).get("primary_emotion", ""),
                    sentiment=report_data.get("emotional_analysis", {}).get("overall_sentiment", ""),
                    is_valid=report_data.get("validation", {}).get("is_valid", False),
                    confidence_score=report_data.get("validation", {}).get("confidence_score", 0.0)
                ))
            except Exception as e:
                logger.error(f"Error reading report {report_file}: {e}")
        
        return reports
        
    except Exception as e:
        logger.error(f"Error listing reports: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports/{report_id}")
async def get_report(report_id: str):
    """Get a specific report by ID."""
    try:
        # Find the report file
        report_path = None
        for file_path in Path(config.REPORTS_DIR).glob("*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    report_data = json.load(f)
                    if report_data.get("report_id") == report_id:
                        report_path = file_path
                        break
            except:
                continue
        
        if not report_path:
            raise HTTPException(status_code=404, detail="Report not found")
        
        # Return the report file
        return FileResponse(
            path=report_path,
            media_type="application/json",
            filename=f"report_{report_id}.json"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting report: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports/{report_id}/summary")
async def get_report_summary(report_id: str):
    """Get a human-readable summary of a report."""
    try:
        # Find the report file
        json_path = None
        for file_path in Path(config.REPORTS_DIR).glob("*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    report_data = json.load(f)
                    if report_data.get("report_id") == report_id:
                        json_path = file_path
                        break
            except:
                continue
        
        if not json_path:
            raise HTTPException(status_code=404, detail="Report not found")
        
        # Look for the corresponding text summary
        txt_path = json_path.with_suffix(".txt")
        if not txt_path.exists():
            raise HTTPException(status_code=404, detail="Report summary not found")
        
        # Return the summary file
        return FileResponse(
            path=txt_path,
            media_type="text/plain",
            filename=f"report_{report_id}_summary.txt"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting report summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def start():
    """Start the FastAPI server using uvicorn."""
    import uvicorn
    uvicorn.run(
        "api:app",
        host=config.API_HOST,
        port=config.API_PORT,
        workers=config.API_WORKERS
    )


if __name__ == "__main__":
    start()