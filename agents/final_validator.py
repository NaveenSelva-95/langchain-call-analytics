"""Final Validator Agent for validating the entire processing pipeline."""

import json
from loguru import logger
from langchain.agents import Tool
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatOpenAI

import config
from utils.report_generator import ReportGenerator


class FinalValidatorAgent:
    """Agent responsible for validating the entire processing pipeline."""
    
    def __init__(self):
        """Initialize the Final Validator Agent."""
        self.name = "Final Validator Agent"
        self.version = "1.0"
        self.config = config.AGENT_CONFIG["final_validator"]
        
        # Initialize LLM for validation
        self.llm = ChatOpenAI(
            model_name=config.LLM_CONFIG["openai"]["model"],
            temperature=0.2,  # Low temperature for more deterministic responses
            api_key=config.OPENAI_API_KEY
        )
        
        # Create validation chain
        self.validation_chain = self._create_validation_chain()
        
        # Initialize report generator
        self.report_generator = ReportGenerator(config.REPORTS_DIR)
        
        # Track retry attempts
        self.retry_counts = {}
        
        logger.info(f"Initialized {self.name} v{self.version}")
    
    def _create_validation_chain(self):
        """Create a chain for validating the processing pipeline."""
        template = """
        You are an expert quality assurance specialist for a call analysis system.
        Your task is to validate the outputs from the entire processing pipeline.
        
        Audio Quality Information:
        - Duration: {audio_duration} seconds
        - Quality Score: {audio_quality_score}
        - Has Speech: {has_speech}
        
        Transcription Information:
        - Confidence: {transcription_confidence}
        - Language: {transcription_language}
        
        Transcript:
        {transcript}
        
        Emotional Analysis:
        - Primary Emotion: {primary_emotion}
        - Sentiment: {sentiment}
        
        Generated Strategies:
        - Improvement Points: {improvement_points}
        - Sales Opportunities: {sales_opportunities}
        - Operational Suggestions: {operational_suggestions}
        - Priority Action: {priority_action}
        
        Evaluate the quality and consistency of these outputs. Check for:
        1. Transcription quality and accuracy
        2. Emotion analysis consistency with transcript content
        3. Strategy relevance and actionability
        4. Overall coherence of the analysis
        
        Provide your validation in the following JSON format:
        ```json
        {{
            "is_valid": true/false,
            "confidence_score": 0.0-1.0,
            "issues": [
                {{
                    "component": "transcription/emotion_analysis/strategy_generation",
                    "issue": "description of the issue",
                    "severity": "high/medium/low",
                    "recommendation": "how to fix or improve"
                }},
                ...
            ],
            "notes": "overall assessment and recommendations"
        }}
        ```
        
        Provide ONLY the JSON response without any additional text.
        """
        
        prompt = PromptTemplate(
            input_variables=[
                "audio_duration", "audio_quality_score", "has_speech",
                "transcription_confidence", "transcription_language", "transcript",
                "primary_emotion", "sentiment",
                "improvement_points", "sales_opportunities", "operational_suggestions", "priority_action"
            ],
            template=template
        )
        
        return LLMChain(llm=self.llm, prompt=prompt)
    
    def validate(self, pipeline_result):
        """Validate the results from the entire processing pipeline.
        
        Args:
            pipeline_result: Combined results from all previous agents
            
        Returns:
            dict: Validation results
        """
        logger.info(f"Validating pipeline results for call {pipeline_result.get('call_id')}")
        
        try:
            # Extract data from pipeline result
            call_id = pipeline_result.get("call_id")
            file_path = pipeline_result.get("file_path")
            
            # Audio data
            audio_data = pipeline_result.get("audio_validator", {})
            audio_duration = audio_data.get("duration", 0)
            audio_quality_score = audio_data.get("quality_score", 0)
            has_speech = audio_data.get("has_speech", False)
            
            # Transcription data
            transcription_data = pipeline_result.get("transcriber", {})
            transcript = transcription_data.get("text", "")
            transcription_confidence = transcription_data.get("confidence", 0)
            transcription_language = transcription_data.get("language", "en")
            
            # Emotion data
            emotion_data = pipeline_result.get("emotion_analyzer", {})
            primary_emotion = emotion_data.get("primary_emotion", "neutral")
            sentiment = emotion_data.get("sentiment", "neutral")
            
            # Strategy data
            improvement_points = pipeline_result.get("improvement_points", [])
            sales_opportunities = pipeline_result.get("sales_opportunities", [])
            operational_suggestions = pipeline_result.get("operational_suggestions", [])
            priority_action = pipeline_result.get("priority_action", "")
            
            # Format lists for the prompt
            improvement_points_str = "\n- " + "\n- ".join(improvement_points) if improvement_points else "None"
            sales_opportunities_str = "\n- " + "\n- ".join(sales_opportunities) if sales_opportunities else "None"
            operational_suggestions_str = "\n- " + "\n- ".join(operational_suggestions) if operational_suggestions else "None"
            
            # Run validation chain
            result = self.validation_chain.run(
                audio_duration=audio_duration,
                audio_quality_score=audio_quality_score,
                has_speech=has_speech,
                transcription_confidence=transcription_confidence,
                transcription_language=transcription_language,
                transcript=transcript,
                primary_emotion=primary_emotion,
                sentiment=sentiment,
                improvement_points=improvement_points_str,
                sales_opportunities=sales_opportunities_str,
                operational_suggestions=operational_suggestions_str,
                priority_action=priority_action
            )
            
            # Parse the JSON result
            # The LLM might include markdown code block markers, so we need to clean that up
            result = result.strip()
            if result.startswith("```json"):
                result = result[7:]
            if result.endswith("```"):
                result = result[:-3]
            
            validation_data = json.loads(result.strip())
            
            # Add retry count
            retry_count = self.retry_counts.get(call_id, 0)
            validation_data["retry_count"] = retry_count
            
            # Check if we need to retry any component
            needs_retry = False
            retry_component = None
            
            if not validation_data.get("is_valid", False):
                # Check if we can retry
                if retry_count < self.config["max_retries"]:
                    # Identify which component to retry
                    for issue in validation_data.get("issues", []):
                        component = issue.get("component")
                        severity = issue.get("severity")
                        
                        if severity in ["high", "medium"] and component in [
                            "transcription", "emotion_analysis", "strategy_generation"
                        ]:
                            retry_component = component
                            needs_retry = True
                            break
                    
                    if needs_retry:
                        # Increment retry count
                        self.retry_counts[call_id] = retry_count + 1
                        validation_data["needs_retry"] = True
                        validation_data["retry_component"] = retry_component
                        logger.info(f"Requesting retry for {retry_component} (attempt {retry_count + 1})")
                else:
                    logger.warning(f"Max retries reached for call {call_id}")
                    validation_data["notes"] += " Max retries reached, accepting results despite issues."
                    validation_data["is_valid"] = True  # Force accept after max retries
            
            return validation_data
            
        except Exception as e:
            logger.error(f"Error validating pipeline results: {e}")
            return {
                "is_valid": False,
                "confidence_score": 0.0,
                "issues": [
                    {
                        "component": "validation",
                        "issue": f"Validation error: {str(e)}",
                        "severity": "high",
                        "recommendation": "Check system logs for details"
                    }
                ],
                "notes": f"Error during validation: {str(e)}",
                "retry_count": self.retry_counts.get(pipeline_result.get("call_id", ""), 0),
                "error": str(e)
            }
    
    def process(self, pipeline_result):
        """Process and validate the entire pipeline result.
        
        Args:
            pipeline_result: Combined results from all previous agents
            
        Returns:
            dict: Final processing results including validation and report
        """
        logger.info(f"Final validation for call {pipeline_result.get('call_id')}")
        
        try:
            # Validate the pipeline result
            validation_result = self.validate(pipeline_result)
            
            # Check if we need to retry any component
            if validation_result.get("needs_retry", False):
                return {
                    **pipeline_result,
                    "final_validator": validation_result,
                    "needs_retry": True,
                    "retry_component": validation_result.get("retry_component"),
                    "version": self.version
                }
            
            # Generate the final report
            call_data = {
                **pipeline_result,
                "final_validator": validation_result
            }
            
            report_path, report_data = self.report_generator.generate_report(call_data)
            
            # Prepare final result
            result = {
                **call_data,
                "report_path": report_path,
                "version": self.version
            }
            
            logger.info(f"Completed final validation for call {pipeline_result.get('call_id')}")
            return result
            
        except Exception as e:
            logger.error(f"Error in final validation pipeline: {e}")
            return {
                **pipeline_result,
                "final_validator": {
                    "is_valid": False,
                    "confidence_score": 0.0,
                    "issues": [
                        {
                            "component": "validation",
                            "issue": f"Processing error: {str(e)}",
                            "severity": "high",
                            "recommendation": "Check system logs for details"
                        }
                    ],
                    "notes": f"Error during processing: {str(e)}",
                    "retry_count": self.retry_counts.get(pipeline_result.get("call_id", ""), 0)
                },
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
                name="validate_pipeline",
                func=self.validate,
                description="Validates the results from the entire processing pipeline"
            ),
            Tool(
                name="process_pipeline",
                func=self.process,
                description="Processes and validates the entire pipeline result"
            )
        ]