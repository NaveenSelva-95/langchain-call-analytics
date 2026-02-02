"""Strategy Generator Agent for generating business insights and strategies."""

import json
from loguru import logger
from langchain.agents import Tool
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatOpenAI

import config


class StrategyGeneratorAgent:
    """Agent responsible for generating business strategies and insights."""
    
    def __init__(self):
        """Initialize the Strategy Generator Agent."""
        self.name = "Strategy Generator Agent"
        self.version = "1.0"
        self.config = config.AGENT_CONFIG["strategy_generator"]
        
        # Initialize LLM for strategy generation
        self.llm = ChatOpenAI(
            model_name=config.LLM_CONFIG["openai"]["model"],
            temperature=self.config["temperature"],
            max_tokens=self.config["max_tokens"],
            api_key=config.OPENAI_API_KEY
        )
        
        # Create strategy generation chain
        self.strategy_chain = self._create_strategy_chain()
        
        logger.info(f"Initialized {self.name} v{self.version}")
    
    def _create_strategy_chain(self):
        """Create a chain for generating business strategies."""
        template = """
        You are an expert business consultant specializing in customer service and sales strategy.
        Analyze the following phone call transcript and emotional analysis to generate actionable business strategies.
        
        Transcript:
        {transcript}
        
        Emotional Analysis:
        - Primary Emotion: {primary_emotion}
        - Overall Sentiment: {sentiment}
        - Customer Emotions: {customer_emotions}
        - Employee Emotions: {employee_emotions}
        
        Based on this information, generate actionable business strategies in the following areas:
        1. Customer Service Improvement Points
        2. Sales Opportunities
        3. Operational Suggestions
        
        Provide your analysis in the following JSON format:
        ```json
        {{
            "improvement_points": [
                "specific, actionable customer service improvement point 1",
                "specific, actionable customer service improvement point 2",
                ...
            ],
            "sales_opportunities": [
                "specific, actionable sales opportunity 1",
                "specific, actionable sales opportunity 2",
                ...
            ],
            "operational_suggestions": [
                "specific, actionable operational suggestion 1",
                "specific, actionable operational suggestion 2",
                ...
            ],
            "priority_action": "the single most important action to take",
            "reasoning": "brief explanation of your analysis and recommendations"
        }}
        ```
        
        Ensure your recommendations are:
        - Specific and actionable (not generic advice)
        - Directly related to the content of the call
        - Prioritized by potential business impact
        - Realistic to implement
        
        Provide ONLY the JSON response without any additional text.
        """
        
        prompt = PromptTemplate(
            input_variables=[
                "transcript", "primary_emotion", "sentiment",
                "customer_emotions", "employee_emotions"
            ],
            template=template
        )
        
        return LLMChain(llm=self.llm, prompt=prompt)
    
    def generate_strategies(self, transcript, emotion_data):
        """Generate business strategies based on transcript and emotion analysis.
        
        Args:
            transcript: Text transcript of the conversation
            emotion_data: Emotion analysis results
            
        Returns:
            dict: Generated business strategies
        """
        logger.info("Generating business strategies from transcript and emotion data")
        
        try:
            # Extract emotion data
            primary_emotion = emotion_data.get("primary_emotion", "neutral")
            sentiment = emotion_data.get("sentiment", "neutral")
            customer_emotions = emotion_data.get("customer_emotions", "No customer emotion data available")
            employee_emotions = emotion_data.get("employee_emotions", "No employee emotion data available")
            
            # Run strategy generation chain
            result = self.strategy_chain.run(
                transcript=transcript,
                primary_emotion=primary_emotion,
                sentiment=sentiment,
                customer_emotions=customer_emotions,
                employee_emotions=employee_emotions
            )
            
            # Parse the JSON result
            # The LLM might include markdown code block markers, so we need to clean that up
            result = result.strip()
            if result.startswith("```json"):
                result = result[7:]
            if result.endswith("```"):
                result = result[:-3]
            
            strategy_data = json.loads(result.strip())
            
            # Ensure all expected fields are present
            strategy_data.setdefault("improvement_points", [])
            strategy_data.setdefault("sales_opportunities", [])
            strategy_data.setdefault("operational_suggestions", [])
            strategy_data.setdefault("priority_action", "")
            strategy_data.setdefault("reasoning", "")
            
            return strategy_data
            
        except Exception as e:
            logger.error(f"Error generating strategies: {e}")
            return {
                "improvement_points": [],
                "sales_opportunities": [],
                "operational_suggestions": [],
                "priority_action": "",
                "reasoning": f"Error: {str(e)}",
                "error": str(e)
            }
    
    def process(self, transcription_result):
        """Process transcription and emotion analysis to generate business strategies.
        
        Args:
            transcription_result: Result from the Transcriber Agent
            
        Returns:
            dict: Processing results including generated strategies
        """
        # Extract data from transcription result
        call_id = transcription_result.get("call_id")
        file_path = transcription_result.get("file_path")
        transcription = transcription_result.get("transcriber", {})
        emotion_data = transcription_result.get("emotion_analyzer", {})
        
        logger.info(f"Processing strategy generation for call {call_id}")
        
        # Check if we have valid transcription
        if not transcription.get("text"):
            logger.warning(f"Skipping strategy generation due to empty transcription")
            return {
                "call_id": call_id,
                "file_path": file_path,
                "improvement_points": [],
                "sales_opportunities": [],
                "operational_suggestions": [],
                "priority_action": "",
                "reasoning": "Empty transcription",
                "error": "Empty transcription",
                "version": self.version
            }
        
        try:
            # Generate strategies
            strategy_data = self.generate_strategies(
                transcript=transcription["text"],
                emotion_data=emotion_data
            )
            
            # Prepare result
            result = {
                "call_id": call_id,
                "file_path": file_path,
                **strategy_data,
                "version": self.version
            }
            
            logger.info(f"Completed strategy generation for call {call_id}")
            return result
            
        except Exception as e:
            logger.error(f"Error in strategy generation pipeline: {e}")
            return {
                "call_id": call_id,
                "file_path": file_path,
                "improvement_points": [],
                "sales_opportunities": [],
                "operational_suggestions": [],
                "priority_action": "",
                "reasoning": f"Error: {str(e)}",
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
                name="generate_strategies",
                func=lambda x: self.generate_strategies(x["transcript"], x["emotion_data"]),
                description="Generates business strategies from transcript and emotion data"
            ),
            Tool(
                name="process_transcription",
                func=self.process,
                description="Processes transcription results to generate business strategies"
            )
        ]