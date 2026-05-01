from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Type, Union
import json
import time

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser, JsonOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from pydantic import BaseModel, Field, ValidationError

from ..tools import Config, Logger, Utils


class AgentStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    ERROR = "error"
    RETRYING = "retrying"


class AgentType(Enum):
    LITERATURE_READER = "literature_reader"
    KNOWLEDGE_GAP_DETECTOR = "knowledge_gap_detector"
    HYPOTHESIS_GENERATOR = "hypothesis_generator"
    VALIDATOR = "validator"
    COORDINATOR = "coordinator"


@dataclass
class AgentMessage:
    message_id: str
    sender_id: str
    recipient_id: Optional[str] = None
    message_type: str = "information"
    content: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: Utils.timestamp())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "message_type": self.message_type,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }


@dataclass
class AgentResponse:
    success: bool
    data: Any = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "errors": self.errors,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }

    @classmethod
    def from_error(cls, error_message: str, **kwargs) -> "AgentResponse":
        return cls(success=False, errors=[error_message], metadata=kwargs)

    @classmethod
    def from_data(cls, data: Any, **kwargs) -> "AgentResponse":
        return cls(success=True, data=data, metadata=kwargs)


@dataclass
class LLMCallResult:
    success: bool
    content: Optional[str] = None
    parsed_output: Optional[Any] = None
    error: Optional[str] = None
    token_usage: Dict[str, int] = field(default_factory=dict)
    response_metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time: float = 0.0
    retry_count: int = 0


def with_retry(max_retries: int = 3, base_delay: float = 1.0):
    """Decorator for retry logic on LLM calls."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            last_error = None
            for attempt in range(max_retries):
                try:
                    result = func(self, *args, **kwargs)
                    if attempt > 0:
                        self.logger.info(f"LLM call succeeded on attempt {attempt + 1}/{max_retries}")
                    return result
                except Exception as e:
                    last_error = e
                    delay = base_delay * (2 ** attempt)
                    self.logger.warning(
                        f"LLM call failed on attempt {attempt + 1}/{max_retries}: {e}. "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
            
            self.logger.error(f"LLM call failed after {max_retries} attempts: {last_error}")
            return LLMCallResult(
                success=False,
                error=str(last_error),
                retry_count=max_retries,
            )
        return wrapper
    return decorator


class AgentMemory:
    """Memory management for agents - stores conversation history and context."""
    
    def __init__(self, max_messages: int = 100, logger: Optional[Logger] = None):
        self.max_messages = max_messages
        self.logger = logger or Logger()
        self._messages: List[BaseMessage] = []
        self._knowledge: Dict[str, Any] = {}
        self._entities: Dict[str, Any] = {}
        self._relationships: List[Dict[str, Any]] = []

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)
        if len(self._messages) > self.max_messages:
            removed = self._messages.pop(0)
            self.logger.debug(f"Memory trimmed: removed old message of type {type(removed).__name__}")

    def add_system_message(self, content: str) -> None:
        self.add_message(SystemMessage(content=content))

    def add_human_message(self, content: str) -> None:
        self.add_message(HumanMessage(content=content))

    def add_ai_message(self, content: str) -> None:
        self.add_message(AIMessage(content=content))

    def get_messages(self) -> List[BaseMessage]:
        return self._messages.copy()

    def get_recent_messages(self, n: int = 10) -> List[BaseMessage]:
        return self._messages[-n:]

    def clear_messages(self) -> None:
        self._messages = []
        self.logger.info("Agent conversation memory cleared")

    def store_knowledge(self, key: str, value: Any) -> None:
        self._knowledge[key] = value
        self.logger.debug(f"Stored knowledge: {key}")

    def retrieve_knowledge(self, key: str) -> Optional[Any]:
        return self._knowledge.get(key)

    def get_all_knowledge(self) -> Dict[str, Any]:
        return self._knowledge.copy()

    def add_entity(self, entity_id: str, entity_data: Dict[str, Any]) -> None:
        self._entities[entity_id] = entity_data

    def add_relationship(self, source: str, target: str, relation_type: str, metadata: Optional[Dict] = None) -> None:
        self._relationships.append({
            "source": source,
            "target": target,
            "relation_type": relation_type,
            "metadata": metadata or {},
        })

    def get_memory_summary(self) -> Dict[str, Any]:
        return {
            "message_count": len(self._messages),
            "knowledge_items": len(self._knowledge),
            "entities_count": len(self._entities),
            "relationships_count": len(self._relationships),
        }


class LLMProvider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    AZURE = "azure"
    LOCAL = "local"
    CUSTOM = "custom"


class AgentBase(ABC):
    """
    Enhanced Agent Base class with:
    - Full LangChain integration
    - Multiple LLM provider support
    - Robust retry and error handling
    - Agent memory management
    - Structured output parsing
    - Progress tracking
    """

    def __init__(
        self,
        agent_id: str,
        agent_name: str,
        agent_type: Union[str, AgentType],
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        llm: Optional[BaseLanguageModel] = None,
        memory: Optional[AgentMemory] = None,
    ):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.agent_type = agent_type.value if isinstance(agent_type, AgentType) else agent_type

        self.config = config or Config()
        self.logger = logger or Logger()

        self._status: AgentStatus = AgentStatus.IDLE
        self._llm: Optional[BaseLanguageModel] = llm
        self._llm_provider: Optional[LLMProvider] = None
        
        self._memory: AgentMemory = memory or AgentMemory(logger=self.logger)
        
        self._message_queue: List[AgentMessage] = []
        self._sent_messages: List[AgentMessage] = []
        self._received_messages: List[AgentMessage] = []
        self._execution_history: List[Dict[str, Any]] = []
        self._current_task: Optional[Dict[str, Any]] = None
        
        self._progress_callback: Optional[Callable] = None
        self._error_handler: Optional[Callable] = None

        if self._llm is None:
            self._initialize_llm()
        
        self._initialize_agent_context()

        self.logger.info(
            f"Agent '{self.agent_name}' ({self.agent_id}) initialized. "
            f"Type: {self.agent_type}, LLM available: {self._llm is not None}"
        )

    def _initialize_llm(self) -> None:
        """Initialize LLM with multiple provider support."""
        llm_config = getattr(self.config, "llm", None)
        if llm_config is None:
            self.logger.warning("No LLM configuration found.")
            self._llm = None
            return

        api_key = getattr(llm_config, "api_key", None)
        if not api_key:
            import os
            api_key = os.getenv("OPENAI_API_KEY")
        
        model_name = getattr(llm_config, "model_name", "gpt-4o-mini")
        temperature = getattr(llm_config, "temperature", 0.7)
        max_tokens = getattr(llm_config, "max_tokens", 4096)
        base_url = getattr(llm_config, "base_url", None)

        try:
            if "gpt" in model_name.lower() or api_key and api_key.startswith("sk-"):
                from langchain_openai import ChatOpenAI
                
                self._llm = ChatOpenAI(
                    model=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    api_key=api_key,
                    base_url=base_url,
                )
                self._llm_provider = LLMProvider.OPENAI
                self.logger.info(f"Initialized OpenAI LLM: {model_name}")
            
            elif "claude" in model_name.lower():
                try:
                    from langchain_anthropic import ChatAnthropic
                    
                    self._llm = ChatAnthropic(
                        model=model_name,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        api_key=api_key,
                    )
                    self._llm_provider = LLMProvider.ANTHROPIC
                    self.logger.info(f"Initialized Anthropic LLM: {model_name}")
                except ImportError:
                    self.logger.warning("langchain-anthropic not installed. Falling back to OpenAI-style.")
            
            elif "gemini" in model_name.lower():
                try:
                    from langchain_google_genai import ChatGoogleGenerativeAI
                    
                    self._llm = ChatGoogleGenerativeAI(
                        model=model_name,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        api_key=api_key,
                    )
                    self._llm_provider = LLMProvider.GOOGLE
                    self.logger.info(f"Initialized Google LLM: {model_name}")
                except ImportError:
                    self.logger.warning("langchain-google-genai not installed.")
            
            else:
                from langchain_openai import ChatOpenAI
                
                self._llm = ChatOpenAI(
                    model=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    api_key=api_key,
                    base_url=base_url,
                )
                self._llm_provider = LLMProvider.CUSTOM
                self.logger.info(f"Initialized custom LLM: {model_name}")

        except ImportError as e:
            self.logger.warning(
                f"LLM initialization failed: {e}. LLM functionality will be limited."
            )
            self._llm = None
        except Exception as e:
            self.logger.error(f"Unexpected error during LLM initialization: {e}")
            self._llm = None

    def _initialize_agent_context(self) -> None:
        """Initialize agent-specific context and system prompts."""
        system_prompt = self._get_system_prompt()
        if system_prompt:
            self._memory.add_system_message(system_prompt)

    @abstractmethod
    def _get_system_prompt(self) -> str:
        """Return the agent-specific system prompt."""
        pass

    @property
    def status(self) -> AgentStatus:
        return self._status

    @property
    def llm(self) -> Optional[BaseLanguageModel]:
        return self._llm

    @property
    def memory(self) -> AgentMemory:
        return self._memory

    def set_progress_callback(self, callback: Callable) -> None:
        """Set a callback function for progress updates."""
        self._progress_callback = callback

    def _update_progress(self, stage: str, progress: float, message: str = "") -> None:
        """Update progress via callback if set."""
        if self._progress_callback:
            try:
                self._progress_callback({
                    "agent_id": self.agent_id,
                    "agent_name": self.agent_name,
                    "stage": stage,
                    "progress": progress,
                    "message": message,
                    "timestamp": Utils.timestamp(),
                })
            except Exception as e:
                self.logger.warning(f"Progress callback failed: {e}")

    def create_prompt(
        self,
        system_template: str,
        human_template: str,
        input_variables: Optional[List[str]] = None,
        include_history: bool = False,
    ) -> ChatPromptTemplate:
        """Create a chat prompt template with optional conversation history."""
        messages = []
        
        if include_history:
            messages.append(MessagesPlaceholder(variable_name="chat_history"))
        
        if system_template:
            messages.append(SystemMessagePromptTemplate.from_template(system_template))
        
        messages.append(HumanMessagePromptTemplate.from_template(human_template))

        return ChatPromptTemplate.from_messages(messages)

    @with_retry(max_retries=3, base_delay=1.0)
    def _call_llm_internal(
        self,
        prompt: ChatPromptTemplate,
        parser: Optional[Any] = None,
        **kwargs: Any,
    ) -> LLMCallResult:
        """Internal LLM call with retry logic."""
        if self._llm is None:
            return LLMCallResult(
                success=False,
                error="LLM not initialized. Check API key configuration.",
            )

        start_time = time.time()
        
        try:
            self._status = AgentStatus.RUNNING

            if "chat_history" not in kwargs and "chat_history" in prompt.input_variables:
                kwargs["chat_history"] = self._memory.get_recent_messages(10)

            if parser:
                chain = prompt | self._llm | parser
            else:
                chain = prompt | self._llm | StrOutputParser()

            response = chain.invoke(kwargs)

            execution_time = time.time() - start_time

            token_usage = {}
            response_metadata = {}
            
            if hasattr(response, "response_metadata"):
                response_metadata = response.response_metadata
                if "token_usage" in response_metadata:
                    token_usage = response_metadata["token_usage"]

            parsed_output = None
            content = None
            
            if parser and hasattr(parser, "parse"):
                parsed_output = response
                content = str(response) if response else ""
            else:
                content = response if isinstance(response, str) else str(response)

            self._status = AgentStatus.IDLE

            return LLMCallResult(
                success=True,
                content=content,
                parsed_output=parsed_output,
                token_usage=token_usage,
                response_metadata=response_metadata,
                execution_time=execution_time,
            )

        except Exception as e:
            self._status = AgentStatus.ERROR
            error_msg = f"LLM invocation failed: {str(e)}"
            self.logger.error(error_msg)
            
            return LLMCallResult(
                success=False,
                error=error_msg,
                execution_time=time.time() - start_time,
            )

    def invoke_llm(
        self,
        prompt: ChatPromptTemplate,
        output_schema: Optional[Type[BaseModel]] = None,
        parse_json: bool = False,
        **kwargs: Any,
    ) -> AgentResponse:
        """
        Invoke LLM with optional structured output.
        
        Args:
            prompt: The chat prompt template
            output_schema: Pydantic model for structured output
            parse_json: Whether to parse output as JSON
            **kwargs: Variables to pass to the prompt
        
        Returns:
            AgentResponse with the result
        """
        if self._llm is None:
            return AgentResponse.from_error(
                "LLM not available. Please configure API key.",
                agent_id=self.agent_id,
            )

        parser = None
        if output_schema:
            try:
                parser = PydanticOutputParser(pydantic_object=output_schema)
                format_instructions = parser.get_format_instructions()
                if "format_instructions" not in kwargs:
                    kwargs["format_instructions"] = format_instructions
            except Exception as e:
                self.logger.warning(f"Failed to create Pydantic parser: {e}")
        elif parse_json:
            parser = JsonOutputParser()

        result = self._call_llm_internal(prompt, parser=parser, **kwargs)

        if not result.success:
            return AgentResponse.from_error(
                result.error or "LLM call failed",
                agent_id=self.agent_id,
                token_usage=result.token_usage,
            )

        if result.parsed_output is not None:
            return AgentResponse.from_data(
                data=result.parsed_output,
                agent_id=self.agent_id,
                raw_content=result.content,
                token_usage=result.token_usage,
                execution_time=result.execution_time,
            )

        return AgentResponse.from_data(
            data=result.content,
            agent_id=self.agent_id,
            token_usage=result.token_usage,
            execution_time=result.execution_time,
        )

    def invoke_llm_simple(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: Optional[Type[BaseModel]] = None,
        **kwargs: Any,
    ) -> AgentResponse:
        """Simplified LLM invocation with separate system and user prompts."""
        prompt = self.create_prompt(
            system_template=system_prompt,
            human_template=user_prompt,
        )
        return self.invoke_llm(prompt, output_schema=output_schema, **kwargs)

    def send_message(
        self,
        recipient_id: str,
        content: Any,
        message_type: str = "information",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentMessage:
        """Send a message to another agent."""
        message = AgentMessage(
            message_id=Utils.generate_id("msg"),
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            message_type=message_type,
            content=content,
            metadata=metadata or {},
        )

        self._sent_messages.append(message)
        self.logger.info(
            f"Agent {self.agent_id} sent {message_type} message to {recipient_id}"
        )

        return message

    def receive_message(self, message: AgentMessage) -> None:
        """Receive a message from another agent."""
        if message.recipient_id and message.recipient_id != self.agent_id:
            return

        self._received_messages.append(message)
        self._message_queue.append(message)

        self.logger.debug(
            f"Agent {self.agent_id} received {message.message_type} message from {message.sender_id}"
        )

    def get_next_message(self) -> Optional[AgentMessage]:
        """Get the next message from the queue."""
        if self._message_queue:
            return self._message_queue.pop(0)
        return None

    def get_all_messages(self) -> List[AgentMessage]:
        """Get all messages in the queue."""
        return self._message_queue.copy()

    @abstractmethod
    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Execute the agent's main task."""
        pass

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        """Return a list of the agent's capabilities."""
        pass

    def record_execution(
        self,
        task: Dict[str, Any],
        response: AgentResponse,
        execution_time: float,
    ) -> None:
        """Record execution in history."""
        record = {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "agent_name": self.agent_name,
            "task": task,
            "response_success": response.success,
            "errors": response.errors,
            "execution_time": execution_time,
            "timestamp": Utils.timestamp(),
        }
        self._execution_history.append(record)
        
        self.logger.info(
            f"Agent {self.agent_id} executed task in {execution_time:.2f}s. "
            f"Success: {response.success}"
        )

    def get_execution_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent execution history."""
        return self._execution_history[-limit:]

    def reset(self) -> None:
        """Reset agent state."""
        self._status = AgentStatus.IDLE
        self._message_queue = []
        self._current_task = None
        self._memory.clear_messages()
        self.logger.info(f"Agent {self.agent_id} reset to idle state")

    def get_status_info(self) -> Dict[str, Any]:
        """Get comprehensive status information."""
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_type": self.agent_type,
            "status": self._status.value,
            "llm_available": self._llm is not None,
            "llm_provider": self._llm_provider.value if self._llm_provider else None,
            "message_queue_length": len(self._message_queue),
            "sent_messages_count": len(self._sent_messages),
            "received_messages_count": len(self._received_messages),
            "execution_history_count": len(self._execution_history),
            "memory_summary": self._memory.get_memory_summary(),
        }

    def save_state(self, filepath: str) -> None:
        """Save agent state to file."""
        state = {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_type": self.agent_type,
            "status": self._status.value,
            "execution_history": self._execution_history[-100:],
            "memory_knowledge": self._memory.get_all_knowledge(),
            "timestamp": Utils.timestamp(),
        }
        
        Utils.save_json(state, filepath)
        self.logger.info(f"Agent state saved to {filepath}")

    def load_state(self, filepath: str) -> bool:
        """Load agent state from file."""
        try:
            state = Utils.load_json(filepath)
            
            knowledge = state.get("memory_knowledge", {})
            for key, value in knowledge.items():
                self._memory.store_knowledge(key, value)
            
            self.logger.info(f"Agent state loaded from {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load agent state: {e}")
            return False
