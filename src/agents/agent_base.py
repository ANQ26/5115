from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union

from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

from ..tools import Config, Logger, Utils


class AgentStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    ERROR = "error"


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


class AgentBase(ABC):
    def __init__(
        self,
        agent_id: str,
        agent_name: str,
        agent_type: str,
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        llm: Optional[BaseLanguageModel] = None,
    ):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.agent_type = agent_type

        self.config = config or Config()
        self.logger = logger or Logger()

        self._status: AgentStatus = AgentStatus.IDLE
        self._llm: Optional[BaseLanguageModel] = llm
        self._message_queue: List[AgentMessage] = []
        self._sent_messages: List[AgentMessage] = []
        self._received_messages: List[AgentMessage] = []
        self._execution_history: List[Dict[str, Any]] = []
        self._current_task: Optional[Dict[str, Any]] = None

        if self._llm is None:
            self._initialize_llm()

    def _initialize_llm(self) -> None:
        try:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=self.config.llm.model_name,
                temperature=self.config.llm.temperature,
                max_tokens=self.config.llm.max_tokens,
                api_key=self.config.llm.api_key,
                base_url=self.config.llm.base_url,
            )
            self.logger.info(f"Agent {self.agent_id} initialized LLM: {self.config.llm.model_name}")
        except ImportError:
            self.logger.warning(
                f"Agent {self.agent_id}: langchain-openai not installed. LLM functionality will be limited."
            )
            self._llm = None

    @property
    def status(self) -> AgentStatus:
        return self._status

    @property
    def llm(self) -> Optional[BaseLanguageModel]:
        return self._llm

    def create_prompt(
        self,
        system_template: str,
        human_template: str,
        input_variables: Optional[List[str]] = None,
    ) -> ChatPromptTemplate:
        system_prompt = SystemMessagePromptTemplate.from_template(system_template)
        human_prompt = HumanMessagePromptTemplate.from_template(human_template)

        return ChatPromptTemplate.from_messages([system_prompt, human_prompt])

    def invoke_llm(
        self,
        prompt: ChatPromptTemplate,
        **kwargs: Any,
    ) -> AgentResponse:
        if self._llm is None:
            return AgentResponse(
                success=False,
                errors=["LLM not initialized"],
                metadata={"agent_id": self.agent_id},
            )

        try:
            self._status = AgentStatus.RUNNING

            chain = prompt | self._llm
            response = chain.invoke(kwargs)

            self._status = AgentStatus.IDLE

            return AgentResponse(
                success=True,
                data=response.content if hasattr(response, "content") else str(response),
                metadata={
                    "agent_id": self.agent_id,
                    "response_metadata": getattr(response, "response_metadata", {}),
                },
            )

        except Exception as e:
            self._status = AgentStatus.ERROR
            error_msg = f"LLM invocation failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse(
                success=False,
                errors=[error_msg],
                metadata={"agent_id": self.agent_id},
            )

    def send_message(
        self,
        recipient_id: str,
        content: Any,
        message_type: str = "information",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentMessage:
        message = AgentMessage(
            message_id=Utils.generate_id("msg"),
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            message_type=message_type,
            content=content,
            metadata=metadata or {},
        )

        self._sent_messages.append(message)
        self.logger.debug(
            f"Agent {self.agent_id} sent message to {recipient_id}: {message_type}"
        )

        return message

    def receive_message(self, message: AgentMessage) -> None:
        if message.recipient_id and message.recipient_id != self.agent_id:
            return

        self._received_messages.append(message)
        self._message_queue.append(message)

        self.logger.debug(
            f"Agent {self.agent_id} received message from {message.sender_id}: {message.message_type}"
        )

    def get_next_message(self) -> Optional[AgentMessage]:
        if self._message_queue:
            return self._message_queue.pop(0)
        return None

    def get_all_messages(self) -> List[AgentMessage]:
        return self._message_queue.copy()

    @abstractmethod
    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        pass

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        pass

    def record_execution(
        self,
        task: Dict[str, Any],
        response: AgentResponse,
        execution_time: float,
    ) -> None:
        record = {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "task": task,
            "response_success": response.success,
            "errors": response.errors,
            "execution_time": execution_time,
            "timestamp": Utils.timestamp(),
        }
        self._execution_history.append(record)

    def get_execution_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        return self._execution_history[-limit:]

    def reset(self) -> None:
        self._status = AgentStatus.IDLE
        self._message_queue = []
        self._current_task = None
        self.logger.info(f"Agent {self.agent_id} reset to idle state")

    def get_status_info(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_type": self.agent_type,
            "status": self._status.value,
            "message_queue_length": len(self._message_queue),
            "sent_messages_count": len(self._sent_messages),
            "received_messages_count": len(self._received_messages),
            "execution_history_count": len(self._execution_history),
            "llm_available": self._llm is not None,
        }
