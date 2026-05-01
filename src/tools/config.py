import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class LLMConfig:
    model_name: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 4096
    api_key: Optional[str] = None
    base_url: Optional[str] = None


@dataclass
class EmbeddingConfig:
    model_name: str = "text-embedding-ada-002"
    dimension: int = 1536
    api_key: Optional[str] = None


@dataclass
class TreeSearchConfig:
    max_depth: int = 5
    max_branches: int = 3
    exploration_weight: float = 1.0
    max_iterations: int = 100


@dataclass
class LiteratureConfig:
    pdf_directory: str = "data/papers"
    text_chunk_size: int = 1000
    text_chunk_overlap: int = 200
    supported_formats: List[str] = field(default_factory=lambda: [".pdf", ".txt"])


@dataclass
class ValidationConfig:
    code_execution_timeout: int = 60
    max_attempts: int = 3
    enable_sandbox: bool = True


@dataclass
class AgentConfig:
    literature_reader: Dict[str, Any] = field(default_factory=dict)
    knowledge_gap_detector: Dict[str, Any] = field(default_factory=dict)
    hypothesis_generator: Dict[str, Any] = field(default_factory=dict)
    validator: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    tree_search: TreeSearchConfig = field(default_factory=TreeSearchConfig)
    literature: LiteratureConfig = field(default_factory=LiteratureConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    log_level: str = "INFO"
    log_directory: Optional[str] = None
    output_directory: str = "outputs"
    data_directory: str = "data"


class Config:
    _instance: Optional["Config"] = None
    _config: Optional[SystemConfig] = None

    def __new__(cls) -> "Config":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config_path: Optional[str] = None):
        if self._config is not None:
            return

        self._config = SystemConfig()

        if config_path and Path(config_path).exists():
            self._load_from_file(config_path)

        self._load_from_environment()

    def _load_from_file(self, config_path: str) -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f) or {}

        if "llm" in config_dict:
            self._config.llm = LLMConfig(**config_dict["llm"])
        if "embedding" in config_dict:
            self._config.embedding = EmbeddingConfig(**config_dict["embedding"])
        if "tree_search" in config_dict:
            self._config.tree_search = TreeSearchConfig(**config_dict["tree_search"])
        if "literature" in config_dict:
            self._config.literature = LiteratureConfig(**config_dict["literature"])
        if "validation" in config_dict:
            self._config.validation = ValidationConfig(**config_dict["validation"])
        if "agent" in config_dict:
            self._config.agent = AgentConfig(**config_dict["agent"])
        if "log_level" in config_dict:
            self._config.log_level = config_dict["log_level"]
        if "log_directory" in config_dict:
            self._config.log_directory = config_dict["log_directory"]
        if "output_directory" in config_dict:
            self._config.output_directory = config_dict["output_directory"]
        if "data_directory" in config_dict:
            self._config.data_directory = config_dict["data_directory"]

    def _load_from_environment(self) -> None:
        if os.getenv("OPENAI_API_KEY"):
            if self._config.llm.api_key is None:
                self._config.llm.api_key = os.getenv("OPENAI_API_KEY")
            if self._config.embedding.api_key is None:
                self._config.embedding.api_key = os.getenv("OPENAI_API_KEY")

        if os.getenv("LLM_MODEL"):
            self._config.llm.model_name = os.getenv("LLM_MODEL")

        if os.getenv("EMBEDDING_MODEL"):
            self._config.embedding.model_name = os.getenv("EMBEDDING_MODEL")

        if os.getenv("LOG_LEVEL"):
            self._config.log_level = os.getenv("LOG_LEVEL")

    @property
    def config(self) -> SystemConfig:
        return self._config

    @property
    def llm(self) -> LLMConfig:
        return self._config.llm

    @property
    def embedding(self) -> EmbeddingConfig:
        return self._config.embedding

    @property
    def tree_search(self) -> TreeSearchConfig:
        return self._config.tree_search

    @property
    def literature(self) -> LiteratureConfig:
        return self._config.literature

    @property
    def validation(self) -> ValidationConfig:
        return self._config.validation

    @property
    def agent(self) -> AgentConfig:
        return self._config.agent

    @property
    def log_level(self) -> str:
        return self._config.log_level

    @property
    def log_directory(self) -> Optional[str]:
        return self._config.log_directory

    @property
    def output_directory(self) -> str:
        return self._config.output_directory

    @property
    def data_directory(self) -> str:
        return self._config.data_directory
