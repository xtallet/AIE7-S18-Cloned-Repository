import os
from enum import Enum
from pydantic import BaseModel, Field
from typing import Any, Optional, Literal

from langchain_core.runnables import RunnableConfig


class SearchAPI(Enum):
    PERPLEXITY = "perplexity"
    TAVILY = "tavily"
    DUCKDUCKGO = "duckduckgo"
    SEARXNG = "searxng"


class Configuration(BaseModel):
    """The configurable fields for the research assistant."""

    max_web_research_loops: int = Field(
        default=1,  # Cambiado de 3 a 1 para pruebas más rápidas
        title="Research Depth",
        description="Number of research iterations to perform",
    )
    local_llm: str = Field(
        default="llama3.2",
        title="LLM Model Name",
        description="Name of the LLM model to use",
    )
    llm_provider: Literal["ollama", "lmstudio"] = Field(
        default="ollama",
        title="LLM Provider",
        description="Provider for the LLM (Ollama or LMStudio)",
    )
    search_api: Literal["perplexity", "tavily", "duckduckgo", "searxng"] = Field(
        default="duckduckgo", title="Search API", description="Web search API to use"
    )
    fetch_full_page: bool = Field(
        default=True,
        title="Fetch Full Page",
        description="Include the full page content in the search results",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434/",
        title="Ollama Base URL",
        description="Base URL for Ollama API",
    )
    lmstudio_base_url: str = Field(
        default="http://localhost:1234/v1",
        title="LMStudio Base URL",
        description="Base URL for LMStudio OpenAI-compatible API",
    )
    strip_thinking_tokens: bool = Field(
        default=True,
        title="Strip Thinking Tokens",
        description="Whether to strip <think> tokens from model responses",
    )
    use_tool_calling: bool = Field(
        default=False,
        title="Use Tool Calling",
        description="Use tool calling instead of JSON mode for structured output",
    )
    # QDrant Vector Store Configuration
    enable_vector_store: bool = Field(
        default=True,
        title="Enable Vector Store",
        description="Whether to use QDrant vector store for document storage and retrieval",
    )
    qdrant_url: str = Field(
        default="127.0.0.1:6334",
        title="QDrant URL",
        description="URL for QDrant vector database (gRPC endpoint)",
    )
    qdrant_collection_name: str = Field(
        default="research_documents",
        title="QDrant Collection Name",
        description="Name of the collection to store research documents",
    )
    embedding_model: str = Field(
        default="mxbai-embed-large",
        title="Embedding Model",
        description="Ollama model to use for generating embeddings",
    )
    # Token Management for Context-Limited Models
    max_tokens_per_source: int = Field(
        default=200,  # Reducido de 500 a 200 para pruebas más rápidas
        title="Max Tokens Per Source",
        description="Maximum tokens to keep per source to avoid context overflow",
    )
    max_total_tokens: int = Field(
        default=1000,  # Reducido de 3000 a 1000 para pruebas más rápidas
        title="Max Total Tokens",
        description="Maximum total tokens to use in prompts to avoid context overflow",
    )

    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> "Configuration":
        """Create a Configuration instance from a RunnableConfig."""
        configurable = (
            config["configurable"] if config and "configurable" in config else {}
        )

        # Get raw values from environment or config
        raw_values: dict[str, Any] = {
            name: os.environ.get(name.upper(), configurable.get(name))
            for name in cls.model_fields.keys()
        }

        # Filter out None values
        values = {k: v for k, v in raw_values.items() if v is not None}

        return cls(**values)
