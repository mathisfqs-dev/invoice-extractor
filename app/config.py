from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    anthropic_base_url: str = "http://host.docker.internal:11434"
    anthropic_api_key: str = "ollama"
    model: str = "qwen3:8b"

    llm_max_tokens: int = 6024          # Hard ceiling on output tokens per call
    llm_timeout_seconds: float = 60.0   # Abort if the LLM hangs for more than 60s
    llm_max_retries: int = 2            # SDK auto-retries 429 (rate limit) and 5xx errors twice

settings = Settings()