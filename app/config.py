from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    anthropic_base_url: str = "http://host.docker.internal:11434"
    anthropic_api_key: str = "ollama"
    model: str = "qwen3:8b"


settings = Settings()