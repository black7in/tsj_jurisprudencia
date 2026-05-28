"""Configuración global del paquete (variables de entorno)."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Base de datos
    database_url: str = "postgresql+psycopg://tsj:tsj@localhost:5433/tsj_jurisprudencia"

    # LLM para análisis (cualquier proveedor compatible con OpenAI SDK)
    # LLM_BASE_URL vacío = OpenAI nativo; con URL = proveedor alternativo (OpenCode, etc.)
    llm_api_key: str
    llm_base_url: str = ""  # ej: "https://opencode.ai/zen/go" — sin /v1
    llm_model: str = "gpt-4o-mini"

    # OpenAI (embeddings)
    openai_api_key: str
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1024

    # GÉNESIS
    genesis_base_url: str = "https://apigenesis.tsj.bo/api/v1"
    genesis_username: str = "buscadorgenesis"
    genesis_apikey: str = "CiAYFxnN4GwYgtDv+0jo8MSm1VuTZ53ah8aJ2L8GkgI="
    genesis_origin: str = "https://genesis.tsj.bo"

    # Estrategia
    local_search_threshold: float = 0.70
    local_min_results: int = 8
    genesis_fetch_limit: int = 50
    rerank_top_k: int = 15
    request_delay: float = 1.0


settings = Settings()
