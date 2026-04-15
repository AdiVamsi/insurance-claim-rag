from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = ""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = "./chroma_db"
    chroma_collection: str = "policies"

    min_retrieval_similarity: float = 0.30
    min_classifier_confidence: float = 0.55
    top_k: int = 5

    policies_dir: str = "./data/policies"
    eval_path: str = "./data/eval/gold_qa.jsonl"

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_dir).resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
