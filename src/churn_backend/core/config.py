"""Centralized application configuration, loaded from environment variables / .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Application ---
    app_name: str = "Customer Churn Prediction API"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # --- CORS ---
    cors_origins: str = "http://localhost:4200,http://localhost:3000"

    # --- Data ---
    raw_data_path: Path = Path("data/raw/Telco-Customer-Churn.csv")
    processed_data_path: Path = Path("data/processed/telco_churn_clean.parquet")

    # --- Model artifacts ---
    model_dir: Path = Path("models")
    model_artifact_name: str = "churn_model.joblib"
    model_metadata_name: str = "churn_model_metadata.json"

    # --- Security ---
    api_key: str = "changeme-local-dev-key"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def model_artifact_path(self) -> Path:
        return self._resolve(self.model_dir / self.model_artifact_name)

    @property
    def model_metadata_path(self) -> Path:
        return self._resolve(self.model_dir / self.model_metadata_name)

    @property
    def raw_data_full_path(self) -> Path:
        return self._resolve(self.raw_data_path)

    @property
    def processed_data_full_path(self) -> Path:
        return self._resolve(self.processed_data_path)

    @staticmethod
    def _resolve(path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (env is read once per process)."""
    return Settings()
