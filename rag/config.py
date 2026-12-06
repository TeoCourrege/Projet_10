"""Configuration centralisée, lue depuis les variables d'environnement / le fichier .env.

Toutes les valeurs sont typées et validées par Pydantic au démarrage : une valeur
invalide (ex. CHUNK_OVERLAP >= CHUNK_SIZE) fait échouer immédiatement le script
plutôt que de produire un index incohérent.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Clés API ---
    mistral_api_key: SecretStr | None = None
    logfire_token: SecretStr | None = None

    # --- Modèles ---
    chat_model: str = "mistral-small-latest"
    embedding_model: str = "mistral-embed"
    judge_model: str = "mistral-medium-latest"
    # The judge's output is schema-constrained (a few hundred tokens): this cap is only a safety net.
    judge_max_tokens: int = Field(2048, gt=0)
    judge_timeout_s: float = Field(60.0, gt=0)
    mistral_base_url: str = "https://api.mistral.ai/v1"

    # --- Données ---
    input_dir: Path = PROJECT_ROOT / "inputs"
    excel_file: Path = PROJECT_ROOT / "inputs" / "regular NBA.xlsx"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    season: str = "2024-25"

    # --- Index vectoriels ---
    # Index d'origine (prototype : PDF + Excel aplati) — sert de référence « avant ».
    legacy_vector_dir: Path = PROJECT_ROOT / "vector_db"
    # Nouvel index (rapports Reddit nettoyés uniquement) — utilisé par l'agent.
    vector_dir: Path = PROJECT_ROOT / "vector_db_v2"

    chunk_size: int = Field(1200, gt=100)
    chunk_overlap: int = Field(150, ge=0)
    embedding_batch_size: int = Field(32, gt=0, le=128)
    search_k: int = Field(5, gt=0, le=20)

    # --- Base de données ---
    database_path: Path = PROJECT_ROOT / "database" / "nba.db"

    # --- Observabilité ---
    log_dir: Path = PROJECT_ROOT / "logs"
    log_level: str = "INFO"
    environment: str = "dev"

    @field_validator("mistral_api_key", "logfire_token", mode="before")
    @classmethod
    def _empty_as_none(cls, v):
        # « MISTRAL_API_KEY= » dans le .env doit compter comme absent.
        return v or None

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP doit être strictement inférieur à CHUNK_SIZE")
        return self

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.database_path.as_posix()}"

    @property
    def database_url_readonly(self) -> str:
        # mode=ro : le Tool SQL ne peut physiquement pas écrire dans la base.
        return f"sqlite:///file:{self.database_path.as_posix()}?mode=ro&uri=true"

    def require_mistral_key(self) -> str:
        if self.mistral_api_key is None:
            raise RuntimeError(
                "MISTRAL_API_KEY absente : renseignez-la dans le fichier .env (voir env.example)."
            )
        return self.mistral_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
