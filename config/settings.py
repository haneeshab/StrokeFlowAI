"""Environment-driven application settings."""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings supplied through the selected environment file or container."""

    app_name: str = "StrokeFlow API"
    app_version: str = "1.0.0"
    debug: bool = False
    port: int = 8000
    environment: str = "development"

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("debug", mode="before")
    @classmethod
    def parse_debug(cls, value: object) -> object:
        """Avoid failing when a host exports a non-boolean generic DEBUG value."""
        if isinstance(value, str) and value.strip().lower() not in {
            "1", "true", "on", "yes", "0", "false", "off", "no"
        }:
            return False
        return value


@lru_cache
def get_settings() -> Settings:
    """Return one immutable settings instance per process."""
    return Settings()
