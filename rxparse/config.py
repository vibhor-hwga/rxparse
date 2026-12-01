"""Settings loaded from a YAML file, overridable by RXPARSE_* environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    annotations_dir: Path = Path("data/annotations")
    results_dir: Path = Path("results")
    db_path: Path = Path("data/rxparse.db")  # prescription store (M7); synthetic patients only


class PreprocessConfig(BaseModel):
    grayscale: bool = True
    deskew: bool = True
    denoise: bool = False
    threshold: bool = False
    resize_max_side: int | None = Field(1600, gt=0)


class OCRConfig(BaseModel):
    engine: Literal["easyocr", "trocr", "gemini"] = "easyocr"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    gpu: bool = False
    trocr_model: str = "microsoft/trocr-small-handwritten"  # base: more accurate, ~4x slower
    gemini_model: str = "gemini-3.5-flash-lite"  # API key from GEMINI_API_KEY
    # Tried in order when the main model is busy (503) or out of free quota (429).
    gemini_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.6-flash", "gemini-3.8-flash"]
    )


class CorrectionConfig(BaseModel):
    enabled: bool = True
    lexicon_path: Path = Path("data/lexicon/drugs.txt")
    score_cutoff: float = Field(80, ge=0, le=100)  # correcting an extracted drug name
    detect_cutoff: float = Field(90, ge=0, le=100)  # finding a drug name in free text


class NERConfig(BaseModel):
    extractor: Literal["rules", "transformer", "llm"] = "rules"  # llm needs ocr.engine: gemini
    model_id: str = "models/rxparse-biobert-ner"  # local dir or Hugging Face Hub repo id


class StoreConfig(BaseModel):
    """Prescription store (rxparse.store)."""

    # Lets the demo page save results.
    allow_writes: bool = True
    # Public-demo guards (None = no limit). The Dockerfile sets them for Hugging Face Spaces.
    max_patients: int | None = Field(None, ge=0)
    max_prescriptions: int | None = Field(None, ge=0)
    # Delete everything visitors saved (back to the seeded data) this often.
    reset_every_hours: float | None = Field(None, gt=0)


class LimitsConfig(BaseModel):
    """Per-visitor rate limits for a public deployment. None = unlimited (local default)."""

    # Behind a reverse proxy (Hugging Face Spaces) every request seems to come from the proxy, and
    # the visitor's IP is in X-Forwarded-For. Each trusted proxy appends the address it saw, so the
    # visitor is the entry this many places from the end; anything before it can be faked by the
    # visitor. 0 = ignore the header.
    trusted_proxy_hops: int = Field(0, ge=0)
    extract_per_hour: int | None = Field(None, ge=0)  # image reads per visitor
    ask_per_hour: int | None = Field(None, ge=0)  # bot questions per visitor
    save_per_hour: int | None = Field(None, ge=0)  # saved prescriptions per visitor
    gemini_daily_cap: int | None = Field(None, ge=0)  # Gemini-backed requests, all visitors


class BotConfig(BaseModel):
    """Query bot over the prescription store (rxparse.bot)."""

    model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = Field(default_factory=lambda: ["gemini-3.6-flash"])
    max_tool_calls: int = Field(8, ge=1)  # per question, before the bot gives up


class Settings(BaseSettings):
    """Pipeline settings. Priority: init kwargs > RXPARSE_* env vars > YAML > defaults."""

    model_config = SettingsConfigDict(
        env_prefix="RXPARSE_", env_nested_delimiter="__", yaml_file=DEFAULT_CONFIG
    )

    paths: PathsConfig = Field(default_factory=PathsConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    correction: CorrectionConfig = Field(default_factory=CorrectionConfig)
    ner: NERConfig = Field(default_factory=NERConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    bot: BotConfig = Field(default_factory=BotConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, YamlConfigSettingsSource(settings_cls))


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from `path` (default: configs/default.yaml) plus RXPARSE_* env vars."""
    if path is None:
        return Settings()

    class _FromFile(Settings):
        model_config = SettingsConfigDict(yaml_file=Path(path))

    return _FromFile()
