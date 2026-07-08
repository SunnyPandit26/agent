"""Tests for AION configuration loading."""

from __future__ import annotations

import json
from pathlib import Path

from aion.config.settings import RuntimeSettings, VoiceSettings, WakeWordSettings, load_settings, save_settings


def test_load_settings_uses_defaults_when_missing(tmp_path: Path) -> None:
    """Missing config files should return the default settings."""

    settings = load_settings(tmp_path / "missing.json")
    assert settings.app_name == "AION"
    assert settings.log_level == "INFO"


def test_save_and_load_settings_round_trip(tmp_path: Path) -> None:
    """Settings should persist and reload without losing fields."""

    config_path = tmp_path / "settings.json"
    expected = RuntimeSettings(app_name="AION Test", log_level="DEBUG", enable_telemetry=True)
    save_settings(expected, config_path)

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert raw["app_name"] == "AION Test"

    loaded = load_settings(config_path)
    assert loaded == expected


def test_save_and_load_settings_preserves_voice_configuration(tmp_path: Path) -> None:
    """Voice settings should survive a JSON round trip without changing shape."""

    config_path = tmp_path / "settings.json"
    expected = RuntimeSettings(
        app_name="AION Voice",
        voice=VoiceSettings(
            wake_words=WakeWordSettings(enabled=True, phrases=("hey aion", "computer")),
        ),
    )
    save_settings(expected, config_path)

    loaded = load_settings(config_path)

    assert loaded.voice.wake_words.enabled is True
    assert loaded.voice.wake_words.phrases == ("hey aion", "computer")
