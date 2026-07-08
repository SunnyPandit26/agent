"""Application settings for AION."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..ai_runtime.settings import AIRuntimeSettings, load_ai_runtime_settings, dump_ai_runtime_settings


@dataclass(frozen=True, slots=True)
class WakeWordSettings:
    """Configure wake-word detection behavior."""

    enabled: bool = True
    phrases: tuple[str, ...] = ("hey aion", "hello aion", "computer", "jarvis")
    sensitivity: float = 0.82
    require_exact_match: bool = True


@dataclass(frozen=True, slots=True)
class SpeechToTextSettings:
    """Configure speech-to-text behavior."""

    provider: str = "offline"
    language: str = "en-US"
    streaming: bool = True
    auto_punctuation: bool = True
    detect_language: bool = True
    confidence_threshold: float = 0.55
    timeout_seconds: float = 8.0


@dataclass(frozen=True, slots=True)
class TextToSpeechSettings:
    """Configure text-to-speech behavior."""

    provider: str = "offline"
    voice: str = "default"
    speed: float = 1.0
    pitch: float = 1.0
    volume: float = 1.0
    timeout_seconds: float = 12.0
    queue_size: int = 8


@dataclass(frozen=True, slots=True)
class VoiceSessionSettings:
    """Configure voice-session control flow."""

    allow_overlap: bool = False
    timeout_seconds: float = 30.0
    silence_timeout_seconds: float = 1.2
    cancellation_enabled: bool = True


@dataclass(frozen=True, slots=True)
class NoiseSettings:
    """Configure background noise handling."""

    enabled: bool = True
    suppression_level: float = 0.7
    calibration_samples: int = 5
    silence_threshold: float = 0.18


@dataclass(frozen=True, slots=True)
class VoiceHardwareSettings:
    """Configure microphone and speaker selection."""

    microphone: str = "default"
    speaker: str = "default"
    sample_rate: int = 16000
    channels: int = 1


@dataclass(frozen=True, slots=True)
class VoiceSettings:
    """Top-level voice subsystem configuration."""

    wake_words: WakeWordSettings = field(default_factory=WakeWordSettings)
    speech_to_text: SpeechToTextSettings = field(default_factory=SpeechToTextSettings)
    text_to_speech: TextToSpeechSettings = field(default_factory=TextToSpeechSettings)
    session: VoiceSessionSettings = field(default_factory=VoiceSessionSettings)
    noise: NoiseSettings = field(default_factory=NoiseSettings)
    hardware: VoiceHardwareSettings = field(default_factory=VoiceHardwareSettings)


# ---------------------------------------------------------------------------
# Vision settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CameraSettings:
    """Camera hardware configuration."""

    index: int = 0
    width: int = 640
    height: int = 480
    fps: float = 30.0
    backend: str = "auto"
    hotplug_poll_interval_seconds: float = 2.0


@dataclass(frozen=True, slots=True)
class PipelineSettings:
    """Frame pipeline tuning parameters."""

    buffer_size: int = 10
    drop_on_overflow: bool = True
    enable_object_detection: bool = True
    enable_face_detection: bool = True
    enable_body_detection: bool = True
    enable_hand_detection: bool = True
    processing_operations: tuple[str, ...] = ("timestamp",)


@dataclass(frozen=True, slots=True)
class DetectionSettings:
    """Thresholds and backend selection for all detector types."""

    object_confidence_threshold: float = 0.5
    face_confidence_threshold: float = 0.6
    body_confidence_threshold: float = 0.5
    hand_confidence_threshold: float = 0.6
    object_backend: str = "null"
    face_backend: str = "null"
    body_backend: str = "null"
    hand_backend: str = "null"


@dataclass(frozen=True, slots=True)
class VisionSettings:
    """Top-level vision engine configuration."""

    camera: CameraSettings = field(default_factory=CameraSettings)
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    enabled: bool = True


# ---------------------------------------------------------------------------
# Gesture settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GestureTrackingSettings:
    """Hand tracker configuration."""

    smoothing_alpha: float = 0.7
    max_hands: int = 2
    dominant_hand: str = "unknown"  # "left" | "right" | "unknown"


@dataclass(frozen=True, slots=True)
class GestureStaticSettings:
    """Static gesture recogniser tuning."""

    confidence_threshold: float = 0.6
    custom_similarity_threshold: float = 0.92
    cooldown_seconds: float = 0.3


@dataclass(frozen=True, slots=True)
class GestureDynamicSettings:
    """Dynamic gesture recogniser tuning."""

    confidence_threshold: float = 0.65
    frame_window_size: int = 30
    swipe_threshold: float = 0.18
    z_push_threshold: float = 0.012
    tap_max_frames: int = 8
    circle_score_threshold: float = 0.55
    gesture_timeout_seconds: float = 2.0


@dataclass(frozen=True, slots=True)
class GestureActionSettings:
    """Action mapping configuration."""

    dominant_hand: str = "unknown"
    global_cooldown_seconds: float = 0.5
    sensitivity: float = 1.0


@dataclass(frozen=True, slots=True)
class GestureSettings:
    """Top-level gesture engine configuration."""

    tracking: GestureTrackingSettings = field(default_factory=GestureTrackingSettings)
    static: GestureStaticSettings = field(default_factory=GestureStaticSettings)
    dynamic: GestureDynamicSettings = field(default_factory=GestureDynamicSettings)
    action: GestureActionSettings = field(default_factory=GestureActionSettings)
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    """Defines runtime configuration used by the bootstrap process."""

    app_name: str = "AION"
    data_dir: Path = Path.home() / ".aion"
    log_level: str = "INFO"
    language: str = "en-US"
    enable_telemetry: bool = False
    feature_flags: dict[str, bool] = field(default_factory=dict)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    vision: VisionSettings = field(default_factory=VisionSettings)
    gesture: GestureSettings = field(default_factory=GestureSettings)
    ai_runtime: AIRuntimeSettings = field(default_factory=AIRuntimeSettings)


def resolve_config_path(config_path: Path | None = None) -> Path:
    """Resolve the configuration file path used by the runtime."""

    if config_path is not None:
        return config_path
    return Path.home() / ".aion" / "settings.json"


def load_settings(config_path: Path | None = None) -> RuntimeSettings:
    """Load runtime settings from JSON or return the defaults."""

    resolved_path = resolve_config_path(config_path)
    if not resolved_path.exists():
        return RuntimeSettings()

    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    return RuntimeSettings(
        app_name=data.get("app_name", "AION"),
        data_dir=Path(data.get("data_dir", str(Path.home() / ".aion"))),
        log_level=data.get("log_level", "INFO"),
        language=data.get("language", "en-US"),
        enable_telemetry=bool(data.get("enable_telemetry", False)),
        feature_flags=dict(data.get("feature_flags", {})),
        voice=_load_voice_settings(data.get("voice", {})),
        vision=_load_vision_settings(data.get("vision", {})),
        gesture=_load_gesture_settings(data.get("gesture", {})),
        ai_runtime=load_ai_runtime_settings(data.get("ai_runtime", {})),
    )


def save_settings(settings: RuntimeSettings, config_path: Path | None = None) -> Path:
    """Persist runtime settings to JSON."""

    resolved_path = resolve_config_path(config_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "app_name": settings.app_name,
        "data_dir": str(settings.data_dir),
        "log_level": settings.log_level,
        "language": settings.language,
        "enable_telemetry": settings.enable_telemetry,
        "feature_flags": settings.feature_flags,
        "voice": _dump_voice_settings(settings.voice),
        "vision": _dump_vision_settings(settings.vision),
        "gesture": _dump_gesture_settings(settings.gesture),
        "ai_runtime": dump_ai_runtime_settings(settings.ai_runtime),
    }
    resolved_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return resolved_path


def _load_voice_settings(payload: object) -> VoiceSettings:
    if not isinstance(payload, dict):
        return VoiceSettings()

    wake_words = payload.get("wake_words", {})
    speech_to_text = payload.get("speech_to_text", {})
    text_to_speech = payload.get("text_to_speech", {})
    session = payload.get("session", {})
    noise = payload.get("noise", {})
    hardware = payload.get("hardware", {})

    return VoiceSettings(
        wake_words=WakeWordSettings(
            enabled=bool(wake_words.get("enabled", True)),
            phrases=tuple(wake_words.get("phrases", WakeWordSettings.phrases)),
            sensitivity=float(wake_words.get("sensitivity", 0.82)),
            require_exact_match=bool(wake_words.get("require_exact_match", True)),
        ),
        speech_to_text=SpeechToTextSettings(
            provider=str(speech_to_text.get("provider", "offline")),
            language=str(speech_to_text.get("language", "en-US")),
            streaming=bool(speech_to_text.get("streaming", True)),
            auto_punctuation=bool(speech_to_text.get("auto_punctuation", True)),
            detect_language=bool(speech_to_text.get("detect_language", True)),
            confidence_threshold=float(speech_to_text.get("confidence_threshold", 0.55)),
            timeout_seconds=float(speech_to_text.get("timeout_seconds", 8.0)),
        ),
        text_to_speech=TextToSpeechSettings(
            provider=str(text_to_speech.get("provider", "offline")),
            voice=str(text_to_speech.get("voice", "default")),
            speed=float(text_to_speech.get("speed", 1.0)),
            pitch=float(text_to_speech.get("pitch", 1.0)),
            volume=float(text_to_speech.get("volume", 1.0)),
            timeout_seconds=float(text_to_speech.get("timeout_seconds", 12.0)),
            queue_size=int(text_to_speech.get("queue_size", 8)),
        ),
        session=VoiceSessionSettings(
            allow_overlap=bool(session.get("allow_overlap", False)),
            timeout_seconds=float(session.get("timeout_seconds", 30.0)),
            silence_timeout_seconds=float(session.get("silence_timeout_seconds", 1.2)),
            cancellation_enabled=bool(session.get("cancellation_enabled", True)),
        ),
        noise=NoiseSettings(
            enabled=bool(noise.get("enabled", True)),
            suppression_level=float(noise.get("suppression_level", 0.7)),
            calibration_samples=int(noise.get("calibration_samples", 5)),
            silence_threshold=float(noise.get("silence_threshold", 0.18)),
        ),
        hardware=VoiceHardwareSettings(
            microphone=str(hardware.get("microphone", "default")),
            speaker=str(hardware.get("speaker", "default")),
            sample_rate=int(hardware.get("sample_rate", 16000)),
            channels=int(hardware.get("channels", 1)),
        ),
    )


def _dump_voice_settings(settings: VoiceSettings) -> dict[str, object]:
    return {
        "wake_words": {
            "enabled": settings.wake_words.enabled,
            "phrases": list(settings.wake_words.phrases),
            "sensitivity": settings.wake_words.sensitivity,
            "require_exact_match": settings.wake_words.require_exact_match,
        },
        "speech_to_text": {
            "provider": settings.speech_to_text.provider,
            "language": settings.speech_to_text.language,
            "streaming": settings.speech_to_text.streaming,
            "auto_punctuation": settings.speech_to_text.auto_punctuation,
            "detect_language": settings.speech_to_text.detect_language,
            "confidence_threshold": settings.speech_to_text.confidence_threshold,
            "timeout_seconds": settings.speech_to_text.timeout_seconds,
        },
        "text_to_speech": {
            "provider": settings.text_to_speech.provider,
            "voice": settings.text_to_speech.voice,
            "speed": settings.text_to_speech.speed,
            "pitch": settings.text_to_speech.pitch,
            "volume": settings.text_to_speech.volume,
            "timeout_seconds": settings.text_to_speech.timeout_seconds,
            "queue_size": settings.text_to_speech.queue_size,
        },
        "session": {
            "allow_overlap": settings.session.allow_overlap,
            "timeout_seconds": settings.session.timeout_seconds,
            "silence_timeout_seconds": settings.session.silence_timeout_seconds,
            "cancellation_enabled": settings.session.cancellation_enabled,
        },
        "noise": {
            "enabled": settings.noise.enabled,
            "suppression_level": settings.noise.suppression_level,
            "calibration_samples": settings.noise.calibration_samples,
            "silence_threshold": settings.noise.silence_threshold,
        },
        "hardware": {
            "microphone": settings.hardware.microphone,
            "speaker": settings.hardware.speaker,
            "sample_rate": settings.hardware.sample_rate,
            "channels": settings.hardware.channels,
        },
    }


def _load_vision_settings(payload: object) -> VisionSettings:
    if not isinstance(payload, dict):
        return VisionSettings()

    cam = payload.get("camera", {})
    pipe = payload.get("pipeline", {})
    det = payload.get("detection", {})

    return VisionSettings(
        enabled=bool(payload.get("enabled", True)),
        camera=CameraSettings(
            index=int(cam.get("index", 0)),
            width=int(cam.get("width", 640)),
            height=int(cam.get("height", 480)),
            fps=float(cam.get("fps", 30.0)),
            backend=str(cam.get("backend", "auto")),
            hotplug_poll_interval_seconds=float(cam.get("hotplug_poll_interval_seconds", 2.0)),
        ),
        pipeline=PipelineSettings(
            buffer_size=int(pipe.get("buffer_size", 10)),
            drop_on_overflow=bool(pipe.get("drop_on_overflow", True)),
            enable_object_detection=bool(pipe.get("enable_object_detection", True)),
            enable_face_detection=bool(pipe.get("enable_face_detection", True)),
            enable_body_detection=bool(pipe.get("enable_body_detection", True)),
            enable_hand_detection=bool(pipe.get("enable_hand_detection", True)),
            processing_operations=tuple(pipe.get("processing_operations", ["timestamp"])),
        ),
        detection=DetectionSettings(
            object_confidence_threshold=float(det.get("object_confidence_threshold", 0.5)),
            face_confidence_threshold=float(det.get("face_confidence_threshold", 0.6)),
            body_confidence_threshold=float(det.get("body_confidence_threshold", 0.5)),
            hand_confidence_threshold=float(det.get("hand_confidence_threshold", 0.6)),
            object_backend=str(det.get("object_backend", "null")),
            face_backend=str(det.get("face_backend", "null")),
            body_backend=str(det.get("body_backend", "null")),
            hand_backend=str(det.get("hand_backend", "null")),
        ),
    )


def _dump_vision_settings(settings: VisionSettings) -> dict[str, object]:
    return {
        "enabled": settings.enabled,
        "camera": {
            "index": settings.camera.index,
            "width": settings.camera.width,
            "height": settings.camera.height,
            "fps": settings.camera.fps,
            "backend": settings.camera.backend,
            "hotplug_poll_interval_seconds": settings.camera.hotplug_poll_interval_seconds,
        },
        "pipeline": {
            "buffer_size": settings.pipeline.buffer_size,
            "drop_on_overflow": settings.pipeline.drop_on_overflow,
            "enable_object_detection": settings.pipeline.enable_object_detection,
            "enable_face_detection": settings.pipeline.enable_face_detection,
            "enable_body_detection": settings.pipeline.enable_body_detection,
            "enable_hand_detection": settings.pipeline.enable_hand_detection,
            "processing_operations": list(settings.pipeline.processing_operations),
        },
        "detection": {
            "object_confidence_threshold": settings.detection.object_confidence_threshold,
            "face_confidence_threshold": settings.detection.face_confidence_threshold,
            "body_confidence_threshold": settings.detection.body_confidence_threshold,
            "hand_confidence_threshold": settings.detection.hand_confidence_threshold,
            "object_backend": settings.detection.object_backend,
            "face_backend": settings.detection.face_backend,
            "body_backend": settings.detection.body_backend,
            "hand_backend": settings.detection.hand_backend,
        },
    }


def _load_gesture_settings(payload: object) -> "GestureSettings":
    if not isinstance(payload, dict):
        return GestureSettings()

    trk = payload.get("tracking", {})
    sta = payload.get("static", {})
    dyn = payload.get("dynamic", {})
    act = payload.get("action", {})

    return GestureSettings(
        enabled=bool(payload.get("enabled", True)),
        tracking=GestureTrackingSettings(
            smoothing_alpha=float(trk.get("smoothing_alpha", 0.7)),
            max_hands=int(trk.get("max_hands", 2)),
            dominant_hand=str(trk.get("dominant_hand", "unknown")),
        ),
        static=GestureStaticSettings(
            confidence_threshold=float(sta.get("confidence_threshold", 0.6)),
            custom_similarity_threshold=float(sta.get("custom_similarity_threshold", 0.92)),
            cooldown_seconds=float(sta.get("cooldown_seconds", 0.3)),
        ),
        dynamic=GestureDynamicSettings(
            confidence_threshold=float(dyn.get("confidence_threshold", 0.65)),
            frame_window_size=int(dyn.get("frame_window_size", 30)),
            swipe_threshold=float(dyn.get("swipe_threshold", 0.18)),
            z_push_threshold=float(dyn.get("z_push_threshold", 0.012)),
            tap_max_frames=int(dyn.get("tap_max_frames", 8)),
            circle_score_threshold=float(dyn.get("circle_score_threshold", 0.55)),
            gesture_timeout_seconds=float(dyn.get("gesture_timeout_seconds", 2.0)),
        ),
        action=GestureActionSettings(
            dominant_hand=str(act.get("dominant_hand", "unknown")),
            global_cooldown_seconds=float(act.get("global_cooldown_seconds", 0.5)),
            sensitivity=float(act.get("sensitivity", 1.0)),
        ),
    )


def _dump_gesture_settings(settings: "GestureSettings") -> dict[str, object]:
    return {
        "enabled": settings.enabled,
        "tracking": {
            "smoothing_alpha": settings.tracking.smoothing_alpha,
            "max_hands": settings.tracking.max_hands,
            "dominant_hand": settings.tracking.dominant_hand,
        },
        "static": {
            "confidence_threshold": settings.static.confidence_threshold,
            "custom_similarity_threshold": settings.static.custom_similarity_threshold,
            "cooldown_seconds": settings.static.cooldown_seconds,
        },
        "dynamic": {
            "confidence_threshold": settings.dynamic.confidence_threshold,
            "frame_window_size": settings.dynamic.frame_window_size,
            "swipe_threshold": settings.dynamic.swipe_threshold,
            "z_push_threshold": settings.dynamic.z_push_threshold,
            "tap_max_frames": settings.dynamic.tap_max_frames,
            "circle_score_threshold": settings.dynamic.circle_score_threshold,
            "gesture_timeout_seconds": settings.dynamic.gesture_timeout_seconds,
        },
        "action": {
            "dominant_hand": settings.action.dominant_hand,
            "global_cooldown_seconds": settings.action.global_cooldown_seconds,
            "sensitivity": settings.action.sensitivity,
        },
    }
