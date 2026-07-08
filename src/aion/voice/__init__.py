"""Voice package for AION."""

from .controller import VoiceController, VoiceModule
from .events import VoiceEventNames
from .module import build_voice_module
from .models import (
	AudioSample,
	NoiseProfile,
	SpeechSynthesisRequest,
	SpeechSynthesisResult,
	Transcript,
	TranscriptChunk,
	VoiceSessionState,
	VoiceTurnRequest,
	VoiceTurnResult,
	WakeWordMatch,
)

__all__ = [
	"AudioSample",
	"NoiseProfile",
	"SpeechSynthesisRequest",
	"SpeechSynthesisResult",
	"Transcript",
	"TranscriptChunk",
	"VoiceController",
	"VoiceEventNames",
	"VoiceModule",
	"VoiceSessionState",
	"VoiceTurnRequest",
	"VoiceTurnResult",
	"WakeWordMatch",
	"build_voice_module",
]
