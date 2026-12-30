"""InvisiSpeech response stage (v0.1).

Recognized text (from the receiver's Whisper step) -> cleanup of noisy ASR
text -> pluggable LLM (local by default, Claude API opt-in) -> offline TTS
(sherpa-onnx) -> the laptop's audio output (Bluetooth headphones).
"""

__version__ = "0.1.0"
