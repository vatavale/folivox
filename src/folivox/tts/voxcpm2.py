"""VoxCPM2 (OpenBMB, Apache-2.0) in the audio.cpp server: a local reader on the native runtime.

Measured on A Scandal in Bohemia (355 fragments, two LibriVox voices, RTX 3080 Ti): 98.0 % of fragments pass QA
after two retakes (as Fish S2), pooled WER 1.1 %, the closest likeness to the voice of the readers measured, RTF
0.21-0.28 and 3.7 GB on the card. How it differs from CosyVoice 3, and what Folivox does about it:

- it renders at 48 kHz and takes its reference clip at 44.1 kHz, so the clip is resampled to that;
- it has no phoneme input: it babbles CosyVoice 3's [ARPA] tokens, and follows a plain respelling about as well as
  CosyVoice 3 follows phonemes, so it takes custom pronunciations as respellings;
- it leaves out words in parentheses and after a sentence's last dash on every seed, so retakes cannot bring them
  back; it is given those as commas (folivox.text.chunk.asides_as_commas);
- its AudioVAE encodes the reference at 16 kHz into a buffer reserved at load, which audio.cpp sizes for 15 s by
  default; a longer sample was refused with a 500, so the server is started with room for the longest sample Folivox
  takes, and a sample longer than the server's room is refused before the request, in plain words.

The weights are the native catalog's ``voxcpm2`` entry (pinned revision, size and sha256), downloaded with
``folivox runtime install --model voxcpm2``.
"""

from __future__ import annotations

import math
from pathlib import Path

from folivox.tts import native_setup
from folivox.tts.native import NativeError, NativeReader, Spec

FAMILY = "voxcpm2"  # audio.cpp's model family, and the native catalog's weights entry
WEIGHTS = "q8_0"
SAMPLE_RATE = 48000
REFERENCE_RATE = 44100
SYNTH_VERSION = 1  # bump when what VoxCPM2 is given changes, so kept takes are made again

# The reference's room in the AudioVAE encoder (audio.cpp src/models/voxcpm2/audiovae.cpp, encode_audio): the sample,
# resampled to the VAE's 16 kHz and padded to whole patches of 4 x the encoder's stride (2*5*8*8 = 640), must fit
# voxcpm2.audiovae_encoder_sample_capacity, a multiple of the stride.
VAE_RATE = 16000
VAE_PATCH = 4 * 640
CAPACITY_OPTION = "voxcpm2.audiovae_encoder_sample_capacity"
DEFAULT_CAPACITY = 240_000  # audio.cpp's default: a sample of at most 14.88 s
CAPACITY = 481_280  # 188 patches, 30.08 s: the longest sample Folivox takes is 30 s (tts.voice.MAX_SECONDS)
TOO_LONG = ("This voice's sample is too long for VoxCPM2 ({secs:.0f} s; it takes at most {limit} s). "
            "Use a shorter sample, or another engine.")


def session_options(declared: frozenset[str]) -> tuple[tuple[str, object], ...]:
    """The reference's room, on a server that declares the option (an older one keeps audio.cpp's default)."""
    return ((CAPACITY_OPTION, CAPACITY),) if CAPACITY_OPTION in declared else ()


def capacity(options: tuple[tuple[str, object], ...] | None = None) -> int:
    """The encoder's room, in 16 kHz samples, of a server started with ``options`` (None: the one the installed
    server would get)."""
    if options is None:
        server = native_setup.server_path()
        options = session_options(native_setup.declared_session_options(server, FAMILY)) if server else ()
    return int(dict(options).get(CAPACITY_OPTION, DEFAULT_CAPACITY))


def max_reference_seconds(room: int) -> float:
    """The longest sample that fits ``room`` (whole patches only)."""
    return (room // VAE_PATCH) * VAE_PATCH / VAE_RATE


def reference_fits(seconds: float, room: int) -> bool:
    """Whether a sample of ``seconds`` fits the encoder's ``room`` (with 256 samples of margin: the resampler's
    output padding in encode_audio)."""
    samples = math.ceil(seconds * VAE_RATE) + 256
    return -(-samples // VAE_PATCH) * VAE_PATCH <= room


def model_path() -> Path | None:
    return native_setup.model_path(WEIGHTS, FAMILY)


def problem() -> str:
    """Why VoxCPM2 cannot read here; "" when it can."""
    if native_setup.server_path() is None:
        return native_setup.status().problem or "the native engine is not installed"
    if model_path() is None:
        return "the VoxCPM2 model is not downloaded (folivox runtime install --model voxcpm2)"
    return ""


def spec(backend: str = "auto", threads: int | None = None, device: str | int = "auto") -> Spec:
    """The server the engine starts; raises :class:`NativeError` when VoxCPM2 is not ready."""
    why = problem()
    if why:
        raise NativeError(f"VoxCPM2 is not ready: {why}")
    server = native_setup.server_path(backend)
    be = native_setup.server_backend(backend)
    native_setup.require_gpu(server, be)
    return Spec(server, model_path(), be, "native", threads, family=FAMILY,
                device=native_setup.choose_device(server, be, device),
                options=session_options(native_setup.declared_session_options(server, FAMILY)))


def settings_tag() -> str:
    """Part of a take's identity: another model file, or another text for it, sounds different; so does another
    encoder room, as the reference is encoded with the room's zero padding (the same sample and seed read differently
    at 240,000 and 481,280 on CUDA)."""
    w = native_setup.load().models[FAMILY][WEIGHTS]
    return f"voxcpm2|v{SYNTH_VERSION}|{WEIGHTS}@{w.sha256[:12]}|room={capacity()}"


class VoxCPM2Engine(NativeReader):
    name = "voxcpm2"
    # audio.cpp's model_specs/voxcpm2.json lists 30 languages; these are the ones Folivox has text rules for
    languages = ("en", "ru", "zh", "ja", "ko", "de", "es", "fr", "it")
    sample_rate = SAMPLE_RATE
    reference_rate = REFERENCE_RATE
    pronunciation = "respelling"
    asides_as_commas = True

    def __init__(self, backend: str = "auto", threads: int | None = None, device: str | int = "auto", **_unused):
        self._start(spec(backend, threads, device))

    def prepare_voice(self, voice) -> Path:
        """The reference, refused here in plain words when the server has no room for it (never the server's 500)."""
        room = capacity(self.spec.options)
        if not reference_fits(voice.duration, room):
            raise NativeError(TOO_LONG.format(secs=voice.duration, limit=math.floor(max_reference_seconds(room))))
        return super().prepare_voice(voice)

    @staticmethod
    def take_settings(speed: float) -> str:
        """What a take's cache key depends on besides the text (folivox.pipeline.plan)."""
        return f"{settings_tag()}|speed={speed}"
