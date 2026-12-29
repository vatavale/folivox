"""Speech recognition backends for QA (see :data:`ASR`).

Local: mlx-whisper on Apple Silicon, faster-whisper elsewhere. Optional: any OpenAI-compatible
``/audio/transcriptions`` endpoint with the user's own key (audio leaves the machine).
"""

from __future__ import annotations

import io
import json
import os
import platform
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date

import numpy as np

from folivox import providers
from folivox.providers import Registry

MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
FW_MODEL = "large-v3-turbo"
# files a cached copy must have to count as downloaded (folivox.offline)
MLX_REQUIRED = ("config.json", "weights.*")
FW_REQUIRED = ("config.json", "model.bin")
# faster-whisper's weights on a CUDA card: int8 weights with float16 compute by default, plain float16 on request. On
# 78 takes (Drama 3, Fish S2, CosyVoice 3) in two runs both gave the same verdict and the same score on every take, at
# the same speed, and int8_float16 held 1,451 MiB of the card against 2,411.
WHISPER_COMPUTE_ENV = "FOLIVOX_WHISPER_COMPUTE"
WHISPER_CUDA_COMPUTE = ("int8_float16", "float16")


class ASRUnavailable(RuntimeError):
    pass


def whisper_cuda_compute() -> str:
    """faster-whisper's compute type on a CUDA card: ``FOLIVOX_WHISPER_COMPUTE`` (int8_float16 or float16), unset
    int8_float16. The CPU always uses int8."""
    raw = os.environ.get(WHISPER_COMPUTE_ENV, "").strip().lower() or WHISPER_CUDA_COMPUTE[0]
    if raw not in WHISPER_CUDA_COMPUTE:
        raise ValueError(f"{WHISPER_COMPUTE_ENV} must be one of {', '.join(WHISPER_CUDA_COMPUTE)} (got {raw!r})")
    return raw


def _resample(audio: np.ndarray, sr: int, target: int = 16000) -> np.ndarray:
    if sr == target:
        return audio.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, target)
    return resample_poly(audio, target // g, sr // g).astype(np.float32)


_resample_16k = _resample


# Languages Whisper knows (ISO 639-1); any other book language is left to its own detection
WHISPER_LANGUAGES = frozenset(
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha he hi hr ht hu hy id is "
    "it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si "
    "sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh".split())


class ASR:
    """Transcribes float32 mono audio into text in ``language``."""

    name = ""
    notice = ""  # something the user should know although the recogniser works; the render shows it as a warning

    def __init__(self, language: str = "ru"):
        language = {"nb": "no"}.get(language, language)
        self.language = language if language in WHISPER_LANGUAGES else None

    def transcribe(self, audio: np.ndarray, sample_rate: int, prompt: str | None = None,
                   language: str | None = None) -> str:
        """``language`` overrides the recogniser's own for one fragment (a stretch in another language)."""
        raise NotImplementedError

    def transcribe_words(self, audio: np.ndarray, sample_rate: int, language: str | None = None):
        """The text and its words as (word, start, end) in seconds, for the phoneme check (folivox.qa.phonemes);
        words None when the recogniser gives no times."""
        return self.transcribe(audio, sample_rate, language=language), None

    def transcribe_file(self, path) -> str:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return self.transcribe(audio.mean(axis=1), sr)


class MLXWhisper(ASR):
    name = "mlx-whisper"

    def __init__(self, language: str = "ru", model: str | None = None):
        super().__init__(language)
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as e:
            raise ASRUnavailable("mlx-whisper is not installed: pip install 'folivox[qa]'") from e
        self.model = model or MLX_MODEL
        if not os.path.isdir(self.model):
            from folivox import offline

            # from the cache without asking the hub when it is there (folivox.offline), downloaded the first time
            try:
                self.model = offline.repo_path(self.model, "speech recognition model", required=MLX_REQUIRED)
            except offline.OfflineMissing as e:
                raise ASRUnavailable(str(e)) from None
            except ImportError:
                pass

    def transcribe(self, audio, sample_rate, prompt=None, language=None):
        import mlx_whisper

        r = mlx_whisper.transcribe(_resample(audio, sample_rate), path_or_hf_repo=self.model,
                                   language=language or self.language, condition_on_previous_text=False,
                                   initial_prompt=prompt, verbose=None)
        return r["text"].strip()


def _fw_repo(model: str) -> str | None:
    """The huggingface repo faster-whisper downloads for ``model`` (None for a local path or unknown name)."""
    if "/" in model:
        return None if os.path.isdir(model) else model
    try:
        from faster_whisper.utils import _MODELS

        return _MODELS.get(model)
    except ImportError:
        return None


class FasterWhisper(ASR):
    name = "faster-whisper"

    def __init__(self, language: str = "ru", model: str | None = None, device: str | None = None,
                 compute_type: str | None = None):
        super().__init__(language)
        from folivox import gpu

        self.compute_type = compute_type or whisper_cuda_compute()  # on CUDA; checked before anything loads

        # before ctranslate2 is imported, even for the CPU: on Windows it ships a bare cudnn64_9.dll of another
        # version, and once that is loaded torch's own cuDNN sub-libraries fail (cudnnGetLibConfig, error 127)
        gpu.pin_cudnn()
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise ASRUnavailable("faster-whisper is not installed: pip install 'folivox[qa]'") from e
        if device is None:
            try:
                from folivox import gpu

                device = gpu.whisper_device()
            except ImportError:
                device = "cpu"
        self.model = model or FW_MODEL
        # the model folder: from the cache without asking the hub when it is there (folivox.offline), else downloaded
        # (~1.6 GB, retried and resumed); WhisperModel then loads a local folder and makes no request of its own
        repo = _fw_repo(self.model)
        if repo is not None:
            from folivox import offline

            try:
                self.model = offline.repo_path(repo, "speech recognition model", required=FW_REQUIRED)
            except offline.OfflineMissing as e:
                raise ASRUnavailable(str(e)) from None

        def load(dev: str):
            compute = self.compute_type if dev == "cuda" else "int8"
            return WhisperModel(self.model, device=dev, compute_type=compute)
        try:
            self._fw = load(device)
        except Exception:
            if device != "cuda":
                raise
            # CUDA failed although its self-test passed (perhaps a kept pass, folivox.gpu): test it again, and use the
            # CPU when the test now fails; when it passes, the failure is not CUDA's and is reported as before
            gpu.selftest_failed()
            if gpu.whisper_device() == "cuda":
                raise
            device = "cpu"
            self._fw = load(device)
        self.device = device

    def transcribe(self, audio, sample_rate, prompt=None, language=None):
        # temperature 0 only: faster-whisper's default falls back to sampling at 0.2 ... 1.0 when a decode looks like
        # garbage (compression ratio, log-probability), up to six decodes of a take that fails QA anyway, with a
        # transcript that changes run to run. On a set of 89 takes (good ones and deliberately broken ones) every
        # verdict stayed the same and a pass over the set took about 25 % less time.
        return self._run(audio, sample_rate, prompt, language)[0]

    def transcribe_words(self, audio, sample_rate, language=None):
        # word times are found after decoding (cross-attention alignment), so the text is the same
        return self._run(audio, sample_rate, None, language, words=True)

    def _run(self, audio, sample_rate, prompt, language, words=False):
        try:
            segments, _ = self._fw.transcribe(_resample(audio, sample_rate), language=language or self.language,
                                              beam_size=1, condition_on_previous_text=False, initial_prompt=prompt,
                                              vad_filter=False, temperature=0.0, word_timestamps=words)
            segments = list(segments)
        except RuntimeError:
            if getattr(self, "device", None) == "cuda":  # a CUDA launch failure: the next render tests CUDA again
                from folivox import gpu

                gpu.selftest_failed()
            raise
        text = " ".join(s.text.strip() for s in segments).strip()
        if not words:
            return text, None
        return text, [(w.word.strip(), w.start, w.end) for s in segments for w in (s.words or ())]


OPENAI_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "gpt-transcribe"  # $0.0045 per minute of audio (OpenAI's pricing page, December 2026)
# A server of the user's own (base_url) with no model configured is asked as it always was: many such servers ignore
# the name, and they know the ``language`` field, not the ``languages`` of gpt-transcribe.
COMPATIBLE_MODEL = "gpt-4o-transcribe"
# The day OpenAI shuts a transcription model down (developers.openai.com/api/docs/deprecations). Of the two suggested
# replacements only gpt-transcribe takes files at /audio/transcriptions; gpt-live-transcribe is Realtime only.
OPENAI_MODEL_ENDS = {
    "gpt-4o-mini-transcribe-2025-03-20": date(2027, 1, 20),
    "gpt-4o-mini-transcribe-2025-12-15": date(2027, 2, 26),
    "gpt-4o-mini-transcribe": date(2027, 2, 26),
    "gpt-4o-transcribe": date(2027, 2, 26),
    "gpt-4o-transcribe-diarize": date(2027, 2, 26),
    "whisper-1": date(2027, 2, 26),
}


def _is_openai(base_url: str) -> bool:
    """OpenAI's own API, its regional hosts (eu.api.openai.com) included."""
    host = urllib.parse.urlsplit(base_url).hostname or ""
    return host == "api.openai.com" or host.endswith(".api.openai.com")


class OpenAIASR(ASR):
    """OpenAI-compatible transcription API. Costs money per minute; uses the user's own key."""

    name = "openai"

    def __init__(self, language: str = "ru", model: str | None = None, base_url: str = OPENAI_URL,
                 api_key_env: str = "OPENAI_API_KEY"):
        from folivox.config import api_key

        super().__init__(language)
        self.base_url = base_url.rstrip("/")
        official = _is_openai(self.base_url)
        self.model = model or (OPENAI_MODEL if official else COMPATIBLE_MODEL)
        # another server may go on serving whisper-1 under that name: only OpenAI's own API has the end dates
        end = OPENAI_MODEL_ENDS.get(self.model) if official else None
        if end:
            day = f"{end:%B} {end.day}, {end.year}"
            fix = f'set model = "{OPENAI_MODEL}" in [asr.openai] of config.toml, or remove the model line'
            if providers.today() >= end:
                raise ASRUnavailable(f"OpenAI shut down the speech recognition model {self.model} on {day}: {fix}")
            self.notice = f"OpenAI shuts down the speech recognition model {self.model} on {day}: {fix}"
        self._refused_languages: set[str] = set()
        self.key = api_key(api_key_env, "openai ASR")

    def transcribe(self, audio, sample_rate, prompt=None, language=None):
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, _resample(audio, sample_rate), 16000, format="WAV", subtype="PCM_16")
        fields = {"model": self.model, "response_format": "json"}
        if prompt:
            fields["prompt"] = prompt
        language = language or self.language
        if self.model != OPENAI_MODEL:
            return self._send({**fields, "language": language} if language else fields, buf.getvalue())
        # gpt-transcribe takes a list of languages instead of ``language``, and refuses a request with a code it does
        # not know. OpenAI publishes no list of them, so a refused one is left to the model's own detection.
        language = {"jw": "jv"}.get(language, language)  # Whisper's own code for Javanese
        if language and language not in self._refused_languages:
            try:
                return self._send({**fields, "languages[]": language}, buf.getvalue())
            except _Refused as e:
                if e.status not in (400, 422) or "language" not in str(e).lower():
                    raise
                self._refused_languages.add(language)
        return self._send(fields, buf.getvalue())

    def _send(self, fields: dict, wav: bytes) -> str:
        from folivox.voicegen.cloud import Response, error_text

        body, ctype = _multipart(fields, ("file", "audio.wav", wav))
        req = urllib.request.Request(f"{self.base_url}/audio/transcriptions", data=body, method="POST",
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["text"].strip()
        except urllib.error.HTTPError as e:
            why = error_text(Response(e.code, e.read() or b"", {})) or e.reason
            raise _Refused(f"{self.model}: HTTP {e.code}, {why}", e.code) from None


class _Refused(RuntimeError):
    """The transcription server answered with an error; the message carries its own explanation."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def _multipart(fields: dict, file: tuple[str, str, bytes]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    name, filename, data = file
    out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
              f"Content-Type: application/octet-stream\r\n\r\n".encode())
    out.write(data + f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


_rosetta_logged = False


def _warn_rosetta() -> None:
    """Log once that an x86_64 Python under Rosetta cannot use mlx-whisper (falls back to faster-whisper)."""
    global _rosetta_logged
    if _rosetta_logged or sys.platform != "darwin":
        return
    _rosetta_logged = True
    from folivox.tts.native_setup import under_rosetta

    if under_rosetta():
        import logging

        logging.getLogger("folivox").warning(
            "Python runs under Rosetta (x86_64); reinstall with the arm64 installer to use Metal/MLX. "
            "Speech recognition falls back to faster-whisper on the CPU.")


def auto(language: str = "ru", device: str | None = None, **kwargs) -> ASR:
    """mlx-whisper on Apple Silicon, faster-whisper elsewhere (``device="cpu"`` keeps it off the GPU)."""
    if sys.platform == "darwin" and platform.machine() == "arm64" and not os.environ.get("FOLIVOX_NO_MLX"):
        return MLXWhisper(language, **kwargs)
    _warn_rosetta()
    return FasterWhisper(language, device=device, **kwargs)


def _installed(module: str) -> bool:
    if module in sys.modules:
        return sys.modules[module] is not None
    from importlib.util import find_spec

    try:
        return find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def local_repo() -> tuple[str, tuple[str, ...]]:
    """The hub repo of the speech recognition model ``auto`` would load here, and the files it must have; raises
    ASRUnavailable when neither local recogniser is installed. Imports nothing heavy and makes no request."""
    if sys.platform == "darwin" and platform.machine() == "arm64" and not os.environ.get("FOLIVOX_NO_MLX") \
            and _installed("mlx_whisper"):
        return MLX_MODEL, MLX_REQUIRED
    if not _installed("faster_whisper"):
        raise ASRUnavailable("speech recognition is not installed: pip install 'folivox[qa]'")
    return _fw_repo(FW_MODEL) or f"Systran/faster-whisper-{FW_MODEL}", FW_REQUIRED


def Transcriber(backend: str = "auto", model: str | None = None, language: str = "ru") -> ASR:  # noqa: N802
    """Backward-compatible constructor."""
    return ASR_PROVIDERS.create(backend, language=language, model=model)


ASR_PROVIDERS: Registry = Registry("asr", default="auto")
ASR_PROVIDERS.register("auto", auto, "mlx-whisper on Apple Silicon, faster-whisper elsewhere")
ASR_PROVIDERS.register("mlx-whisper", MLXWhisper, f"Whisper ({MLX_MODEL}) on Apple Silicon", needs="folivox[qa]")
ASR_PROVIDERS.register("faster-whisper", FasterWhisper, f"Whisper {FW_MODEL} via CTranslate2", needs="folivox[qa]")
ASR_PROVIDERS.register("openai", OpenAIASR, "OpenAI-compatible transcription API (your key, paid)", local=False,
                       needs="OPENAI_API_KEY")
