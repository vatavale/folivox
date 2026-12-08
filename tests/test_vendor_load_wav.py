"""The vendored CosyVoice's reference-clip loader reads a file as torchaudio's soundfile backend did (float32, channels
first, averaged to mono), on torchaudio 2.9 and later too, whose load() needs TorchCodec. Needs torchaudio (the tts
extra)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
sf = pytest.importorskip("soundfile")


def test_load_wav_reads_with_soundfile_and_resamples(tmp_path):
    from folivox.vendor.cosyvoice.utils.file_utils import load_wav

    i = np.arange(24000)
    stereo = np.stack([(i % 200 - 100) / 128, (i % 77 - 38) / 64], axis=1).astype(np.float32)
    path = tmp_path / "ref.wav"
    sf.write(str(path), stereo, 24000, subtype="PCM_16")
    data, _ = sf.read(str(path), dtype="float32", always_2d=True)

    same = load_wav(str(path), 24000)
    assert same.dtype == torch.float32 and tuple(same.shape) == (1, 24000)
    assert torch.equal(same, torch.from_numpy(data.T.copy()).mean(dim=0, keepdim=True))
    assert tuple(load_wav(str(path), 16000).shape) == (1, 16000)
