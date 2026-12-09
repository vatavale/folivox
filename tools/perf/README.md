# Benchmark and quality-check scripts

Scripts for measuring Folivox with the local audio.cpp engines (CosyVoice 3, Fish S2, Fish Drama 3) and for measuring
its speech-recognition quality check. They only measure; nothing in `src/` depends on them. Every script's header gives
its command line.

| Folder | Scripts |
| --- | --- |
| `qa/` | `qa_takes.py` renders a QA eval set: good takes of public-domain fragments (`qa_evalset.json`, `qa_heldout.json`; en, ru, fr) and deliberately bad ones (a skipped sentence, a swapped word, a mispronounced name, a repeated clause, plus truncation, a cut, the wrong fragment, rushed or slowed speech, silence, noise). `qa_bench.py` times the Whisper check and gives each take a verdict at each level; `asr_score.py` reports catch rate per failure kind and false fails per group; `asr_prep.py`/`asr_run.py` run other recognisers on the same set; `qa_parakeet.py` tries Parakeet through audio.cpp. `qa_word_evalset.json` is the word-level check's set (names read right and wrong, swapped words, native non-English fragments); `tests/test_qa_words.py` holds its Whisper transcripts. `qa_phoneme_eval.py` runs the phoneme check of listed words over the misread and good name takes of both sets. |
| `bench/` | `bench_native.py`: one engine on a fixed Aesop fragment set (warm clip, pass medians, RTF, the server's own stage timings, VRAM read with NVML). `request_path.py`: where one fragment's time goes and how RTF follows fragment length (`request_path_fragments.json`, made by `make_request_path_fragments.py`). `bench_pipeline.py`: a small public-domain book rendered per engine in a throwaway container, with `--compare`. `bench_finish.py`: the chapter finishing step. `speedscope_top.py`: a py-spy profile summary. |
| `audiocpp/` | `s2_token_check.py`: compares two bench runs' WAV takes (and generated codes, when the server build dumps them). |
| `tags/` | `expressive_tags_spike.py`: which inline tags each engine honours, ignores or reads aloud. `autotag_spike.py`: rules and an LLM propose tags, scored against hand-tagged gold paragraphs (`autotag_gold*.json`). |

Tests (CPU only, outside the default run): `uv run pytest tools/perf/tests -q`.

## Running

Most scripts run inside a throwaway container made from the Folivox image, with the studio's data volume read-only:

    docker run -d --name perf-sandbox --gpus all --network none --user 1000:1000 \
      -v folivox_folivox-data:/data:ro -v "$HOME/.cache/folivox-perf/sb:/sb" -v "$PWD/tools/perf:/perf:ro" \
      -e TMPDIR=/sb/tmp -e XDG_CACHE_HOME=/sb/cache -e HF_HUB_OFFLINE=1 \
      --entrypoint sleep ghcr.io/vatavale/folivox:cuda infinity
    docker exec perf-sandbox /opt/folivox/bin/python /perf/bench/bench_native.py --engine cosyvoice3 --out /sb/results/cv
    docker exec perf-sandbox /opt/folivox/bin/python /perf/qa/qa_takes.py --out /sb/evalset

Nothing is written to the data volume: `FOLIVOX_NATIVE_DIR` points the server's log and reference cache into `/sb`.
The benches clone one reference voice, a folder with `voice.flac` and `meta.json` (its `transcript`): set
`FOLIVOX_PERF_VOICE` (default `/data/share/folivox/voices/bench`). A bundled LibriVox catalog voice keeps results
shareable. `bench_pipeline.py` runs on the host and drives Docker itself (`FOLIVOX_PERF_IMAGE`,
`FOLIVOX_PERF_DATA_VOLUME`, `FOLIVOX_PERF_DIR`).

## Habits the scripts keep

- One GPU user at a time: `bench_pipeline.py` takes a lock file (`--lock`) around each render.
- GPU memory is read in-process with NVML, not by polling nvidia-smi: under WSL2 each nvidia-smi call is suspected of
  leaking host resources (microsoft/WSL#42371).
- No request is killed mid-flight: no request timeouts, and a run stops between requests (a stop file).
- No audio is committed. Every take set is rendered again by the script that made it; all text is public domain
  (Aesop, Krylov, La Fontaine, Carroll, Alcott, Austen) or written for the evals.
