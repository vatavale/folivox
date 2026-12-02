"""Fish S2 token-equality check for the audio.cpp fast-path patches (perf hunt, 2026-12-01).

Compares the code dumps that AUDIOCPP_FISH_DUMP_CODES writes (one line per generate call: "<frames> <code>...",
codebook-major) between a reference run and one or more candidate runs of the same fragment set with the same seeds,
and the first-pass WAV takes (bench_native.py writes them to <out>/wav). Exit status 0 only if every candidate's
codes are identical to the reference's, line for line.

    python3 s2_token_check.py REF_DIR CAND_DIR [CAND_DIR ...]

Each DIR is a bench_native.py --out folder whose server ran with AUDIOCPP_FISH_DUMP_CODES=<DIR>/codes.txt.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def load_codes(d: Path) -> list[list[int]]:
    rows = []
    for line in (d / "codes.txt").read_text().splitlines():
        if line.strip():
            rows.append([int(x) for x in line.split()])
    return rows


def wav_digests(d: Path) -> dict[str, str]:
    return {p.stem: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((d / "wav").glob("*.wav"))}


def compare(ref: Path, cand: Path) -> bool:
    a, b = load_codes(ref), load_codes(cand)
    frames_a = sum(r[0] for r in a)
    frames_b = sum(r[0] for r in b)
    same_rows = sum(1 for x, y in zip(a, b) if x == y)
    first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    ok = len(a) == len(b) and first_diff is None
    wa, wb = wav_digests(ref), wav_digests(cand)
    wav_same = sum(1 for k in wa if wb.get(k) == wa[k])
    print(f"{cand.name}: generate calls {len(b)} vs {len(a)}, identical {same_rows}; "
          f"frames {frames_b} vs {frames_a} ({frames_a * 9} codes in the reference); "
          f"first differing call {first_diff}; WAV takes bit-identical {wav_same}/{len(wa)} -> "
          f"{'IDENTICAL' if ok else 'DIFFERENT'}")
    if first_diff is not None:
        x, y = a[first_diff], b[first_diff]
        n = min(len(x), len(y))
        pos = next((i for i in range(n) if x[i] != y[i]), n)
        print(f"  call {first_diff}: frames {x[0]} vs {y[0]}, first differing code index {pos - 1}")
    return ok


def main() -> int:
    if sys.argv[1:2] in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    ref, *cands = (Path(p) for p in sys.argv[1:])
    if not cands:
        print(__doc__)
        return 2
    results = [compare(ref, c) for c in cands]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
