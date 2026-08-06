"""Manifest contracts shared by preparation, synthesis, and tests."""

from __future__ import annotations

from pathlib import Path


def ab_audio_jobs(demo: dict[str, object]) -> tuple[tuple[str, str, Path], ...]:
    llm_input = str(demo.get("llm_nemo_ipa_input") or demo.get("nemo_ipa_input") or "")
    espeak_input = str(demo.get("espeak_nemo_ipa_input") or "")
    llm_wav_value = str(demo.get("wav") or "")
    espeak_wav_value = str(demo.get("baseline_wav") or "")
    if not all((llm_input, espeak_input, llm_wav_value, espeak_wav_value)):
        raise ValueError("A/B manifest requires both IPA inputs and both WAV paths")
    llm_wav = Path(llm_wav_value)
    espeak_wav = Path(espeak_wav_value)
    if llm_wav == espeak_wav:
        raise ValueError("A/B branches must not overwrite the same WAV")
    return (("llm", llm_input, llm_wav), ("espeak", espeak_input, espeak_wav))
