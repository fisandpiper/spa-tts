"""IPA normalization, transparent NeMo adaptation, and comparison metrics."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

NEMO_IPA_SYMBOLS = frozenset("abdefhijklmnoprstuwxðŋəɛɟɡɣɪɲɾʃʊʎʒʝˈˌːβ")
IPA_VOWELS = frozenset("aeiouəɛɪʊ")


@dataclass(frozen=True)
class IpaAdaptation:
    raw: str
    adapted: str
    rewrites: tuple[str, ...]
    unsupported_symbols: tuple[str, ...]


def adapt_ipa_for_nemo(value: str, *, reject_unsupported: bool = False) -> IpaAdaptation:
    raw = unicodedata.normalize("NFC", value).strip()
    adapted = raw
    rewrites: list[str] = []
    if (adapted.startswith("/") and adapted.endswith("/")) or (
        adapted.startswith("[") and adapted.endswith("]")
    ):
        adapted = adapted[1:-1]
        rewrites.append("remove_outer_delimiters")
    for source, target, label in (
        ("g", "ɡ", "ascii_g_to_script_g"),
        ("θ", "s", "theta_to_seseo_s"),
        ("z", "s", "z_to_seseo_s"),
        ("χ", "x", "chi_to_x"),
        ("͡", "", "remove_tie_bar"),
        (" ", "", "remove_spaces"),
        (".", "", "remove_syllable_dots"),
    ):
        if source in adapted:
            adapted = adapted.replace(source, target)
            rewrites.append(label)

    rendered: list[str] = []
    pending_stress: list[str] = []
    stress_moved = False
    for char in adapted:
        if char in {"ˈ", "ˌ"}:
            pending_stress.append(char)
        elif char in IPA_VOWELS:
            if pending_stress:
                stress_moved = stress_moved or bool(rendered and rendered[-1] not in IPA_VOWELS)
                rendered.extend(pending_stress)
                pending_stress.clear()
            rendered.append(char)
        else:
            rendered.append(char)
    rendered.extend(pending_stress)
    adapted = "".join(rendered)
    if stress_moved:
        rewrites.append("align_stress_before_vowel")
    unsupported = tuple(sorted(set(adapted) - NEMO_IPA_SYMBOLS))
    if reject_unsupported and (unsupported or not adapted):
        raise ValueError(f"Unsupported NeMo IPA symbols {unsupported!r} in {adapted!r}")
    return IpaAdaptation(raw, adapted, tuple(dict.fromkeys(rewrites)), unsupported)


def _edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_phone in enumerate(reference, start=1):
        current = [i]
        for j, hyp_phone in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_phone != hyp_phone),
                )
            )
        previous = current
    return previous[-1]


def phoneme_error_rate(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _edit_distance(reference, hypothesis) / len(reference)


def relaxed_ipa(value: str) -> str:
    table = str.maketrans({"β": "b", "ð": "d", "ɣ": "ɡ", "ɛ": "e", "ɪ": "i", "ʊ": "u"})
    return value.translate(table).replace("ˌ", "")
