"""Conservative guards for high-impact text-normalization failures."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TNValidation:
    valid: bool
    severe_errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["severe_errors"] = list(self.severe_errors)
        result["warnings"] = list(self.warnings)
        return result


def _words(value: str) -> set[str]:
    return set(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", value.lower()))


def validate_tn(source: str, normalized: str) -> TNValidation:
    """Flag only failures that are reliable without a full Spanish semantic parser."""
    source = unicodedata.normalize("NFC", source).strip()
    normalized = unicodedata.normalize("NFC", normalized).strip()
    lowered = normalized.lower()
    errors: list[str] = []
    warnings: list[str] = []

    if not normalized:
        return TNValidation(False, ("empty_output",))
    if re.search(r"\d", normalized):
        errors.append("arabic_digits_remaining")
    if source == normalized and re.search(r"\d|[%‰@€$£¥]|https?://", source):
        errors.append("semiotic_text_unchanged")

    required_markers = [
        ("%", ("por ciento",), "percentage_marker_lost"),
        ("‰", ("por mil",), "per_mille_marker_lost"),
        ("°C", ("celsius",), "celsius_marker_lost"),
        ("@", ("arroba",), "email_marker_lost"),
    ]
    for marker, readings, label in required_markers:
        if marker in source and not any(reading in lowered for reading in readings):
            errors.append(label)
    if re.search(r"https?://", source, re.IGNORECASE):
        if "dos puntos" not in lowered or "barra" not in lowered:
            errors.append("url_structure_lost")
    if re.search(r"\bext\.?\s*\d", source, re.IGNORECASE) and "extensi" not in lowered:
        errors.append("telephone_extension_lost")
    if re.search(r"(?:^|[\s(])[+-]\s*\d", source):
        expected = "menos" if re.search(r"(?:^|[\s(])-\s*\d", source) else "más"
        if expected not in lowered:
            errors.append("signed_quantity_marker_lost")

    currency_terms = {
        "USD": ("dólar", "dolar"),
        "MXN": ("peso",),
        "EUR": ("euro",),
        "GBP": ("libra",),
        "JPY": ("yen",),
        "CNY": ("yuan",),
    }
    for code, terms in currency_terms.items():
        if re.search(rf"\b{code}\b", source, re.IGNORECASE) and not any(term in lowered for term in terms):
            errors.append("currency_identity_lost")
            break

    # Ordinary alphabetic anchors are a useful warning, but names can legitimately
    # change case or expand, so this does not reject the output.
    anchors = {word for word in _words(source) if len(word) >= 4}
    missing = sorted(anchors - _words(normalized))
    if len(anchors) >= 3 and len(missing) > len(anchors) // 2:
        warnings.append("many_text_anchors_changed")

    return TNValidation(not errors, tuple(dict.fromkeys(errors)), tuple(warnings))
