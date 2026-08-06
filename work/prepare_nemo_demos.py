import getpass
import json
import os
import re
import unicodedata
from pathlib import Path

import espeakng_loader
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper

from run_deepseek_eval import (
    IPA_PROMPT_VERSION,
    TN_PROMPT_VERSION,
    TN_SYSTEM,
    api_call,
    detect_hints,
    load_cache,
    run_ipa,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs/nemo_demos_natural"

DEMOS = [
    {
        "id": "natural_01_date_time_currency_unit",
        "raw_text": "El 03/04/2025, Marta compró 2,5 kg de café por MXN 1.250,50 y pidió que se lo entregaran a las 13:45.",
    },
    {
        "id": "natural_02_phone_extension",
        "raw_text": "Si necesitas confirmar la reserva, llama al +52 55 0070 1234 ext. 23 antes de las 12:00 p. m.; después de esa hora, la oficina estará cerrada.",
    },
    {
        "id": "natural_03_version_model_unit",
        "raw_text": "Para mejorar el rendimiento del estudio, Ana instaló la versión v2.10.3 en un equipo con RTX 4090, 16 GB de memoria y conexión Wi-Fi 6E.",
    },
    {
        "id": "natural_04_url_email",
        "raw_text": "Si quieres escuchar el informe completo, visita https://ejemplo.com/ruta?q=voz; si la página no responde, escribe a soporte+ventas@empresa.mx.",
    },
    {
        "id": "natural_05_percent_temperature",
        "raw_text": "Durante la prueba, la eficiencia subió del 12,75% al 20%, mientras la temperatura del equipo bajó de 25 °C a -5 °C.",
    },
    {
        "id": "natural_06_date_range_timezone",
        "raw_text": "La reunión del 24-XII-2024 se celebrará de 14:00 a 16:30 UTC-5 en la sala A-2, donde el equipo revisará los resultados del trimestre.",
    },
]


WORD_CHARS = "A-Za-zÁÉÍÓÚÜÑáéíóúüñ"
WORD_PATTERN = rf"[{WORD_CHARS}]+"
NEMO_IPA_SYMBOLS = set("abdefhijklmnoprstuwxðŋəɛɟɡɣɪɲɾʃʊʎʒʝˈˌːβ")
IPA_VOWELS = set("aeiouəɛɪʊ")


def align_stress_before_vowel(value: str) -> str:
    """Convert standard syllable-onset stress placement to the checkpoint convention."""
    rendered = []
    pending_stress = []
    for char in value:
        if char in {"ˈ", "ˌ"}:
            pending_stress.append(char)
        elif char in IPA_VOWELS:
            rendered.extend(pending_stress)
            pending_stress.clear()
            rendered.append(char)
        else:
            rendered.append(char)
    rendered.extend(pending_stress)
    return "".join(rendered)


def clean_llm_ipa(value: str) -> str:
    """Apply notation-only cleanup and reject phones unsupported by the checkpoint."""
    value = unicodedata.normalize("NFC", value).strip()
    value = value.removeprefix("/").removesuffix("/")
    value = value.removeprefix("[").removesuffix("]")
    value = (
        value.replace("g", "ɡ")
        .replace("θ", "s")
        .replace("z", "s")
        .replace("χ", "x")
        .replace("͡", "")
    )
    value = re.sub(r"[\s.]", "", value)
    value = align_stress_before_vowel(value)
    unsupported = sorted(set(value) - NEMO_IPA_SYMBOLS)
    if unsupported:
        raise ValueError(f"Unsupported NeMo IPA symbols {unsupported!r} in {value!r}")
    if not value:
        raise ValueError("Empty IPA from DeepSeek G2P")
    return value


def phone_tokens(value: str) -> str:
    # The Spanish FastPitch tokenizer accepts checkpoint symbols as space-separated
    # tokens inside |...|. Multi-character sequences such as jj become j j.
    return " ".join(char for char in value if not char.isspace())


def extract_words(text: str):
    return re.findall(WORD_PATTERN, text)


def to_nemo_ipa(text: str, llm_ipas, espeak_ipas):
    pieces = re.findall(rf"{WORD_PATTERN}|[^{WORD_CHARS}]+", text)
    rendered = []
    word_ipas = []
    for piece in pieces:
        if re.fullmatch(WORD_PATTERN, piece):
            key = piece.lower()
            raw_llm_ipa = unicodedata.normalize("NFC", llm_ipas[key])
            llm_ipa = clean_llm_ipa(raw_llm_ipa)
            espeak_ipa = unicodedata.normalize("NFC", espeak_ipas[key])
            word_ipas.append({
                "word": piece,
                "deepseek_raw_ipa": raw_llm_ipa,
                "deepseek_nemo_ipa": llm_ipa,
                "compatibility_rewrite_applied": raw_llm_ipa != llm_ipa,
                "espeak_ng_es_419_ipa": espeak_ipa,
                "strict_match": llm_ipa == espeak_ipa,
            })
            rendered.append(f"|{phone_tokens(llm_ipa)}|")
        else:
            rendered.append(piece)
    return "".join(rendered), word_ipas


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        api_key = getpass.getpass("DeepSeek API key (input hidden): ").strip()
    if not api_key:
        raise SystemExit("No API key provided")
    cache = load_cache()
    request_items = [
        {"id": demo["id"], "text": demo["raw_text"], "regex_hints": detect_hints(demo["raw_text"])}
        for demo in DEMOS
    ]
    response = api_call(
        api_key,
        TN_SYSTEM,
        {"items": request_items},
        f"nemo-natural-demos:{TN_PROMPT_VERSION}",
        cache,
    )
    normalized = {item["id"]: item["normalized"] for item in response["parsed"]["items"]}

    ordered_words = []
    seen_words = set()
    for demo in DEMOS:
        for word in extract_words(normalized[demo["id"]]):
            key = word.lower()
            if key not in seen_words:
                seen_words.add(key)
                ordered_words.append(key)
    llm_ipas, g2p_usage = run_ipa(api_key, cache, ordered_words, cache_namespace="nemo-natural-demos")
    missing_words = [word for word in ordered_words if word not in llm_ipas]
    if missing_words:
        raise RuntimeError(f"DeepSeek G2P omitted words: {missing_words}")

    os.environ["PHONEMIZER_ESPEAK_DATA_PATH"] = str(espeakng_loader.get_data_path())
    EspeakWrapper.set_library(str(espeakng_loader.get_library_path()))
    backend = EspeakBackend("es-419", preserve_punctuation=False, with_stress=True)
    espeak_values = backend.phonemize(ordered_words, strip=True)
    espeak_ipas = dict(zip(ordered_words, espeak_values))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for demo in DEMOS:
        tn = normalized[demo["id"]]
        nemo_input, word_ipas = to_nemo_ipa(tn, llm_ipas, espeak_ipas)
        manifest.append({
            **demo,
            "regex_hints": detect_hints(demo["raw_text"]),
            "tn_es_419": tn,
            "g2p_engine": f"DeepSeek {IPA_PROMPT_VERSION}, NeMo-like es-419 IPA",
            "g2p_comparison_baseline": "eSpeak-NG via phonemizer, voice es-419",
            "g2p_words": word_ipas,
            "nemo_ipa_input": nemo_input,
            "wav": str(OUT_DIR / f"{demo['id']}.wav"),
        })
    payload = {
        "pipeline": ["raw_text", "regex_hints", "DeepSeek TN", "DeepSeek NeMo-like G2P", "NeMo FastPitch", "NeMo HiFi-GAN", "wav"],
        "deepseek_model": response.get("model"),
        "deepseek_usage": {"tn": response.get("usage", {}), "g2p": g2p_usage},
        "demos": manifest,
    }
    (OUT_DIR / "manifest_prepared.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"prepared": len(manifest), "manifest": str(OUT_DIR / 'manifest_prepared.json')}, ensure_ascii=False))


if __name__ == "__main__":
    main()
