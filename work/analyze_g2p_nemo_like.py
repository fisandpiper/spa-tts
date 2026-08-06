import csv
import io
import json
import os
import tarfile
import unicodedata
from pathlib import Path

import espeakng_loader
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
OUT = ROOT / "outputs"
MODEL_PATH = WORK / "models/tts_es_fastpitch_multispeaker.nemo"
ALLOWED_NEMO_IPA = set("abdefhijklmnoprstuwxðŋəɛɟɡɣɪɲɾʃʊʎʒʝˈˌːβ")
IPA_VOWELS = set("aeiouəɛɪʊ")

RESIDUAL_CAUSES = {
    "entonces": "DeepSeek adds secondary stress and differs in primary-stress placement after seseo repair.",
    "alguien": "DeepSeek uses stop [ɡ] after l; eSpeak and the NeMo lexicon use approximant [ɣ].",
    "estado": "DeepSeek adds secondary stress not present in the eSpeak/NeMo entry.",
    "ayudar": "DeepSeek uses NeMo-like intervocalic [jj], while this eSpeak voice uses [ʝ].",
    "ustedes": "DeepSeek shifts stress and adds secondary stress; the vowel/consonant sequence is otherwise close.",
    "allí": "DeepSeek uses [ʝ], while eSpeak and the NeMo lexicon use intervocalic [jj].",
    "preguntar": "DeepSeek omits the secondary stress present in eSpeak/NeMo.",
    "terminar": "DeepSeek omits the secondary stress present in eSpeak/NeMo.",
    "razón": "The checkpoint lexicon uses initial [ɾɾ], while DeepSeek and current eSpeak use [r].",
}


def nemo_compatible_ipa(value: str) -> str:
    """Notation/seseo repairs required for the checkpoint inventory; no stress is removed."""
    value = unicodedata.normalize("NFC", value).strip()
    value = value.removeprefix("/").removesuffix("/")
    value = value.removeprefix("[").removesuffix("]")
    for source, target in {
        "g": "ɡ",
        "θ": "s",
        "z": "s",
        "χ": "x",
        "͡": "",
        " ": "",
        ".": "",
    }.items():
        value = value.replace(source, target)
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


def load_nemo_lexicon():
    with tarfile.open(MODEL_PATH) as archive:
        lexicon_name = next(name for name in archive.getnames() if "ipa_es_Latin_America" in name)
        stream = io.TextIOWrapper(archive.extractfile(lexicon_name), encoding="utf-8")
        lexicon = {}
        for line in stream:
            parts = line.rstrip().split(None, 1)
            if len(parts) == 2:
                word = unicodedata.normalize("NFC", parts[0]).lower()
                lexicon.setdefault(word, unicodedata.normalize("NFC", parts[1].strip()))
    return lexicon


def main():
    raw = json.loads((WORK / "deepseek_raw_results.json").read_text(encoding="utf-8"))
    words_meta = json.loads((WORK / "spanish_200_words.json").read_text(encoding="utf-8"))
    words = words_meta["words"]
    llm_ipas = raw["llm_ipa"]

    os.environ["PHONEMIZER_ESPEAK_DATA_PATH"] = str(espeakng_loader.get_data_path())
    EspeakWrapper.set_library(str(espeakng_loader.get_library_path()))
    backend = EspeakBackend("es-419", preserve_punctuation=False, with_stress=True)
    espeak_ipas = dict(zip(words, backend.phonemize(words, strip=True)))
    nemo_lexicon = load_nemo_lexicon()

    rows = []
    for rank, word in enumerate(words, start=1):
        llm_raw = unicodedata.normalize("NFC", llm_ipas[word])
        llm_nemo = nemo_compatible_ipa(llm_raw)
        espeak_ipa = unicodedata.normalize("NFC", espeak_ipas[word])
        lexicon_ipa = nemo_lexicon.get(word, "")
        unsupported_raw = "".join(sorted(set(llm_raw) - ALLOWED_NEMO_IPA))
        unsupported_final = "".join(sorted(set(llm_nemo) - ALLOWED_NEMO_IPA))
        espeak_raw_match = llm_raw == espeak_ipa
        espeak_compatible_match = llm_nemo == espeak_ipa
        lexicon_raw_match = bool(lexicon_ipa) and llm_raw == lexicon_ipa
        lexicon_compatible_match = bool(lexicon_ipa) and llm_nemo == lexicon_ipa
        if espeak_compatible_match:
            analysis = "Exact eSpeak match after optional checkpoint-symbol compatibility rewrite."
        else:
            analysis = RESIDUAL_CAUSES.get(word, "Residual NeMo-like IPA difference requiring review.")
        rows.append({
            "rank": rank,
            "word": word,
            "deepseek_raw_ipa": llm_raw,
            "deepseek_nemo_input_ipa": llm_nemo,
            "compatibility_rewrite_applied": llm_raw != llm_nemo,
            "unsupported_raw_symbols": unsupported_raw,
            "unsupported_final_symbols": unsupported_final,
            "espeak_ng_ipa": espeak_ipa,
            "espeak_raw_strict_match": espeak_raw_match,
            "espeak_nemo_compatible_match": espeak_compatible_match,
            "nemo_lexicon_ipa": lexicon_ipa,
            "nemo_lexicon_found": bool(lexicon_ipa),
            "nemo_lexicon_raw_strict_match": lexicon_raw_match,
            "nemo_lexicon_compatible_match": lexicon_compatible_match,
            "analysis": analysis,
        })

    OUT.mkdir(exist_ok=True)
    csv_path = OUT / "spanish_200_word_ipa_comparison_nemo_like.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lexicon_rows = [row for row in rows if row["nemo_lexicon_found"]]
    metrics = {
        "deepseek_model": raw["model"],
        "g2p_prompt_target": "NeMo-like Latin American Spanish IPA",
        "total_words": len(rows),
        "checkpoint_compatible_after_rewrite": sum(not row["unsupported_final_symbols"] for row in rows),
        "words_with_compatibility_rewrite": sum(row["compatibility_rewrite_applied"] for row in rows),
        "espeak_ng": {
            "raw_strict_matches": sum(row["espeak_raw_strict_match"] for row in rows),
            "raw_strict_accuracy": sum(row["espeak_raw_strict_match"] for row in rows) / len(rows),
            "nemo_compatible_matches": sum(row["espeak_nemo_compatible_match"] for row in rows),
            "nemo_compatible_accuracy": sum(row["espeak_nemo_compatible_match"] for row in rows) / len(rows),
            "residual_words": [row["word"] for row in rows if not row["espeak_nemo_compatible_match"]],
        },
        "nemo_checkpoint_lexicon": {
            "words_found": len(lexicon_rows),
            "raw_strict_matches": sum(row["nemo_lexicon_raw_strict_match"] for row in lexicon_rows),
            "raw_strict_accuracy": sum(row["nemo_lexicon_raw_strict_match"] for row in lexicon_rows) / len(lexicon_rows),
            "nemo_compatible_matches": sum(row["nemo_lexicon_compatible_match"] for row in lexicon_rows),
            "nemo_compatible_accuracy": sum(row["nemo_lexicon_compatible_match"] for row in lexicon_rows) / len(lexicon_rows),
            "residual_words": [row["word"] for row in lexicon_rows if not row["nemo_lexicon_compatible_match"]],
        },
        "comparison_csv": str(csv_path),
    }
    metrics_path = OUT / "g2p_nemo_like_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
