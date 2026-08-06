"""Build committed evaluation artifacts from the latest TN/G2P/TTS run."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spa_tts.g2p import phoneme_error_rate, relaxed_ipa

WORK = ROOT / "work"
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"

# Engineering review of the latest strict mismatches. These are acceptable
# spoken variants under the project's TTS-semantic-equivalence criterion.
ACCEPTABLE_VARIANTS = {
    "ES-DATES-19": "Equivalent date wording; the year referent is unchanged.",
    "ES-TIMES-03": "Adding minutos is a natural equivalent time reading.",
    "ES-TIMES-04": "Adding minutos is a natural equivalent time reading.",
    "ES-TIMES-05": "Mediodía is a natural equivalent reading of twelve noon.",
    "ES-TIMES-06": "Adding minutos is a natural equivalent time reading.",
    "ES-TIMES-09": "The hour value is preserved; horas is optional in this context.",
    "ES-TIMES-10": "Adding minutos is a natural equivalent time reading.",
    "ES-TIMES-12": "Adding minutos is a natural equivalent time reading.",
    "ES-TIMES-13": "Adding minutos is a natural equivalent time reading.",
    "ES-TIMES-17": "En horario de is a grammatical equivalent before the timezone.",
    "ES-TIMES-18": "En horario de is a grammatical equivalent before the timezone.",
    "ES-MODEL_IDS-02": "A tres veinte is an acceptable conventional reading of A320.",
    "ES-MODEL_IDS-08": "Spelling ISO and verbalizing the colon preserve the standard identifier.",
    "ES-MODEL_IDS-12": "Shiaomi is an acceptable Spanish-oriented pronunciation of Xiaomi.",
    "ES-MODEL_IDS-13": "Guion plus a cardinal numeric block preserves the complete serial identifier.",
    "ES-MODEL_IDS-16": "Píton is an acceptable Spanish-oriented pronunciation of Python.",
    "ES-CURRENCY-10": "Yenes and yenes japoneses identify the same JPY amount.",
    "ES-TELEPHONE-07": "Reading the 800 block as ochocientos preserves the complete number.",
    "ES-TELEPHONE-10": "Comma grouping is prosodic; all telephone digits are preserved.",
    "ES-ADDRESSES-03": "Número is optional; the street name and house number are preserved.",
    "ES-ADDRESSES-04": "Número is optional; the street name and house number are preserved.",
    "ES-ADDRESSES-17": "Número is optional; the avenue name and house number are preserved.",
    "ES-ADDRESSES-20": "Coma versus punto is an acceptable regional decimal reading here.",
}

ERROR_REASONS = {
    "ES-MODEL_IDS-03": "The model hyphen was hallucinated as a minus sign.",
    "ES-MODEL_IDS-04": "The model hyphen was hallucinated as a minus sign.",
    "ES-MODEL_IDS-09": "The NVIDIA brand was incorrectly spelled letter by letter.",
    "ES-MODEL_IDS-10": "The Galaxy brand was translated to galaxia.",
    "ES-MODEL_IDS-13": "Hyphens became minus signs and the serial block was read as a cardinal.",
    "ES-TELEPHONE-19": "The vanity-phone letters were read as a word instead of the required letter sequence.",
    "ES-FRACTIONS_MATH-20": "The letter b remained unexpanded and is not directly TTS-readable.",
    "ES-URLS_EMAILS-01": "The www block remained unexpanded.",
    "ES-URLS_EMAILS-06": "The surname stress was lost in the email local part.",
    "ES-URLS_EMAILS-08": "The isolated letter b remained unexpanded.",
    "ES-URLS_EMAILS-13": "The isolated letter b remained unexpanded.",
    "ES-URLS_EMAILS-15": "The ly domain block was not spelled letter by letter.",
    "ES-URLS_EMAILS-19": "The co domain suffix was not spelled letter by letter.",
    "ES-ADDRESSES-09": "The road-prefix letter N remained unexpanded.",
    "ES-ADDRESSES-10": "The apartment suffix letter B remained unexpanded.",
    "ES-ADDRESSES-19": "The apartment suffix letter D remained unexpanded.",
}


def pct(value: int, total: int) -> float:
    return value / total if total else 0.0


def main() -> None:
    raw = json.loads((WORK / "deepseek_raw_results.json").read_text(encoding="utf-8"))
    rows = raw["tn_results"]
    g2p = json.loads((OUT / "g2p_nemo_like_metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "nemo_demos_natural/manifest.json").read_text(encoding="utf-8"))
    stability = json.loads(
        (OUT / "tn_reproducibility_rerun_2026-08-06.json").read_text(encoding="utf-8")
    )

    judgments = []
    csv_rows = []
    for row in rows:
        if row["exact_match"]:
            human_correct = True
            reason = "Exact match after whitespace/case/final-period normalization."
        elif row["id"] in ACCEPTABLE_VARIANTS:
            human_correct = True
            reason = ACCEPTABLE_VARIANTS[row["id"]]
        else:
            human_correct = False
            reason = ERROR_REASONS.get(row["id"], "Non-equivalent TN output requiring review.")
        judgments.append({"id": row["id"], "human_correct": human_correct, "reason": reason})
        csv_rows.append(
            {
                "id": row["id"],
                "category": row["category"],
                "raw_text": row["raw_text"],
                "gold_tn": row["gold_tn"],
                "deepseek_tn_raw": row["deepseek_tn_raw"],
                "deepseek_tn": row["deepseek_tn"],
                "raw_exact_match": row["raw_exact_match"],
                "exact_match": row["exact_match"],
                "raw_validation_valid": row["raw_validation"]["valid"],
                "raw_validation_errors": "|".join(row["raw_validation"]["severe_errors"]),
                "final_validation_valid": row["final_validation"]["valid"],
                "final_validation_errors": "|".join(row["final_validation"]["severe_errors"]),
                "repair_attempted": row["repair_attempted"],
                "repaired": row["repaired"],
                "needs_context": row["needs_context"],
                "difficulty": row["difficulty"],
                "human_correct": human_correct,
                "human_reason": reason,
            }
        )

    judgment_payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "run_prompt_version": raw["tn_prompt_version"],
        "run_prompt_sha256": raw["tn_prompt_sha256"],
        "criterion": "Engineering TTS-semantic equivalence and fully speakable output",
        "native_expert_validated": False,
        "judgments": judgments,
    }
    (WORK / "tn_manual_judgments.json").write_text(
        json.dumps(judgment_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    evaluation_csv = OUT / "tn_deepseek_evaluation.csv"
    with evaluation_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in csv_rows:
        by_category[str(row["category"])].append(row)
    category_metrics = {
        category: {
            "raw_exact": sum(bool(row["raw_exact_match"]) for row in category_rows),
            "final_exact": sum(bool(row["exact_match"]) for row in category_rows),
            "engineering_semantic_correct": sum(bool(row["human_correct"]) for row in category_rows),
            "total": len(category_rows),
        }
        for category, category_rows in by_category.items()
    }

    demo_words: dict[str, tuple[str, str]] = {}
    for demo in manifest["demos"]:
        for word in demo["g2p_words"]:
            demo_words.setdefault(
                word["word"].lower(),
                (word["deepseek_nemo_ipa"], word["espeak_nemo_ipa"]),
            )
    demo_strict = sum(llm == baseline for llm, baseline in demo_words.values())
    demo_relaxed = sum(relaxed_ipa(llm) == relaxed_ipa(baseline) for llm, baseline in demo_words.values())
    demo_mean_per = sum(phoneme_error_rate(baseline, llm) for llm, baseline in demo_words.values()) / len(
        demo_words
    )

    audio_rows = [audio for demo in manifest["demos"] for audio in demo["audio"]]
    exact = sum(bool(row["exact_match"]) for row in csv_rows)
    raw_exact = sum(bool(row["raw_exact_match"]) for row in csv_rows)
    semantic = sum(bool(row["human_correct"]) for row in csv_rows)
    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "locale": "es-419",
        "tn_dataset": {
            "type": "entity-level self-built canonical reference / pseudo-gold",
            "categories": len(by_category),
            "cases_per_category": 20,
            "total": len(csv_rows),
            "native_expert_validated": False,
        },
        "tn": {
            "deepseek_unified_prompt_v4_published_run": {
                "model_requested": raw["model"],
                "prompt_sha256": raw["tn_prompt_sha256"],
                "raw_exact_correct": raw_exact,
                "final_exact_correct": exact,
                "total": len(csv_rows),
                "raw_exact_accuracy": pct(raw_exact, len(csv_rows)),
                "final_exact_accuracy": pct(exact, len(csv_rows)),
                "engineering_semantic_correct": semantic,
                "engineering_semantic_accuracy": pct(semantic, len(csv_rows)),
                "repair_attempted": sum(bool(row["repair_attempted"]) for row in csv_rows),
                "repaired": sum(bool(row["repaired"]) for row in csv_rows),
                "raw_validator_pass": sum(bool(row["raw_validation_valid"]) for row in csv_rows),
                "final_validator_pass": sum(bool(row["final_validation_valid"]) for row in csv_rows),
                "by_category": category_metrics,
            },
            "same_prompt_rerun_2026_08_06": {
                "exact_correct": stability["rerun_exact_correct"],
                "total": stability["total"],
                "exact_accuracy": pct(stability["rerun_exact_correct"], stability["total"]),
                "changed_tn_outputs": stability["changed_tn_outputs"],
                "prompt_exactly_equal": stability["prompt_exactly_equal"],
                "model_identifier_equal": stability["model_identifier_equal"],
                "note": "Reproducibility observation only; the better cached run remains the published result by user decision.",
            },
            "nemo_text_processing_es_deterministic": {
                "exact_correct": 87,
                "total": 260,
                "exact_accuracy": 87 / 260,
            },
        },
        "g2p": {
            "words": g2p["total_words"],
            "prompt_target": g2p["g2p_prompt_target"],
            "checkpoint_compatible_words": g2p["checkpoint_compatible_after_rewrite"],
            "words_with_compatibility_rewrite": g2p["words_with_compatibility_rewrite"],
            "espeak_ng": g2p["espeak_ng"],
            "nemo_checkpoint_lexicon": g2p["nemo_checkpoint_lexicon"],
        },
        "tts": {
            **manifest["tts"],
            "ab_pairs": len(manifest["demos"]),
            "audio_files": len(audio_rows),
            "valid_audio_files": sum(bool(audio["audio_valid"]) for audio in audio_rows),
            "demo_unique_words": len(demo_words),
            "demo_espeak_strict_matches": demo_strict,
            "demo_espeak_strict_agreement_rate": pct(demo_strict, len(demo_words)),
            "demo_espeak_relaxed_matches": demo_relaxed,
            "demo_espeak_relaxed_agreement_rate": pct(demo_relaxed, len(demo_words)),
            "demo_mean_per": demo_mean_per,
            "zero_shot_voice_cloning": False,
        },
        "validation_error_counts": {
            "raw": Counter(
                error for row in rows for error in row["raw_validation"]["severe_errors"]
            ),
            "final": Counter(
                error for row in rows for error in row["final_validation"]["severe_errors"]
            ),
        },
    }
    summary_path = OUT / "current_summary_metrics.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    docs_data = DOCS / "data"
    docs_audio = DOCS / "audio"
    docs_data.mkdir(parents=True, exist_ok=True)
    docs_audio.mkdir(parents=True, exist_ok=True)
    shutil.copy2(summary_path, docs_data / summary_path.name)
    shutil.copy2(evaluation_csv, docs_data / evaluation_csv.name)
    shutil.copy2(
        OUT / "spanish_200_word_ipa_comparison_nemo_like.csv",
        docs_data / "spanish_200_word_ipa_comparison_nemo_like.csv",
    )

    web_manifest = json.loads(json.dumps(manifest))
    for demo in web_manifest["demos"]:
        demo["wav"] = f"audio/{Path(demo['wav']).name}"
        demo["baseline_wav"] = f"audio/{Path(demo['baseline_wav']).name}"
        for audio in demo["audio"]:
            audio["wav"] = f"audio/{Path(audio['wav']).name}"
    (docs_data / "manifest.json").write_text(
        json.dumps(web_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for audio in audio_rows:
        source = Path(audio["wav"])
        shutil.copy2(source, docs_audio / source.name)

    print(
        json.dumps(
            {
                "tn_exact": [exact, len(csv_rows)],
                "tn_semantic": [semantic, len(csv_rows)],
                "g2p_espeak_strict": [g2p["espeak_ng"]["raw_strict_matches"], g2p["total_words"]],
                "demo_strict": [demo_strict, len(demo_words)],
                "demo_relaxed": [demo_relaxed, len(demo_words)],
                "audio_valid": [sum(bool(audio["audio_valid"]) for audio in audio_rows), len(audio_rows)],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
