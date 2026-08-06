"""Promote a better cached run while retaining a reproducibility rerun record."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spa_tts.tn_validation import validate_tn


def prompt_sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def exact_count(payload: dict[str, object]) -> int:
    return sum(bool(row["exact_match"]) for row in payload["tn_results"])


def upgrade_published_raw(published: dict[str, object], rerun: dict[str, object]) -> dict[str, object]:
    upgraded_rows = []
    for row in published["tn_results"]:
        predicted = row["deepseek_tn"]
        validation = validate_tn(row["raw_text"], predicted)
        upgraded_rows.append(
            {
                **row,
                "deepseek_tn_raw": predicted,
                "raw_exact_match": row["exact_match"],
                "raw_validation": validation.to_dict(),
                "final_validation": validation.to_dict(),
                "repair_attempted": False,
                "repaired": False,
            }
        )
    return {
        **published,
        "api_base_url": rerun.get("api_base_url", "https://api.deepseek.com"),
        "tn_prompt_version": rerun.get("tn_prompt_version", "v4-unified"),
        "ipa_prompt_version": rerun.get("ipa_prompt_version", "v4-nemo-like"),
        "tn_prompt_sha256": prompt_sha(published["tn_prompt"]),
        "ipa_prompt_sha256": prompt_sha(published["ipa_prompt"]),
        "tn_results": upgraded_rows,
        "reproducibility": {
            "published_snapshot_promoted_at_utc": datetime.now(timezone.utc).isoformat(),
            "selection_reason": "Same requested/returned model and identical prompt; retained the better cached run by user decision.",
            "rerun_record": "outputs/tn_reproducibility_rerun_2026-08-06.json",
        },
    }


def merge_ab_manifest(
    published: dict[str, object], rerun: dict[str, object], output_dir: Path
) -> dict[str, object]:
    rerun_by_id = {demo["id"]: demo for demo in rerun["demos"]}
    merged_demos = []
    for old_demo in published["demos"]:
        new_demo = rerun_by_id[old_demo["id"]]
        llm_wav = output_dir / f"{old_demo['id']}_llm.wav"
        baseline_wav = Path(new_demo["baseline_wav"])
        shutil.copy2(Path(old_demo["wav"]), llm_wav)

        old_words = old_demo["g2p_words"]
        new_words = new_demo["g2p_words"]
        if [word["word"].lower() for word in old_words] != [word["word"].lower() for word in new_words]:
            raise ValueError(f"Published and rerun word sequences differ for {old_demo['id']}")
        merged_words = []
        for old_word, new_word in zip(old_words, new_words, strict=True):
            merged_words.append(
                {
                    **old_word,
                    "compatibility_rewrites": old_word.get("compatibility_rewrites", []),
                    "espeak_nemo_ipa": new_word["espeak_nemo_ipa"],
                    "strict_match": old_word["deepseek_nemo_ipa"] == new_word["espeak_nemo_ipa"],
                }
            )

        llm_audio = {
            "ipa_source": "llm",
            "nemo_ipa_input": old_demo["nemo_ipa_input"],
            "speaker_id": old_demo["speaker_id"],
            "sample_rate_hz": old_demo["sample_rate_hz"],
            "duration_seconds": old_demo["duration_seconds"],
            "samples": old_demo["samples"],
            "peak": old_demo["peak"],
            "rms": old_demo["rms"],
            "wav": str(llm_wav),
            "audio_valid": old_demo["audio_valid"],
        }
        espeak_audio = next(audio for audio in new_demo["audio"] if audio["ipa_source"] == "espeak")
        merged_demos.append(
            {
                **old_demo,
                "g2p_words": merged_words,
                "llm_nemo_ipa_input": old_demo["nemo_ipa_input"],
                "espeak_nemo_ipa_input": new_demo["espeak_nemo_ipa_input"],
                "wav": str(llm_wav),
                "baseline_wav": str(baseline_wav),
                "audio": [llm_audio, espeak_audio],
                "duration_seconds": llm_audio["duration_seconds"],
                "samples": llm_audio["samples"],
                "peak": llm_audio["peak"],
                "rms": llm_audio["rms"],
                "audio_valid": llm_audio["audio_valid"],
            }
        )
    return {
        **rerun,
        "pipeline": [
            "raw_text",
            "regex_hints",
            "published DeepSeek TN",
            "published DeepSeek NeMo-like G2P / rerun eSpeak baseline",
            "NeMo FastPitch",
            "NeMo HiFi-GAN",
            "A/B wav",
        ],
        "deepseek_model": published.get("deepseek_model"),
        "deepseek_usage": published.get("deepseek_usage", {}),
        "demos": merged_demos,
        "snapshot_selection": {
            "llm_branch": "better previously cached run",
            "espeak_branch": "2026-08-06 rerun",
            "reason": "Identical prompt and model identifier; user selected the better published LLM result.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--published-raw", type=Path, required=True)
    parser.add_argument("--published-manifest", type=Path, required=True)
    parser.add_argument("--rerun-raw", type=Path, default=ROOT / "work/deepseek_raw_results.json")
    parser.add_argument(
        "--rerun-manifest", type=Path, default=ROOT / "outputs/nemo_demos_natural/manifest.json"
    )
    args = parser.parse_args()

    published_raw = json.loads(args.published_raw.read_text(encoding="utf-8"))
    rerun_raw = json.loads(args.rerun_raw.read_text(encoding="utf-8"))
    published_manifest = json.loads(args.published_manifest.read_text(encoding="utf-8"))
    rerun_manifest = json.loads(args.rerun_manifest.read_text(encoding="utf-8"))

    same_tn_prompt = published_raw["tn_prompt"] == rerun_raw["tn_prompt"]
    same_ipa_prompt = published_raw["ipa_prompt"] == rerun_raw["ipa_prompt"]
    same_model = published_raw["model"] == rerun_raw["model"]
    if not (same_tn_prompt and same_ipa_prompt and same_model):
        raise ValueError("Cannot promote snapshots with different prompts or model identifiers")

    published_by_id = {row["id"]: row for row in published_raw["tn_results"]}
    rerun_by_id = {row["id"]: row for row in rerun_raw["tn_results"]}
    changed_ids = [
        case_id
        for case_id, row in published_by_id.items()
        if row["deepseek_tn"] != rerun_by_id[case_id]["deepseek_tn"]
    ]
    stability = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_model": published_raw["model"],
        "prompt_version": rerun_raw.get("tn_prompt_version", "v4-unified"),
        "tn_prompt_sha256": prompt_sha(published_raw["tn_prompt"]),
        "ipa_prompt_sha256": prompt_sha(published_raw["ipa_prompt"]),
        "prompt_exactly_equal": same_tn_prompt,
        "ipa_prompt_exactly_equal": same_ipa_prompt,
        "model_identifier_equal": same_model,
        "published_exact_correct": exact_count(published_raw),
        "rerun_exact_correct": exact_count(rerun_raw),
        "total": len(published_raw["tn_results"]),
        "changed_tn_outputs": len(changed_ids),
        "changed_tn_ids": changed_ids,
        "selection": "published_cached_run",
        "interpretation": "Hosted-model output drift under identical prompt and model identifier; the better cached run remains the published result.",
    }
    stability_path = ROOT / "outputs/tn_reproducibility_rerun_2026-08-06.json"
    stability_path.write_text(json.dumps(stability, ensure_ascii=False, indent=2), encoding="utf-8")

    upgraded_raw = upgrade_published_raw(published_raw, rerun_raw)
    args.rerun_raw.write_text(json.dumps(upgraded_raw, ensure_ascii=False, indent=2), encoding="utf-8")
    merged_manifest = merge_ab_manifest(
        published_manifest,
        rerun_manifest,
        ROOT / "outputs/nemo_demos_natural",
    )
    args.rerun_manifest.write_text(json.dumps(merged_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stability, ensure_ascii=False))


if __name__ == "__main__":
    main()
