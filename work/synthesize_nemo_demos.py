import csv
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import nemo
import numpy as np
import soundfile as sf
import torch
from nemo.collections.tts.models import FastPitchModel, HifiGanModel

from spa_tts.manifests import ab_audio_jobs

OUT_DIR = ROOT / "outputs/nemo_demos_natural"
PREPARED = OUT_DIR / "manifest_prepared.json"
FINAL = OUT_DIR / "manifest.json"
SPEAKER_ID = 5
SAMPLE_RATE = 44100
MODEL_DIR = ROOT / "work/models"


def main():
    payload = json.loads(PREPARED.read_text(encoding="utf-8"))
    torch.set_grad_enabled(False)
    spec_generator = FastPitchModel.restore_from(
        str(MODEL_DIR / "tts_es_fastpitch_multispeaker.nemo"), map_location="cpu"
    ).eval()
    vocoder = HifiGanModel.restore_from(
        str(MODEL_DIR / "tts_es_hifigan_ft_fastpitch_multispeaker.nemo"), map_location="cpu"
    ).eval()

    rows = []
    for demo in payload["demos"]:
        sources = ab_audio_jobs(demo)
        demo_audio = []
        for ipa_source, nemo_input, wav_path in sources:
            parsed = spec_generator.parse(nemo_input, normalize=False)
            spectrogram = spec_generator.generate_spectrogram(tokens=parsed, speaker=SPEAKER_ID)
            audio_tensor = vocoder.convert_spectrogram_to_audio(spec=spectrogram)
            audio = np.asarray(audio_tensor.detach().cpu().numpy()).squeeze().astype(np.float32)
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav_path, audio, SAMPLE_RATE, subtype="PCM_16")
            audio_result = {
                "ipa_source": ipa_source,
                "nemo_ipa_input": nemo_input,
                "speaker_id": SPEAKER_ID,
                "sample_rate_hz": SAMPLE_RATE,
                "duration_seconds": round(len(audio) / SAMPLE_RATE, 3),
                "samples": int(len(audio)),
                "peak": round(peak, 6),
                "rms": round(rms, 6),
                "wav": str(wav_path),
                "audio_valid": bool(len(audio) > SAMPLE_RATE and peak > 1e-4 and rms > 1e-5),
            }
            demo_audio.append(audio_result)
            rows.append({
                "id": demo["id"],
                "ipa_source": ipa_source,
                "raw_text": demo["raw_text"],
                "regex_hints": "|".join(demo["regex_hints"]),
                "tn_es_419": demo["tn_es_419"],
                **audio_result,
            })
            print(
                json.dumps(
                    {
                        "id": demo["id"],
                        "ipa_source": ipa_source,
                        "duration": audio_result["duration_seconds"],
                        "rms": audio_result["rms"],
                    }
                )
            )
        demo["audio"] = demo_audio
        # Preserve the original single-audio summary as the LLM branch.
        demo.update({key: value for key, value in demo_audio[0].items() if key != "ipa_source"})

    payload["tts"] = {
        "toolkit": f"NVIDIA NeMo {nemo.__version__}",
        "torch": torch.__version__,
        "platform": platform.platform(),
        "fastpitch": "tts_es_fastpitch_multispeaker (NGC 1.15.0)",
        "vocoder": "tts_es_hifigan_ft_fastpitch_multispeaker (NGC 1.15.0)",
        "speaker_id": SPEAKER_ID,
        "sample_rate_hz": SAMPLE_RATE,
        "device": "cpu",
    }
    FINAL.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT_DIR / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if len(rows) != 2 * len(payload["demos"]):
        raise RuntimeError("Each demo must produce one LLM and one eSpeak audio file")
    if not all(row["audio_valid"] for row in rows):
        raise RuntimeError("At least one synthesized WAV failed duration/amplitude validation")
    print(json.dumps({"synthesized": len(rows), "ab_pairs": len(payload["demos"]), "manifest": str(FINAL)}))


if __name__ == "__main__":
    main()
