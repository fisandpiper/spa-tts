import pytest

from spa_tts.manifests import ab_audio_jobs


def test_ab_manifest_produces_two_distinct_sources():
    jobs = ab_audio_jobs(
        {
            "llm_nemo_ipa_input": "|k a s a|",
            "espeak_nemo_ipa_input": "|k ˈa s a|",
            "wav": "demo_llm.wav",
            "baseline_wav": "demo_espeak.wav",
        }
    )
    assert [job[0] for job in jobs] == ["llm", "espeak"]
    assert jobs[0][2] != jobs[1][2]


def test_ab_manifest_rejects_overwrite():
    with pytest.raises(ValueError):
        ab_audio_jobs(
            {
                "nemo_ipa_input": "|a|",
                "espeak_nemo_ipa_input": "|a|",
                "wav": "same.wav",
                "baseline_wav": "same.wav",
            }
        )
