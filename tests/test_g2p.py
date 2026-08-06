import pytest

from spa_tts.g2p import adapt_ipa_for_nemo, phoneme_error_rate, relaxed_ipa


def test_adapter_reports_every_rewrite():
    result = adapt_ipa_for_nemo("/ˈθa.go/")
    assert result.adapted == "sˈaɡo"
    assert set(result.rewrites) >= {
        "remove_outer_delimiters",
        "theta_to_seseo_s",
        "ascii_g_to_script_g",
        "remove_syllable_dots",
        "align_stress_before_vowel",
    }


def test_stress_rewrite_is_not_lost_when_later_stress_is_already_aligned():
    result = adapt_ipa_for_nemo("ˈtraˌa")
    assert result.adapted == "trˈaˌa"
    assert "align_stress_before_vowel" in result.rewrites


def test_per_and_relaxed_mapping():
    assert phoneme_error_rate("kasa", "kosa") == pytest.approx(0.25)
    assert relaxed_ipa("aβˌaðo") == "abad o".replace(" ", "")


def test_unsupported_symbols_can_be_rejected():
    with pytest.raises(ValueError):
        adapt_ipa_for_nemo("tɕao", reject_unsupported=True)
