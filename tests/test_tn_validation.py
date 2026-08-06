import pytest

from spa_tts.tn_validation import validate_tn


@pytest.mark.parametrize(
    ("source", "mutant", "label"),
    [
        ("Costó MXN 25.", "Costó veinticinco.", "currency_identity_lost"),
        ("Subió 25%.", "Subió veinticinco.", "percentage_marker_lost"),
        ("Estuvo a -5 °C.", "Estuvo a cinco grados Celsius.", "signed_quantity_marker_lost"),
        ("Visita https://a.mx", "Visita a punto eme equis", "url_structure_lost"),
        ("ext. 23", "dos tres", "telephone_extension_lost"),
    ],
)
def test_severe_mutations_are_rejected(source, mutant, label):
    result = validate_tn(source, mutant)
    assert not result.valid
    assert label in result.severe_errors


def test_valid_verbalization_passes():
    result = validate_tn("Subió 25%.", "Subió veinticinco por ciento.")
    assert result.valid
