"""Registry invariants for tyler.naming."""

import pytest

from tyler import naming


def test_ten_models_unique_keys():
    keys = [m.key for m in naming.MODELS]
    assert len(keys) == 10
    assert len(set(keys)) == 10


def test_nine_scenarios_rows_are_a_permutation():
    rows = sorted(s.gts_row for s in naming.SCENARIOS)
    assert rows == list(range(9))


def test_gdl_labels():
    assert naming.SCENARIOS_BY_NAME["historical"].gdl_label == "hist"
    assert naming.SCENARIOS_BY_NAME["hist-natural"].gdl_label is None
    assert naming.SCENARIOS_BY_NAME["ssp534"].gdl_label == "ssp534"


def test_legacy_aliases_cover_all_models_and_resolve():
    assert sorted(naming.LEGACY_ALIASES.values()) == sorted(m.key for m in naming.MODELS)
    assert naming.resolve_model("ESM5", allow_legacy=True).key == "CAN_ESM5"
    # The historically ambiguous alias resolves to the legacy meaning.
    assert naming.resolve_model("ESM2", allow_legacy=True).key == "CNRM_ESM2"


def test_legacy_alias_rejected_without_optin():
    with pytest.raises(KeyError, match="legacy short name"):
        naming.resolve_model("ESM5")


def test_resolve_by_gts_stem_and_scenario_by_gdl_label():
    assert naming.resolve_model("CanESM5").key == "CAN_ESM5"
    assert naming.resolve_scenario("hist").name == "historical"
    with pytest.raises(KeyError):
        naming.resolve_scenario("ssp999")
