from song_structure import analyze, bars


def phrase(names):
    return [{("0", "1", name)} for name in names]


def test_vamp_is_not_a_return():
    stats = analyze(phrase("AB" * 8))
    assert stats["longest_loop"] == 16
    assert stats["period"] == 2
    assert stats["loop_share"] == 14 / 16
    assert not stats["returns"]


def test_return_requires_contrast():
    stats = analyze(phrase("ABCDEFGHABCD"))
    assert stats["returns"] == [[1, 9]]
    assert stats["loop_share"] == 0
    assert not analyze(phrase("ABCD" * 3))["returns"]


def test_long_cycles_allow_fills_and_exclude_short_loops():
    a = "ABCDEFGH"
    assert analyze(phrase(a * 2))["section_cycles"] == 0
    result = analyze(phrase(a + "ABCDEFGR" + a))
    assert result["section_cycles"] == 2 / 3
    assert result["cycle_lag"] == 8
    assert not result["loop_share"]
    assert not analyze(phrase("AB" * 24))["section_cycles"]
    assert not analyze(phrase(a + "ABZDEFGH" + "ABCDYFGH"))["section_cycles"]


def test_velocity_and_rests():
    seq = bars(
        [
            "Bar_None",
            "Position_0",
            "Program_1",
            "Pitch_64",
            "Velocity_35",
            "Bar_None",
            "Position_0",
            "Program_1",
            "Pitch_64",
            "Velocity_95",
        ]
    )
    assert seq[0] == seq[1]
    assert analyze([set()] * 12)["longest_loop"] == 0
