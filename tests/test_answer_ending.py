import numpy as np

from experiments.answer_ending import align_history, prompts, report
from experiments.score_panel import verify
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_sampling import ScoreState


def test_identical_prompt_and_legal_menu_after_removing_signs():
    codec = sc.ScoreCodec(tokenizer().vocab)
    pair = prompts(codec)
    states = {}
    for key, x in pair.items():
        s = ScoreState(codec)
        for r in x[1:]:
            s.push(*r[:5].tolist())
        states[key] = s
        assert s.bar == 17 and s.length == 20
        assert s.rows[-1][sc.KIND] == sc.BAR
        assert s.palette == [1, 6, 27, 35, 68]
    original, written = states["signs"], states["written"]
    assert len(original.rows) < len(written.rows)
    assert original.options_b(sc.TRACK, 27) != written.options_b(sc.TRACK, 27)
    align_history(written, original)
    for program in original.palette:
        assert original.options_b(sc.TRACK, program) == written.options_b(
            sc.TRACK, program
        )
    # force the first guitar phrase for three bars, then return to its start
    for key, s in states.items():
        for i in range(4):
            if i:
                s.push(sc.BAR, s.meter)
            s.push(sc.TRACK, 27, sc.NEW + (8 if i < 3 else 3))
        s.push(sc.EOS)
        x = np.asarray(s.rows, dtype=np.int16)
        verify(x, codec)
        info = report(x, pair[key])
        assert info["pitched_parts"] == info["repeats"] == 4
        assert info["lag_eight"] == 3 and info["end"] == "EOS"
    assert np.array_equal(
        codec.decode(np.asarray(original.rows)), codec.decode(np.asarray(written.rows))
    )
