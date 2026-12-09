"""
Tests for the training mix: language shares, English replay and gender balancing.
"""
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("soundfile")

from speech.finetune_whisper import sampling_weights  # noqa: E402


def rows(groups: dict) -> "pd.DataFrame":
    """groups: {(lang, gender): number of clips}"""
    data = [{"lang": lang, "gender": g, "utt_id": f"{lang}{g}{i}"}
            for (lang, g), n in groups.items() for i in range(n)]
    return pd.DataFrame(data)


def shares(df, weights) -> dict:
    df = df.assign(w=weights)
    return df.groupby(["lang", "gender"])["w"].sum().round(4).to_dict()


UNBALANCED = {("mr", "male"): 100, ("mr", "female"): 50,
              ("hi", "male"): 40, ("hi", "female"): 60,
              ("en", "male"): 10, ("en", "female"): 10}


def test_weights_add_up_to_one():
    df = rows(UNBALANCED)
    assert sum(sampling_weights(df, ["hi", "mr"], ["en"], 0.15, True)) == pytest.approx(1.0)


def test_main_languages_share_equally_and_replay_gets_its_share():
    df = rows(UNBALANCED)
    s = shares(df, sampling_weights(df, ["hi", "mr"], ["en"], 0.15, False))
    assert s[("mr", "male")] + s[("mr", "female")] == pytest.approx(0.425)
    assert s[("hi", "male")] + s[("hi", "female")] == pytest.approx(0.425)
    assert s[("en", "male")] + s[("en", "female")] == pytest.approx(0.15)


def test_gender_balancing_gives_men_and_women_equal_shares():
    df = rows(UNBALANCED)
    s = shares(df, sampling_weights(df, ["hi", "mr"], ["en"], 0.15, True))
    # Marathi has twice as many male clips, but both genders are drawn equally often
    assert s[("mr", "male")] == pytest.approx(s[("mr", "female")]) == pytest.approx(0.2125)
    assert s[("hi", "male")] == pytest.approx(s[("hi", "female")])
    assert s[("en", "male")] == pytest.approx(0.075)


def test_without_balancing_each_clip_in_a_language_is_equally_likely():
    df = rows({("mr", "male"): 100, ("mr", "female"): 50})
    w = sampling_weights(df, ["mr"], [], 0.0, False)
    assert len(set(round(x, 12) for x in w)) == 1   # one language, no balancing: uniform


def test_rare_group_clips_are_drawn_more_often_than_common_ones():
    df = rows(UNBALANCED)
    w = pd.Series(sampling_weights(df, ["hi", "mr"], ["en"], 0.15, True), index=df.index)
    mr_female = w[(df.lang == "mr") & (df.gender == "female")].iloc[0]
    mr_male = w[(df.lang == "mr") & (df.gender == "male")].iloc[0]
    assert mr_female == pytest.approx(2 * mr_male)   # 50 vs 100 clips -> twice the weight each
