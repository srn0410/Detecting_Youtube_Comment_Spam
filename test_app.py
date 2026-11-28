import pandas as pd
import pytest

import app


@pytest.fixture(scope="module")
def resources():
    return app.load_models()


def test_ut01_clean_text_url_emoji_lowercase():
    cleaned = app.clean_text("Check bit.ly/xyz 🔥🔥 free cash!!")
    assert "<URL>" in cleaned
    assert "🔥" not in cleaned
    assert cleaned == "check <URL> free cash"


def test_ut02_clean_text_hinglish_intact():
    assert app.clean_text("Bhai mast explanation op video") == "bhai mast explanation op video"


def test_ut03_validate_comment_bounds():
    ok_blank, msg_blank = app.validate_comment("   ")
    assert not ok_blank
    assert "Enter 1 to 1,000 characters" in msg_blank

    ok_long, msg_long = app.validate_comment("x" * 1001)
    assert not ok_long
    assert "Enter 1 to 1,000 characters" in msg_long

    ok_valid, msg_valid = app.validate_comment("Great video bhai!")
    assert ok_valid and msg_valid == ""


def test_ut04_validate_csv_missing_column_and_size():
    df_bad = pd.DataFrame({"author": ["a"], "comment_body": ["hello"]})
    ok, msg = app.validate_csv(df_bad, text_column="content")
    assert not ok
    assert "Required column 'content'" in msg

    _, size_msg = app.read_csv_bytes(b"a" * (5 * 1024 * 1024 + 10), "huge.csv")
    assert "5 MB" in size_msg


def test_ut05_predict_one_spam(resources):
    out = app.predict_one("Subscribe my telegram earn 5000", resources=resources)
    assert out["spam_label"] == "Spam"
    assert 0.55 <= out["spam_score"] <= 1.00
    assert out["sentiment_label"] == "Skipped (Spam)"


def test_ut06_predict_one_not_spam(resources):
    out = app.predict_one("Sir bahut accha samjhaya thank you!", resources=resources)
    assert out["spam_label"] == "Not Spam"
    assert 0.0 <= out["spam_score"] < 0.55
    assert out["sentiment_label"] == "Positive"


def test_ut07_predict_one_empty_safe(resources):
    out = app.predict_one("", resources=resources)
    assert out["spam_score"] is None
    assert "warning" in out

    out_ws = app.predict_one("   ", resources=resources)
    assert out_ws["spam_score"] is None


def test_ut08_export_csv_formula_sanitization():
    df = pd.DataFrame({
        "comment_id": ["1", "2", "3", "4"],
        "content": ["=CMD()", " +SUM(A1:A2)", "@evil()", "normal bhai video"],
    })
    exported = app.export_csv(df).decode("utf-8")
    parsed = pd.read_csv(pd.io.common.StringIO(exported))
    assert parsed.loc[0, "content"] == "'=CMD()"
    assert parsed.loc[1, "content"].startswith("'")
    assert parsed.loc[2, "content"] == "'@evil()"
    assert parsed.loc[3, "content"] == "normal bhai video"


def test_ut09_predict_sentiment_pos_neg_and_override(resources):
    cases = [
        ("Bhai mast explanation op video, DSA clear ho gaya!", "Positive"),
        ("Not bad at all", "Positive"),
        ("Ekdum bakwas aur time waste video hai, clickbait band karo", "Negative"),
        ("tumhe video banana kisne sikhaya", "Negative"),
        ("bro ruined a good topic", "Negative"),
        ("isse accha toh main hi bana leta", "Negative"),
        ("accha nahi laga", "Negative"),
    ]
    for comment, expected in cases:
        res = app.predict_sentiment(comment, resources=resources)
        assert res["sentiment_label"] == expected, f"Unexpected sentiment for {comment!r}: {res}"
        if expected == "Positive":
            assert 0.50 <= res["sentiment_score"] <= 1.0
        else:
            assert 0.0 <= res["sentiment_score"] < 0.50

    # Override lets sentiment run even when spam=True
    over = app.predict_one(
        "Amazing channel please subscribe my telegram t.me/fastcash99",
        check_sent=True,
        sentiment_override=True,
        resources=resources,
    )
    assert over["spam_label"] == "Spam"
    assert over["sentiment_label"] in ("Positive", "Negative")
    assert over["sentiment_score"] is not None


def test_ut10_baseline_and_batch_pipeline(resources):
    # Verify configured benchmarks and batch prediction helper end-to-end
    assert not resources["spam_bench"].empty
    assert not resources["sent_bench"].empty

    df_batch = pd.DataFrame({
        "content": [
            "Sir bahut accha samjhaya thank you!",
            "Subscribe my telegram t.me/fastcash99 earn 5000",
            "   ",
            "x" * 1005,
        ]
    })
    out_df, skipped = app.predict_batch(df_batch, col="content", resources=resources)
    assert skipped == 2
    assert len(out_df) == 2
    assert list(out_df["spam_label"]) == ["Not Spam", "Spam"]
