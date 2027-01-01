import pandas as pd
import pytest

from mltools.data.transformers import DigitEncoder


def test_digit_encoder_fit_and_transform_basic():
    df = pd.DataFrame(
        {"feature": [123, 456, 789], "small": [1, 2, 3]},
        index=[10, 20, 30],
    )
    encoder = DigitEncoder(max_digits_per_col=4)
    out = encoder.fit_transform(df)

    assert encoder.digits_map == {"feature": [10, 100], "small": []}
    assert list(out.columns) == ["feature_mod10", "feature_mod100"]
    assert list(out.index) == [10, 20, 30]
    assert out["feature_mod10"].tolist() == [3, 6, 9]
    assert out["feature_mod100"].tolist() == [23, 56, 89]


def test_digit_encoder_respects_max_digits_per_col():
    df = pd.DataFrame({"big": [123456, 654321]})
    encoder = DigitEncoder(max_digits_per_col=3)
    out = encoder.fit_transform(df)

    assert list(out.columns) == ["big_mod10", "big_mod100", "big_mod1000"]
    assert out["big_mod1000"].tolist() == [456, 321]


def test_digit_encoder_transform_before_fit_raises():
    df = pd.DataFrame({"a": [10, 20]})
    encoder = DigitEncoder()

    with pytest.raises(RuntimeError, match="Must fit before transforming"):
        encoder.transform(df)


def test_digit_encoder_validates_columns_on_transform():
    train = pd.DataFrame({"a": [10, 20], "b": [100, 200]})
    encoder = DigitEncoder()
    encoder.fit(train)

    with pytest.raises(ValueError, match="do not match fitted columns"):
        encoder.transform(pd.DataFrame({"a": [15, 25], "c": [300, 400]}))


def test_digit_encoder_rejects_non_numeric_and_invalid_max_digits():
    with pytest.raises(ValueError, match="at least 1"):
        DigitEncoder(max_digits_per_col=0)

    encoder = DigitEncoder()
    with pytest.raises(TypeError, match="must be numeric"):
        encoder.fit(pd.DataFrame({"label": ["x", "y"]}))


def test_digit_encoder_handles_missing_and_reordered_columns():
    train = pd.DataFrame({"a": [12, 345], "b": pd.Series([float("nan"), float("nan")], dtype="float64")})
    encoder = DigitEncoder()
    encoder.fit(train)

    test = pd.DataFrame({"b": [1.0, 2.0], "a": [125.0, float("nan")]}, index=["r1", "r2"])
    out = encoder.transform(test)

    assert list(out.columns) == ["a_mod10", "a_mod100"]
    assert list(out.index) == ["r1", "r2"]
    assert out.loc["r1", "a_mod10"] == 5.0
    assert out.loc["r1", "a_mod100"] == 25.0
    assert pd.isna(out.loc["r2", "a_mod10"])
