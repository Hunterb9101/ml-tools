"""Digit and modulo-based feature encoding for tabular data."""

import math

import pandas as pd

from mltools.data.transformers.base import BaseTransformer


class DigitEncoder(BaseTransformer):
    """Expand numeric columns into modulo-derived digit features.

    Fits on a numeric DataFrame and records, for each column, the powers of 10
    (``10``, ``100``, ...) to emit as ``{column}_mod{divisor}`` features based
    on the column's maximum absolute magnitude and ``max_digits_per_col``.
    """

    def __init__(self, max_digits_per_col: int = 4) -> None:
        """Initialize the encoder.

        Parameters
        ----------
        max_digits_per_col : int, default=4
            Maximum number of modulo-derived features to emit per input column.

        Raises
        ------
        ValueError
            If ``max_digits_per_col`` is less than 1.
        """
        if max_digits_per_col < 1:
            msg = "max_digits_per_col must be at least 1"
            raise ValueError(msg)
        self.max_digits_per_col = max_digits_per_col
        self.columns_: list[str] | None = None
        self.digits_map: dict[str, list[int]] = {}

    def fit(self, df: pd.DataFrame) -> None:
        """Learn modulo divisors to emit for each column.

        Parameters
        ----------
        df : pd.DataFrame
            Numeric training DataFrame.

        Raises
        ------
        TypeError
            If any column in ``df`` is not numeric.
        """
        columns = list(df.columns)
        digits_map: dict[str, list[int]] = {}
        for col in columns:
            series = df[col]
            if not pd.api.types.is_numeric_dtype(series):
                msg = f"Column {col!r} must be numeric to fit DigitEncoder"
                raise TypeError(msg)
            non_null = series.dropna()
            if non_null.empty:
                digits_map[col] = []
                continue
            max_abs = float(non_null.abs().max())
            if not math.isfinite(max_abs) or max_abs < 1:
                digits_map[col] = []
                continue
            num_digits = len(str(math.floor(max_abs)))
            upper = min(num_digits, self.max_digits_per_col + 1)
            digits_map[col] = [10**power for power in range(1, upper)]

        self.columns_ = columns
        self.digits_map = digits_map

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate modulo-derived features for the fitted columns.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame containing the exact column set seen during ``fit``.

        Returns
        -------
        pd.DataFrame
            DataFrame aligned to ``df.index`` containing ``{col}_mod{divisor}``
            columns.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        ValueError
            If ``df.columns`` does not match the fitted column set.
        """
        if self.columns_ is None:
            msg = "Must fit before transforming"
            raise RuntimeError(msg)
        if set(df.columns) != set(self.columns_):
            missing = sorted(set(self.columns_) - set(df.columns))
            extra = sorted(set(df.columns) - set(self.columns_))
            msg = f"Input columns do not match fitted columns (missing={missing}, extra={extra})"
            raise ValueError(msg)

        features: dict[str, pd.Series] = {}
        for col in self.columns_:
            for divisor in self.digits_map.get(col, []):
                features[f"{col}_mod{divisor}"] = df[col] % divisor

        return pd.DataFrame(features, index=df.index)
