"""
Core TimeFrame Data Model.

This module defines the :class:`TimeFrame` class, the central abstraction of the time_stream package.
A :class:`TimeFrame` wraps a Polars DataFrame and adds functionality for handling temporal data, quality flags,
metadata, and derived operations.

Main responsibilities
---------------------
1. **Time management**:

   - Validates that the time column exists and has a temporal dtype.
   - Enforces resolution and periodicity of the time series.
   - Uses time anchoring to define the period over which values are valid.
   - Detects duplicates and resolves them according to a strategy.
   - Prevents mutation of time values between operations.

2. **Metadata management**:

   - TimeFrame-level metadata (`.metadata`).
   - Per-column metadata (`.column_metadata`) that stays in sync with the DataFrame.

3. **Flag management**:

   - Register reusable flag systems.
   - Initialise flag columns linked to data columns.
   - Add/remove flags with Polars expressions.
   - Filter TimeFrame based on flag values

4. **Data operations**:

   - Aggregation: run aggregation pipelines with support for missing-data criteria and time anchoring.
   - Quality control: apply quality control routines to detect anomalies or enforce validation rules.
   - Infilling: apply infill methods to fill missing values according to defined strategies.
   - Column selection: return reduced :class:`TimeFrame` with metadata and flags synced consistently.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, time
from typing import TYPE_CHECKING, Any, Sequence, Type, get_args, overload

import polars as pl
from isoperiod import Period

from time_stream.aggregation import (
    AggregationCtx,
    AggregationFunction,
    RollingAggregationPipeline,
    StandardAggregationPipeline,
    TimeOfYearAggregationPipeline,
)
from time_stream.exceptions import (
    AggregationPeriodError,
    ColumnNotFoundError,
    ColumnTypeError,
    DuplicateColumnError,
    MetadataError,
    PeriodicityError,
)
from time_stream.flags.flag_manager import (
    CategoricalSingleFlagColumn,
    FlagColumn,
    FlagManager,
    FlagSystemType,
)
from time_stream.flags.flag_system import FlagSystemBase
from time_stream.formatting import timeframe_repr
from time_stream.infill import InfillMethod
from time_stream.metadata import ColumnMetadataDict
from time_stream.qc import QCCheck
from time_stream.time_manager import TimeManager
from time_stream.types import (
    ClosedInterval,
    DuplicateOption,
    FlagSystemLiteral,
    Irregular,
    LeapDayOption,
    MissingCriteria,
    PlotStyle,
    RollingAlignment,
    TimeAnchor,
    ValidationErrorOptions,
)
from time_stream.utils import TimeWindow, check_columns_in_dataframe, configure_period_object, pad_time

if TYPE_CHECKING:
    from matplotlib.figure import Figure


class TimeFrame:
    """A class representing a time series data model, with data held in a Polars DataFrame.

    Args:
        df: The :class:`polars.DataFrame` containing the time-series data.
        time_name: The name of the time column in ``df``. It must be a ``Date`` or ``Datetime`` column, either
            without a time zone or in UTC.
        resolution: Sampling interval for the timeseries; the unit of time step allowable between consecutive data
            points. Accepts an :class:`isoperiod.Period` or ISO-8601 duration string (e.g. ``"PT15M"``, ``"P1D"``,
            ``"P1Y"``).
            If ``None``, defaults to microsecond step (PT0.000001S) (effectively allows any set of datetime values).
        offset: Offset applied from the natural boundary of ``resolution`` to position the datetime values along the
            timeline. For example, you may have daily data (``resolution="P1D"``), but all the values are measured
            at 9:00am, an offset of 9 hours (``"+T9H"``) from the natural boundary of midnight 00:00.
            Accepts an offset string, following the principles of ISO-8601 but replacing the "P" with a "+"
            (e.g. ``"+T9H"``, `"+9MT9H"`). If ``None``, no offset is applied.
        periodicity: Defines the allowed "frequency" of datetimes in your timeseries, i.e., how many datetime
            entries are allowed within a given period of time. For example, you may have an annual maximum
            timeseries, where the individual data points are considered to be at daily resolution
            (``resolution="P1D"``), but are limited to only one data point per year (``periodicity="P1Y"``).
            Accepts an :class:`isoperiod.Period` or ISO-8601 duration string (e.g. ``"PT15M"``, ``"P1D"``, ``"P1Y"``)
            with an optional offset syntax (e.g. ``"P1D+T9H"``, ``"P1Y+9MT9H"``), or ``"irregular"`` for data with no
            expected spacing, such as ad-hoc measurements. If ``None``, it defaults to the period defined by
            ``resolution + offset``, or to ``"irregular"`` if ``resolution`` is also ``None``.
        time_anchor: Defines the window of time over which a given timestamp refers to. In the descriptions below,
            "t" is the time value, "r" stands for a single unit of the resolution of the data:

            - ``POINT``: The time stamp is anchored for the instant of time "t".
              A value at "t" is considered valid only for the instant of time "t".
            - ``START``: The time stamp is anchored starting at "t". A value at "t" is considered valid
              starting at "t" (inclusive) and ending at "t+r" (exclusive).
            - ``END``: The time stamp is anchored ending at "t". A value at "t" is considered valid
              starting at "t-r" (exclusive) and ending at "t" (inclusive)
        on_duplicates: What to do if duplicate rows are found in the data:

            - ``ERROR`` (default): Raise error
            - ``KEEP_FIRST``: Keep the first row of any duplicate groups.
            - ``KEEP_LAST``: Keep the last row of any duplicate groups.
            - ``DROP``: Drop all duplicate rows.
            - ``MERGE``: Merge duplicate rows using coalesce (the first non-null value for each column takes precedence)
        on_misaligned_rows: What to do if misaligned rows are found in the data:

            - ``ERROR`` (default): Raise error
            - ``RESOLVE``: Remove any misaligned rows

    Examples:
        >>> from datetime import datetime
        >>> import polars as pl
        >>> from time_stream import TimeFrame

        A simple daily timeseries - ``resolution`` is stated, ``alignment`` and ``periodicity`` follow from it:

        >>> df = pl.DataFrame({"time": [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)]})
        >>> tf = TimeFrame(df, "time", resolution="P1D")
        >>> print(f"resolution={tf.resolution} alignment={tf.alignment} periodicity={tf.periodicity}")
        resolution=P1D alignment=P1D periodicity=P1D

        An ``offset`` shifts the grid - here readings land at 09:00 each day:

        >>> df = pl.DataFrame(
        ...     {"time": [datetime(2024, 1, 1, 9), datetime(2024, 1, 2, 9), datetime(2024, 1, 3, 9)]}
        ... )
        >>> tf = TimeFrame(df, "time", resolution="P1D", offset="+T9H")
        >>> print(f"resolution={tf.resolution} alignment={tf.alignment} periodicity={tf.periodicity}")
        resolution=P1D alignment=P1D+T9H periodicity=P1D+T9H

        A ``periodicity`` says the daily grid holds at most one value per water year (09:00 on 1 October):

        >>> df = pl.DataFrame(
        ...     {"time": [datetime(2022, 10, 1, 9), datetime(2023, 10, 1, 9), datetime(2024, 10, 1, 9)]}
        ... )
        >>> tf = TimeFrame(df, "time", resolution="P1D", offset="+T9H", periodicity="P1Y+9MT9H")
        >>> print(f"resolution={tf.resolution} alignment={tf.alignment} periodicity={tf.periodicity}")
        resolution=P1D alignment=P1D+T9H periodicity=P1Y+9MT9H

        An ``"irregular"`` periodicity is for ad-hoc measurements, here recorded to the minute:

        >>> df = pl.DataFrame(
        ...     {"time": [datetime(2024, 1, 3, 10, 15), datetime(2024, 2, 19, 14, 2), datetime(2024, 2, 20, 9, 41)]}
        ... )
        >>> tf = TimeFrame(df, "time", resolution="PT1M", periodicity="irregular")
        >>> print(f"resolution={tf.resolution} periodicity={tf.periodicity} is_irregular={tf.is_irregular}")
        resolution=PT1M periodicity=None is_irregular=True
    """

    _df: pl.DataFrame
    _time_manager: TimeManager
    _flag_manager: FlagManager
    _metadata: dict[str, Any]
    _column_metadata: ColumnMetadataDict

    def __init__(
        self,
        df: pl.DataFrame,
        time_name: str,
        resolution: Period | str | None = None,
        offset: str | None = None,
        periodicity: Period | Irregular | str | None = None,
        time_anchor: TimeAnchor = "start",
        on_duplicates: DuplicateOption = "error",
        on_misaligned_rows: ValidationErrorOptions = "error",
    ) -> None:
        self._time_manager = TimeManager(
            time_name=time_name,
            resolution=resolution,
            offset=offset,
            periodicity=periodicity,
            on_duplicates=on_duplicates,
            on_misaligned_rows=on_misaligned_rows,
            time_anchor=time_anchor,
        )

        self._df = self._time_manager.prepare(df)

        self._metadata = {}
        self._column_metadata = ColumnMetadataDict(lambda: self.df.columns)
        self._flag_manager = FlagManager()

    def copy(self, share_df: bool = True) -> TimeFrame:
        """Return a shallow copy of this ``TimeFrame``, either sharing or cloning the underlying DataFrame.

        This TimeFrame is already valid, so the copy is built without re-running time validation.

        Args:
            share_df: If True, the copy references the same DataFrame object. If False, a cloned DataFrame is used.

        Returns:
            A copy of this TimeFrame
        """
        out = object.__new__(TimeFrame)
        out._df = self.df if share_df else self.df.clone()
        out._time_manager = self._time_manager

        out._metadata = deepcopy(self._metadata)
        out._column_metadata = ColumnMetadataDict(lambda: out.df.columns)
        out._column_metadata.update(self._column_metadata)

        out._flag_manager = self._flag_manager.copy()

        return out

    def with_df(self, new_df: pl.DataFrame) -> TimeFrame:
        """Return a new TimeFrame with a new DataFrame, checking the integrity of the time values hasn't
        been compromised between the old and new TimeFrame.

        Args:
            new_df: The new Polars DataFrame to set as the new time series data.
        """
        old_df = self._df.clone()
        new_df = new_df.sort(self.time_name)
        self._time_manager.check_integrity(old_df, new_df)
        tf = self.copy()
        tf._df = new_df
        tf._column_metadata.sync()
        return tf

    def with_metadata(self, metadata: dict[str, Any]) -> TimeFrame:
        """Return a new TimeFrame with TimeFrame-level metadata.

        Args:
            metadata: Mapping of arbitrary keys/values describing the time series as a whole.

        Returns:
            A new TimeFrame with timeFrame-level metadata has set to the provided metadata.
        """
        tf = self.copy()
        tf.metadata = metadata
        return tf

    def with_column_metadata(self, metadata: dict[str, dict[str, Any]]) -> TimeFrame:
        """Return a new TimeFrame with column-level metadata.

        Args:
            metadata: Mapping of column names to a dict of arbitrary keys/values describing the column.

        Returns:
            A new TimeFrame with column-level metadata has set to the provided metadata.
        """
        tf = self.copy()
        tf.column_metadata.update(metadata)
        tf._column_metadata.sync()
        return tf

    def with_periodicity(self, periodicity: Irregular | str | Period) -> TimeFrame:
        """Return a new TimeFrame, with a new periodicity registered.

        Args:
            periodicity: The new periodicity, or ``"irregular"``.

        Returns:
            A new TimeFrame with a new periodicity set.
        """
        tf = self.copy()
        tf._time_manager = tf._time_manager.with_periodicity(periodicity)
        tf._time_manager.validate(tf.df)
        return tf

    @property
    def metadata(self) -> dict[str, Any]:
        """TimeFrame-level metadata."""
        return self._metadata

    @metadata.setter
    def metadata(self, value: dict[str, Any] | None) -> None:
        """Set the TimeFrame-level metadata.

        This method checks type of object being set to ensure we continue to work with expected dicts. A deep copy
        is stored, so later changes to ``value`` don't affect the TimeFrame.

        Args:
            value: The new metadata to set.
        """
        if value is None:
            self._metadata = {}
        elif isinstance(value, dict):
            self._metadata = deepcopy(value)
        else:
            raise MetadataError(f"TimeFrame-level metadata must be a dict object. Got: '{type(value)}'")

    @metadata.deleter
    def metadata(self) -> None:
        """Clear TimeFrame-level metadata."""
        self._metadata.clear()

    @property
    def column_metadata(self) -> dict[str, dict[str, Any]]:
        """Per-column metadata."""
        return self._column_metadata

    @column_metadata.setter
    def column_metadata(self, value: dict[str, dict[str, Any]] | None) -> None:
        """Set the column-level metadata.

        This method checks type of object being set to ensure we continue to work with expected dicts.

        Args:
            value: The new metadata to set.
        """
        if value is None:
            # Reset all the columns metadata to empty dicts
            self._column_metadata = ColumnMetadataDict(lambda: self.df.columns)

        elif isinstance(value, dict):
            self.column_metadata.update(value)

        else:
            raise MetadataError(f"Column-level metadata must be a dict object. Got: '{type(value)}'")

    @column_metadata.deleter
    def column_metadata(self) -> None:
        """Clear all per-column metadata."""
        self._column_metadata.clear()

    @property
    def time_name(self) -> str:
        """The name of the primary datetime column in the underlying TimeFrame DataFrame."""
        return self._time_manager.time_name

    @property
    def resolution(self) -> Period:
        """The resolution of the timeseries data within the TimeFrame"""
        return self._time_manager.resolution

    @property
    def offset(self) -> str | None:
        """The offset of the time steps within the TimeFrame"""
        return self._time_manager.offset

    @property
    def alignment(self) -> Period:
        """The alignment of the time steps within the TimeFrame"""
        return self._time_manager.alignment

    @property
    def periodicity(self) -> Period | None:
        """The periodicity of the timeseries data within the TimeFrame, or None if it is irregular"""
        return self._time_manager.periodicity

    @property
    def is_irregular(self) -> bool:
        """Whether the TimeFrame is irregular, i.e. has no periodicity"""
        return self._time_manager.is_irregular

    @property
    def time_anchor(self) -> TimeAnchor:
        """The time anchor of the timeseries data within the TimeFrame"""
        return self._time_manager.time_anchor

    @property
    def df(self) -> pl.DataFrame:
        """The underlying ``Polars`` DataFrame containing the timeseries data."""
        return self._df

    @property
    def columns(self) -> list[str]:
        """All column labels of the DataFrame within the TimeFrame."""
        return [c for c in self.df.columns if c != self.time_name]

    @property
    def flag_columns(self) -> list[str]:
        """Only the labels for any flag columns within the TimeFrame."""
        return list(self._flag_manager.flag_columns.keys())

    @property
    def flag_systems(self) -> dict[str, type[FlagSystemBase]]:
        """The registered flag systems of this TimeFrame."""
        return self._flag_manager.flag_systems

    @property
    def data_columns(self) -> list[str]:
        """Only the labels for the data columns within the TimeFrame."""
        return [c for c in self.columns if c not in self.flag_columns]

    def sort_time(self) -> TimeFrame:
        """Return a new TimeFrame with the DataFrame sorted by the time column.

        Returns:
            A new TimeFrame sorted by time.
        """
        tf = self.copy()
        tf._df = self.df.sort(self.time_name)
        return tf

    def pad(self, start: datetime | None = None, end: datetime | None = None) -> TimeFrame:
        """Pad the time series with missing datetime rows, filling in NULLs for missing values.

        Args:
            start: The starting datetime value to pad time values from (inclusive). If not on the periodicity, the
                time step containing it is used. If not provided then the beginning of the dataframe will be used.
            end: The final datetime value to pad time values to (inclusive). If not on the periodicity, the time step
                containing it is used. If not provided then the end of the dataframe will be used.

        Returns:
            Padded TimeFrame

        Raises:
            PeriodicityError: If the TimeFrame is irregular, as it has no time steps to pad.
            TypeError: If ``start`` or ``end`` is not a datetime, or its time zone doesn't match the time column.
        """
        padded_df = pad_time(
            df=self.df,
            time_name=self.time_name,
            periodicity=self.periodicity,
            time_anchor=self.time_anchor,
            start=start,
            end=end,
        )

        # Padding gives null in every column - even flag columns. Init default flag column values on those padded rows
        padded_rows = ~pl.col(self.time_name).is_in(self.df[self.time_name].implode())
        for flag_column in self._flag_manager.flag_columns.values():
            padded_df = flag_column.fill_empty(padded_df, padded_rows)

        tf = self.copy()
        tf._df = padded_df
        return tf.sort_time()

    def with_flag_system(
        self, name: str, flag_system: FlagSystemType = None, flag_type: FlagSystemLiteral = "bitwise"
    ) -> TimeFrame:
        """Return a new TimeFrame, with a flag system registered.

        Args:
            name: Short name for the flag system.
            flag_system: The flag system definition. Accepted types are ``None`` (default bitwise
                system with a single ``FLAGGED`` flag at value 1), ``dict[str, int]`` (bitwise or
                categorical depending on ``flag_type`` - bitwise values must be powers of two),
                ``dict[str, str]`` (always categorical; ``flag_type`` is ignored), or ``list[str]``
                (flag names are sorted; bitwise assigns powers of two, categorical uses each name
                as both key and value - an empty list produces the default ``FLAGGED`` flag).
            flag_type: Whether to create a ``"bitwise"`` or ``"categorical"`` flag system. Only
                relevant when ``flag_system`` is a ``dict[str, int]`` or ``list[str]``.

        Returns:
            A new TimeFrame with the flag system registered.
        """
        tf = self.copy()
        tf._flag_manager.register_flag_system(name, flag_system, flag_type)
        return tf

    def get_flag_system(self, name: str) -> type[FlagSystemBase]:
        """Return a registered flag system.

        Args:
            name: The registered flag system name.

        Returns:
            The ``BitwiseFlag`` or ``CategoricalFlag`` enum class that defines the flag system.
        """
        return self._flag_manager.get_flag_system(name)

    def with_flag_column(
        self,
        column_name: str,
        flag_system_name: str,
        data: int | str | Sequence[int | str] | None = None,
    ) -> TimeFrame:
        """Return a new TimeFrame with a column registered as a flag column.

        If the column doesn't exist, it is created from ``data``, or from the flag system's empty value if ``data`` is
        not given.

        If the column exists, its values are kept, unless ``data`` is given, which replaces them.

        Args:
            column_name: Name of the flag column.
            flag_system_name: The name of the registered flag system.
            data: Value(s) to populate the column with. Can be a scalar or list-like.

        Returns:
            A new TimeFrame with the flag column registered.

        Raises:
            ColumnTypeError: If ``column_name`` is the time column.
            FlagSystemError: If ``column_name`` is already registered as a flag column.
            BitwiseFlagUnknownError: If the column contains values with bits not in the bitwise flag system.
            CategoricalFlagUnknownError: If the column contains values not in the categorical flag system.
        """
        if column_name == self.time_name:
            raise ColumnTypeError(f"The time column '{column_name}' cannot be a flag column.")
        flag_system = self.get_flag_system(flag_system_name)

        new_df = self.df
        if data is not None or column_name not in new_df.columns:
            col_dtype = flag_system.column_dtype()
            # A scalar or missing value is broadcast with pl.lit; otherwise it's a sequence so cast to a Series
            if isinstance(data, (int, str)) or data is None:
                col_data = pl.lit(flag_system.empty_value() if data is None else data, dtype=col_dtype)
            else:
                col_data = pl.Series(data, dtype=col_dtype)
            new_df = new_df.with_columns(col_data.alias(column_name))

        flag_system.validate_column(new_df[column_name])
        tf = self.copy()
        tf._df = new_df
        tf._flag_manager.register_flag_column(column_name, flag_system_name)
        tf._column_metadata.sync()
        return tf

    def get_flag_column(self, flag_column_name: str) -> FlagColumn:
        """Look up a registered flag column by name.

        Args:
            flag_column_name: Flag column name.

        Returns:
            The corresponding ``BitwiseFlagColumn`` or ``CategoricalFlagColumn`` object.
        """
        return self._flag_manager.get_flag_column(flag_column_name)

    def add_flag(
        self,
        flag_column_name: str,
        flag_value: int | str,
        expr: pl.Expr | pl.Series = pl.lit(True),
        overwrite: bool = True,
    ) -> TimeFrame:
        """Return a new TimeFrame with a flag value added to a flag column, where expression is True.

        For bitwise flag columns, applies the flag via bitwise OR. ``overwrite`` is not
        applicable for bitwise columns.

        For categorical flag columns in scalar mode, sets the column value. When
        ``overwrite`` is ``False``, only rows whose current value is null are updated.

        For categorical flag columns in list mode, appends the value to the list.
        ``overwrite`` is not applicable in list mode.

        Args:
            flag_column_name: The name of the flag column.
            flag_value: The flag value to add.
            expr: Polars expression for which rows to add flag to.
            overwrite: Categorical scalar mode only. If ``True`` (default), replaces any
                existing value. If ``False``, only updates rows whose current value is null.

        Returns:
            A new TimeFrame with the flag added.
        """
        flag_column = self.get_flag_column(flag_column_name)
        tf = self.copy()
        if isinstance(flag_column, CategoricalSingleFlagColumn):
            tf._df = flag_column.add_flag(self.df, flag_value, expr, overwrite)
        else:
            tf._df = flag_column.add_flag(self.df, flag_value, expr)
        return tf

    def remove_flag(
        self, flag_column_name: str, flag_value: int | str, expr: pl.Expr | pl.Series = pl.lit(True)
    ) -> TimeFrame:
        """Return a new TimeFrame with a flag value removed from a flag column, where expression is True.

        For bitwise flag columns, clears the flag bit via bitwise AND NOT.

        For categorical flag columns in scalar mode, sets the column value to null.

        For categorical flag columns in list mode, removes all occurrences of the value from the list.

        Args:
            flag_column_name: The name of the flag column.
            flag_value: The flag value to remove.
            expr: Polars expression for which rows to remove the flag from.

        Returns:
            A new TimeFrame with the flag removed.
        """
        flag_column = self.get_flag_column(flag_column_name)
        tf = self.copy()
        tf._df = flag_column.remove_flag(self.df, flag_value, expr)
        return tf

    def decode_flag_column(self, flag_column_name: str) -> TimeFrame:
        """Decode a flag column from raw values to human-readable flag names.

        For ``BitwiseFlagColumn``: replaces the integer column with a ``List(String)`` column
        of active flag names, sorted by ascending bit value. A value of 0 produces an empty list.

        For ``CategoricalFlagColumn`` in scalar mode: replaces each raw value with its flag name
        (e.g. ``123 -> "good"``), producing a ``Utf8`` column.

        For ``CategoricalFlagColumn`` in list mode: replaces each value in the list with its flag
        name, producing a ``List(Utf8)`` column.

        The column remains registered as a flag column. ``add_flag`` and ``remove_flag`` continue
        to work transparently on the decoded column.

        Args:
            flag_column_name: Name of the registered flag column to decode.

        Returns:
            A new TimeFrame with the flag column replaced by its decoded form.

        Raises:
            ColumnNotFoundError: If flag_column_name is not a registered flag column.
            ColumnTypeError: If the flag column is already in decoded form.
        """
        flag_column = self.get_flag_column(flag_column_name)
        if flag_column.is_decoded:
            raise ColumnTypeError(f"Flag column '{flag_column_name}' is already in decoded form.")
        tf = self.with_df(flag_column.decode(self.df))
        tf._flag_manager.flag_columns[flag_column_name].is_decoded = True
        return tf

    def encode_flag_column(self, flag_column_name: str) -> TimeFrame:
        """Encode a decoded flag column back to raw values.

        For ``BitwiseFlagColumn``: replaces the ``List(String)`` column back to a bitwise integer
        column. Each flag name in the list contributes its bit value; an empty list produces 0.

        For ``CategoricalFlagColumn`` in scalar mode: replaces each flag name with its original
        value (e.g. ``"good" -> 123``).

        For ``CategoricalFlagColumn`` in list mode: replaces each flag name in the list with its
        original value.

        Args:
            flag_column_name: Name of the registered decoded flag column to encode.

        Returns:
            A new TimeFrame with the flag column replaced by its encoded form.

        Raises:
            ColumnNotFoundError: If flag_column_name is not a registered flag column.
            ColumnTypeError: If the flag column is not in decoded form.
            BitwiseFlagUnknownError: If a bitwise column contains any flag name not in the flag system.
            CategoricalFlagUnknownError: If a categorical column contains any flag name not in the flag system.
        """
        flag_column = self.get_flag_column(flag_column_name)
        if not flag_column.is_decoded:
            raise ColumnTypeError(f"Flag column '{flag_column_name}' is not in decoded form.")
        tf = self.with_df(flag_column.encode(self.df))
        tf._flag_manager.flag_columns[flag_column_name].is_decoded = False
        return tf

    def filter_by_flag(
        self,
        flag_column_name: str,
        flag: int | str | list[int | str],
        include: bool = True,
    ) -> TimeFrame:
        """Return a new TimeFrame filtered to rows that have (or lack) specific flags set.

        For bitwise flag columns, a row matches if any of the given flags are set (bitwise OR check).
        For categorical flag columns, a row matches if its value (or any list element in list mode) is any of the given
        flag values.

        Args:
            flag_column_name: The name of the registered flag column to filter on.
            flag: One or more flag names or values to filter against.
            include: Whether to keep only rows that have the flag(s) (``True``) or keep only rows that do not have
                        the flag(s) (``False``)

        Returns:
            A new TimeFrame containing only the rows that satisfy the filter condition.
        """
        flags = flag if isinstance(flag, list) else [flag]
        flag_column = self.get_flag_column(flag_column_name)
        expr = flag_column.filter_expr(flags)
        if not include:
            # Fill null ensures that rows that don't have any flag values (null) are kept
            expr = ~expr.fill_null(False)
        tf = self.copy()
        tf._df = self.df.filter(expr)
        tf._column_metadata.sync()
        return tf

    def aggregate(
        self,
        aggregation_period: Period | str,
        aggregation_function: str | Type[AggregationFunction] | AggregationFunction,
        columns: str | list[str] | None = None,
        missing_criteria: tuple[MissingCriteria, float | int] | None = None,
        aggregation_time_anchor: TimeAnchor | None = None,
        time_window: tuple[time, time] | tuple[time, time, ClosedInterval] | TimeWindow | None = None,
        **kwargs,
    ) -> TimeFrame:
        """Apply an aggregation function to a column in this TimeFrame, check the aggregation satisfies user
        requirements and return a new derived TimeFrame containing the aggregated data.

        Args:
            aggregation_period: The period over which to aggregate the data
            aggregation_function: The aggregation function to apply
            columns: The column(s) containing the data to be aggregated. If omitted, will use all data columns.
            missing_criteria: How the aggregation handles missing data
            aggregation_time_anchor: The time anchor for the aggregation result.
            time_window: Optional restriction of which time-of-day observations are included in each
                aggregation period. Only supported when the aggregation period is daily or longer and the data
                periodicity is sub-daily or irregular.

                Accepts a :class:`TimeWindow` instance, or a ``(start, end, closed[optional])`` tuple, where:

                - ``start``: :class:`datetime.time` object for start of the window
                - ``end``: :class:`datetime.time` object for end of the window
                - ``closed``: Define which sides of the interval are closed (inclusive)
                  {'both', 'left', 'right', 'none'} (default = "both")
            **kwargs: Parameters specific to the aggregation function.

        Returns:
            A TimeFrame containing the aggregated data. Aggregating an irregular TimeFrame gives a regular one at the
            aggregation period, with a null expected count.

        Raises:
            AggregationPeriodError: If ``aggregation_period`` is ``"irregular"``.
        """
        if isinstance(aggregation_period, str) and aggregation_period.lower() in get_args(Irregular):
            raise AggregationPeriodError("Cannot aggregate to an irregular period. Give a Period or ISO-8601 duration.")

        # Normalise time_window tuple to a TimeWindow instance
        normalised_time_window = TimeWindow.from_tuple(time_window) if isinstance(time_window, tuple) else time_window

        agg_func = AggregationFunction.get(aggregation_function, **kwargs)
        aggregation_period = configure_period_object(aggregation_period)
        aggregation_time_anchor = aggregation_time_anchor if aggregation_time_anchor is not None else self.time_anchor

        if not columns:
            columns = self.data_columns

        ctx = AggregationCtx(
            df=self.df,
            time_name=self.time_name,
            time_anchor=self.time_anchor,
            periodicity=self.periodicity,
            aggregation_period=aggregation_period,
        )

        agg_df = StandardAggregationPipeline(
            agg_func,
            ctx,
            aggregation_period,
            columns,
            missing_criteria=missing_criteria,
            aggregation_time_anchor=aggregation_time_anchor,
            time_window=normalised_time_window,
        ).execute()

        # The resulting resolution and offset needs to be extracted from the aggregation period
        new_resolution = aggregation_period.without_offset()
        new_offset = aggregation_period.offset

        tf = TimeFrame(
            df=agg_df,
            time_name=self.time_name,
            resolution=new_resolution,
            offset=new_offset,
            periodicity=aggregation_period,
            time_anchor=aggregation_time_anchor,
        )
        tf.metadata = self.metadata
        return tf

    def rolling_aggregate(
        self,
        window_size: Period | str,
        aggregation_function: str | Type[AggregationFunction] | AggregationFunction,
        columns: str | list[str] | None = None,
        missing_criteria: tuple[MissingCriteria, float | int] | None = None,
        alignment: RollingAlignment = "trailing",
        **kwargs,
    ) -> TimeFrame:
        """Apply a rolling aggregation function to this TimeFrame and return a new TimeFrame with the same
        temporal structure.

        Unlike :meth:`aggregate`, which reduces the resolution of the data, rolling aggregation preserves the
        original timestamps: each row in the output corresponds to a row in the input, with the aggregation
        computed over a sliding window of the specified size.

        Args:
            window_size: The size of the rolling window.
            aggregation_function: The aggregation function to apply.
            columns: The column(s) containing the data to be aggregated. If omitted, will use all data columns.
            missing_criteria: How the aggregation handles missing data. When the actual number of values in
                a window is below the threshold the result is flagged as invalid via a ``valid_<column>`` column.
            alignment: Where the window is positioned relative to each timestamp:

                - ``TRAILING`` (default): window looks backward - ``(t - window_size, t]``.
                  Edge effects appear at the start of the series.
                - ``LEADING``: window looks forward - ``[t, t + window_size)``.
                  Edge effects appear at the end of the series.
                - ``CENTER``: window is centered - ``[t - window_size/2, t + window_size/2]``.
                  Edge effects appear at both ends. For regular data, the window must span an odd number of time
                  steps. Not supported for calendar-based window sizes.

                Accepts ``'trailing'``, ``'leading'``, or ``'center'``.
            **kwargs: Parameters specific to the aggregation function.

        Returns:
            A TimeFrame with the same resolution, periodicity, and time anchor as this TimeFrame,
            containing the rolling aggregation results. An irregular TimeFrame stays irregular.
        """
        agg_func = AggregationFunction.get(aggregation_function, **kwargs)
        window_size = configure_period_object(window_size)

        if not columns:
            columns = self.data_columns

        ctx = AggregationCtx(
            df=self.df,
            time_name=self.time_name,
            time_anchor=self.time_anchor,
            periodicity=self.periodicity,
            aggregation_period=window_size,
        )

        agg_df = RollingAggregationPipeline(
            agg_func,
            ctx,
            window_size,
            columns,
            missing_criteria=missing_criteria,
            alignment=alignment,
        ).execute()

        tf = TimeFrame(
            df=agg_df,
            time_name=self.time_name,
            resolution=self.resolution,
            offset=self.offset,
            periodicity="irregular" if self.periodicity is None else self.periodicity,
            time_anchor=self.time_anchor,
        )
        tf.metadata = self.metadata
        return tf

    def time_of_year_aggregate(
        self,
        aggregation_function: str | Type[AggregationFunction] | AggregationFunction,
        columns: str | list[str] | None = None,
        missing_criteria: tuple[MissingCriteria, float | int] | None = None,
        aggregation_period: Period | str | None = None,
        reference_interval: tuple[datetime | None, datetime | None] | None = None,
        leap_day: LeapDayOption = "separate",
        **kwargs,
    ) -> TimeFrame:
        """Aggregate each "time of year" across years.

        Values are grouped by the month, day and time of day of their aggregation period, e.g. for daily data, every
        1 January, 2 January, 3 January, etc. is aggregated together. The result for each time of year is given on
        every row with that time of year, beside the original values, so the TimeFrame keeps its rows and temporal
        properties.

        Args:
            aggregation_function: The aggregation function to apply. Functions that need whole aggregation periods
                (``mean_sum``, ``nth``) are not supported.
            columns: The column(s) to aggregate. If omitted, will use all data columns, including the results of any
                earlier call, so pass this when chaining.
            missing_criteria: How much data each time of year needs, as in :meth:`aggregate`. The expected count is
                the number of time steps the time of year covers across the reference interval, so e.g.
                ``("percent", 80)`` needs values for 80% of them.
            aggregation_period: The period each time of year covers. If omitted, the periodicity of the TimeFrame. A
                coarser period groups more values together, e.g. ``"P1D"`` for 15-minute data aggregates each day of
                the year. Must fit evenly into a year, ignoring any offset, and be a whole number of time steps.
            reference_interval: ``(start, end)`` (inclusive) of the data to aggregate. ``None`` for either uses the
                start or end of the data. The results are given on every row, including those outside the interval.
            leap_day: How 29 February is handled:

                - ``separate`` (default): its own time of year, from leap years only.
                - ``merge``: aggregated with 28 February, and given its result.
                - ``drop``: left out of the aggregation, giving nulls on 29 February.
            **kwargs: Parameters specific to the aggregation function.

        Returns:
            The TimeFrame with the aggregation results added, named as in :meth:`aggregate`: the results,
            ``count_<column>`` (values found), ``expected_count_<time>`` (time steps covered) and ``valid_<column>``
            (whether ``missing_criteria`` is met). Calls can be chained to add more results, passing ``columns`` to
            each; the ``count_``, ``expected_count_`` and ``valid_`` columns then describe the last call.

        Raises:
            AggregationPeriodError: If the aggregation period does not fit evenly into a year or isn't a whole number
                of time steps.
            DuplicateColumnError: If a result is already a column, e.g. from applying the same function before.
        """
        agg_func = AggregationFunction.get(aggregation_function, **kwargs)

        if not columns:
            columns = self.data_columns
        columns = [columns] if isinstance(columns, str) else list(columns)

        if aggregation_period is None:
            aggregation_period = self.periodicity

        ctx = AggregationCtx(
            df=self.df,
            time_name=self.time_name,
            time_anchor=self.time_anchor,
            periodicity=self.periodicity,
        )

        df = TimeOfYearAggregationPipeline(
            agg_func,
            ctx,
            configure_period_object(aggregation_period),
            columns,
            missing_criteria=missing_criteria,
            reference_interval=reference_interval,
            leap_day=leap_day,
        ).execute()

        return self.with_df(df)

    # @overload lets type checkers know the return type depends on whether flag_params is provided.
    # Without overloads, callers always get TimeFrame | Series, making e.g. .df access after qc_check a type error.
    @overload
    def qc_check(
        self,
        check: str | Type[QCCheck] | QCCheck,
        column_name: str,
        observation_interval: tuple[datetime, datetime | None] | None = ...,
        flag_params: None = ...,
        **kwargs,
    ) -> pl.Series: ...

    @overload
    def qc_check(
        self,
        check: str | Type[QCCheck] | QCCheck,
        column_name: str,
        observation_interval: tuple[datetime, datetime | None] | None = ...,
        *,
        flag_params: tuple[str, str | int],
        **kwargs,
    ) -> "TimeFrame": ...

    def qc_check(
        self,
        check: str | Type[QCCheck] | QCCheck,
        column_name: str,
        observation_interval: tuple[datetime, datetime | None] | None = None,
        flag_params: tuple[str, str | int] | None = None,
        **kwargs,
    ) -> "TimeFrame | pl.Series":
        """Apply a quality control check to the TimeFrame.

        Args:
            check: The QC check to apply.
            column_name: The column to perform the check on.
            observation_interval: Optional time interval to limit the check to. Datetimes must match the time column:
                without a time zone if it has none, or in UTC if it is in UTC.
            flag_params: Tuple of (flag column name [str], flag value [str | int].
                            If provided, add given flag value to the flag column where the QC check returns ``True``.
                            If not provided, the result of the QC check is returned as a boolean series.
            **kwargs: Parameters specific to the check type.

        Returns:
            Result of the QC check, either as a boolean Series or added to the TimeFrame dataframe
        """
        # Get the QC check instance and run the apply method
        check_instance = QCCheck.get(check, **kwargs)
        qc_result = check_instance.apply(self.df, self.time_name, column_name, observation_interval)

        if not flag_params:
            # Return the boolean series, if requested
            return qc_result
        else:
            # Otherwise, return a new TimeFrame with the QC result flagged
            flag_column_name, flag_value = flag_params
            return self.add_flag(flag_column_name, flag_value, qc_result)

    def infill(
        self,
        infill_method: str | Type[InfillMethod] | InfillMethod,
        column_name: str,
        max_gap_size: int | None = None,
        observation_interval: tuple[datetime, datetime | None] | None = None,
        flag_params: tuple[str, str | int] | None = None,
        infill_mask: pl.DataFrame | None = None,
        **kwargs,
    ) -> TimeFrame:
        """Apply an infilling method to a column in the TimeFrame to fill in missing data.

        Args:
            infill_method: The method to use for infilling
            column_name: The column to infill
            max_gap_size: The maximum size of consecutive null gaps that should be filled. Any gap larger than this
                          will not be infilled and will remain as null.
            observation_interval: Optional time interval to limit the check to. Datetimes must match the time column:
                without a time zone if it has none, or in UTC if it is in UTC.
            flag_params: Tuple of (flag column name [str], flag value [str | int].
                            If provided, add given flag value to the flag column on rows that were infilled.
                            If not provided, no flags added.
            infill_mask: Optional DataFrame of the time column and one Boolean column, True where infilling is
                allowed. Its times must match this TimeFrame's resolution, offset and periodicity. Time steps that
                are null or missing from it are not filled. ``max_gap_size`` still measures the whole gap, not just
                the part the mask allows.
            **kwargs: Parameters specific to the infill method.

        Returns:
            A TimeFrame containing the infilled data. Missing time steps are padded in, so the result can contain
            more rows than this TimeFrame. Values added by padding are null in all other columns.

        Raises:
            PeriodicityError: If the TimeFrame is irregular, as it has no time steps to define a gap, or the
                ``infill_mask`` times do not conform to its periodicity.
            ResolutionError: If the ``infill_mask`` times are not aligned to the resolution and offset.
            DuplicateTimeError: If the ``infill_mask`` has duplicate times.
        """
        if self.periodicity is None:
            raise PeriodicityError("Cannot infill irregular data, as it has no expected time steps to define a gap.")

        if infill_mask is not None:
            # Run through a TimeFrame init to validate the infill mask has the same time properties as this TimeFrame
            infill_mask = TimeFrame(
                infill_mask,
                self.time_name,
                resolution=self.resolution,
                offset=self.offset,
                periodicity=self.periodicity,
                time_anchor=self.time_anchor,
            ).df

        # Infilling fills in missing time steps, so work from a padded TimeFrame
        tf_padded = self if self.df.is_empty() else self.pad()

        # Get the infill method instance and run the apply method
        infill_instance = InfillMethod.get(infill_method, **kwargs)
        infill_result = infill_instance.apply(
            tf_padded.df,
            self.time_name,
            self.periodicity,
            column_name,
            observation_interval,
            max_gap_size,
            infill_mask,
        )

        # Update the dataframe with the infilled data
        tf_result = tf_padded.with_df(infill_result)

        if flag_params:
            # Add flag where we have infilled data
            flag_column_name, flag_value = flag_params

            before = tf_padded.df[column_name]
            after = tf_result.df[column_name]

            before_is_null = before.is_null() | before.is_nan()
            after_is_null = after.is_null() | after.is_nan()

            mask = before_is_null.ne(after_is_null)
            tf_result = tf_result.add_flag(flag_column_name, flag_value, mask)

        return tf_result

    def select(
        self,
        column_names: str | list[str],
    ) -> TimeFrame:
        """Return a new TimeFrame instance to include only the specified columns.

        This:
          - carries over TimeFrame-level metadata,
          - prunes column-level metadata to the kept columns,
          - rebuilds the flag manager to include only kept flag columns.

        Flag columns are not automatically included; name them explicitly if you want them retained.

        Args:
            column_names:  Column name(s) to retain in the updated TimeFrame.

        Returns:
             New TimeFrame instance with only selected columns.
        """
        if not column_names:
            raise ColumnNotFoundError("No columns specified.")

        # Work on a copy, so that the caller's list is left as it is
        columns = [column_names] if isinstance(column_names, str) else list(column_names)
        check_columns_in_dataframe(self.df, columns)

        # Include primary time column (if not already included)
        if self.time_name not in columns:
            columns.insert(0, self.time_name)

        # Build new frame
        new_df = self.df.select(columns)

        # New TimeFrame
        tf = self.with_df(new_df)

        # Prune column level metadata to kept columns
        kept_metadata = {col: self.column_metadata[col] for col in columns}
        tf.column_metadata.clear()
        tf.column_metadata.update(kept_metadata)

        # Keep the flag systems, but only the flag columns that survived
        tf._flag_manager = self._flag_manager.copy(columns=columns)
        tf._column_metadata.sync()
        return tf

    def plot(
        self,
        columns: str | Sequence[str | Sequence[str]] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        *,
        subplots: bool = False,
        plot_style: PlotStyle | dict[str, PlotStyle] | None = None,
        envelope: bool | str | Sequence[str] = False,
        envelope_colors: tuple[Any, Any] | None = None,
        long_term_mean: bool | str | Sequence[str] = False,
        reference_interval: tuple[datetime | None, datetime | None] | None = None,
        flags: str | Sequence[str] | dict[str, Sequence[int | str]] | None = None,
        flag_colors: dict[str, Any] | None = None,
        show_missing: bool = False,
        title: str | None = None,
        log_y: bool = False,
        ylim: tuple[float | None, float | None] | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        """Plot the data in this TimeFrame with matplotlib.

        Labels, units, colours and styles can be read from the column metadata keys ``label``, ``units``, ``color`` and
        ``plot_style``, and the title from the TimeFrame metadata key ``title``. Arguments take precedence.

        Args:
            columns: Column(s) to plot, sharing one panel. A list of lists gives one panel per inner list. If omitted,
                all numeric data columns are plotted.
            start: Start of the time window to plot (inclusive). If omitted, the start of the data.
            end: End of the time window to plot (inclusive). If omitted, the end of the data.
            subplots: Whether to give every column its own panel.
            plot_style: How to draw values, for every column or as a mapping of column to style:

                - ``"step"``: flat across the period each value is valid for (default for ``start``/``end`` anchors).
                - ``"line"``: a line joining the values (default for the ``point`` anchor).
                - ``"bar"``: a bar across the period each value is valid for.
                - ``"scatter"``: a marker at each value (default when the periodicity is coarser than the resolution).
            envelope: Column(s) to draw the envelope of (``True`` for all): the maximum and minimum for each time of
                year, from :meth:`time_of_year_aggregate`, with the area above the maximum shaded blue and below the
                minimum red.
            envelope_colors: ``(above, below)`` fill colours for the area above the maximum and below the minimum,
                as any matplotlib colours. Defaults to blue above and red below, which suits river flow (wetter or
                drier than ever seen); swap them for data such as temperature.
            long_term_mean: Column(s) to draw the mean for each time of year of (``True`` for all), as a dashed line.
            reference_interval: ``(start, end)`` (inclusive) of the data the envelope and long-term mean are calculated
                from. ``None`` for either uses all data in the TimeFrame - not just the window being plotted.
            flags: Flag column(s) to show in a strip below the plot, with every value coloured by its most severe flag.
                A mapping of flag column to flags shows only those flags, ordered from the least to the most severe;
                otherwise the flag system's order is used. A flag column's ``label`` metadata, if set, names its row.
            flag_colors: Colours for flags in the strip, as a mapping of flag name to any matplotlib colour, e.g.
                ``{"SUSPECT": "tab:orange", "MISSING": "tab:red"}``. Flags not given keep a grey scale that darkens
                with severity.
            show_missing: Whether to shade the background where values are missing.
            title: Title at the top left. If omitted, the ``title`` TimeFrame metadata.
            log_y: Whether to use a logarithmic y axis.
            ylim: ``(bottom, top)`` limits for the y axis of every panel. ``None`` for either is automatic.
            figsize: ``(width, height)`` of the figure in inches.

        Returns:
            The matplotlib figure.
        """
        try:
            from time_stream.plotting import plot_timeframe  # noqa: PLC0415
        except ModuleNotFoundError as err:
            if err.name != "matplotlib":
                raise
            raise ImportError('Plotting requires matplotlib: pip install "ukceh-time-stream[plot]"') from err

        return plot_timeframe(
            self,
            columns,
            start,
            end,
            subplots=subplots,
            plot_style=plot_style,
            envelope=envelope,
            envelope_colors=envelope_colors,
            long_term_mean=long_term_mean,
            reference_interval=reference_interval,
            flags=flags,
            flag_colors=flag_colors,
            show_missing=show_missing,
            title=title,
            log_y=log_y,
            ylim=ylim,
            figsize=figsize,
        )

    def rename_time_column(self, new_time_name: str) -> TimeFrame:
        """Return a new TimeFrame with the time column renamed

        Args:
            new_time_name: name of new time column

        Returns:
            TimeFrame: A new copy of the TimeFrame instance with the time name updated to the new time name.
        """
        if new_time_name == "":
            raise ValueError("new_time_name cannot be empty string")

        if new_time_name == self.time_name:
            return self.copy()

        if new_time_name in self.data_columns:
            raise DuplicateColumnError(
                f"new_time_name {new_time_name} is already assigned to a data column name, "
                "new_time_name must not be the same as any data column names."
            )

        tf = self.copy()
        tf._df = tf._df.rename({self.time_name: new_time_name})
        tf._time_manager = tf._time_manager.with_time_name(new_time_name)
        tf._column_metadata.sync()

        return tf

    def __getitem__(self, key: str | list[str]) -> TimeFrame:
        """Access columns using indexing syntax.

        Args:
            key: Column name(s) to access

        Returns:
            A new TimeFrame instance with the specified column(s) selected.

        Notes:
            This is equivalent to ``tf.select([...])``.
        """
        if isinstance(key, str):
            key = [key]
        return self.select(key)

    def __str__(self) -> str:
        """Return the string representation of the TimeFrame dataframe."""
        return timeframe_repr(self)

    def __repr__(self) -> str:
        """Returns the representation of the TimeFrame"""
        return timeframe_repr(self)

    def __copy__(self) -> TimeFrame:
        return self.copy(share_df=True)

    def __deepcopy__(self, memo: dict) -> TimeFrame:
        return self.copy(share_df=False)

    def __eq__(self, other: object) -> bool:
        """Check if two TimeFrame instances are equal.

        Args:
            other: The object to compare.

        Returns:
            bool: True if the TimeFrame instances are equal, False otherwise.
        """
        if not isinstance(other, TimeFrame):
            return False

        return (
            self.df.equals(other.df)
            and self.time_name == other.time_name
            and self.resolution == other.resolution
            and self.periodicity == other.periodicity
            and self.time_anchor == other.time_anchor
            and self._flag_manager == other._flag_manager
            and self.metadata == other.metadata
            and self.column_metadata == other.column_metadata
        )

    # Make class instances unhashable
    __hash__ = None  # type: ignore[assignment]
