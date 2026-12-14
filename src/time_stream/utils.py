"""
Time-Stream Utility Module.

This module provides helper functions used across the time_stream package for working with temporal data.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, get_args

import polars as pl
from isoperiod import Period

from time_stream.exceptions import (
    ColumnNotFoundError,
    ColumnTypeError,
    DuplicateColumnError,
    DuplicateValueError,
    PeriodicityError,
    TimeWindowError,
    UnhandledEnumError,
)
from time_stream.types import ClosedInterval, DuplicateOption, TimeAnchor

GAP_SIZE_COLUMN = "__GAP_SIZE__"


@dataclass(frozen=True)
class TimeWindow:
    """A time-of-day window defined by a start and end time.

    Can be used to restrict which observations within a period are included. For example, to compute
    mean daily albedo from 30-minute values, you might restrict to the window 10:30-14:00.

    Midnight-wrapping windows (where ``start >= end``) are not supported.

    Attributes:
        start: The start of the time-of-day window.
        end: The end of the time-of-day window. Must be after ``start``.
        closed: Which boundary times are included. Defaults to both ends being closed (inclusive).
    """

    start: time
    end: time
    closed: ClosedInterval = "both"

    def __post_init__(self) -> None:
        """Validate the time window on construction."""
        if not isinstance(self.start, time) or not isinstance(self.end, time):
            raise TimeWindowError("'start' and 'end' must be datetime.time objects.")
        check_naive_time(self.start, "start")
        check_naive_time(self.end, "end")
        if self.start >= self.end:
            raise TimeWindowError(f"'start' ({self.start}) must be strictly before 'end' ({self.end}).")
        check_literal_value(self.closed, ClosedInterval, "closed")

    @classmethod
    def from_tuple(cls, t: tuple[time, time] | tuple[time, time, ClosedInterval]) -> "TimeWindow":
        """Construct a ``TimeWindow`` from a 2- or 3-element tuple.

        Args:
            t: ``(start, end, closed[optional])`` tuple, where:

                - ``start``: :class:`datetime.time` object for start of the window
                - ``end``: :class:`datetime.time` object for end of the window
                - ``closed``: Define which sides of the interval are closed (inclusive)
                   {'both', 'left', 'right', 'none'} (default = "both")

        Returns:
            A ``TimeWindow`` instance.

        Raises:
            TimeWindowError: If the tuple does not have 2 or 3 elements.
        """
        if len(t) == 2:
            start, end = t
            return cls(start=start, end=end)
        if len(t) == 3:
            start, end, closed = t
            return cls(start=start, end=end, closed=closed)
        raise TimeWindowError(f"Unexpected number of arguments passed as a time_window tuple: {t}")

    @property
    def duration(self) -> timedelta:
        """The duration of the time window as a timedelta.

        Returns:
            The time difference between end and start.
        """
        return datetime.combine(date.min, self.end) - datetime.combine(date.min, self.start)

    def filter_df(self, df: pl.DataFrame, time_name: str) -> pl.DataFrame:
        """Filter a DataFrame to rows whose time-of-day falls within this window.

        Args:
            df: The DataFrame to filter.
            time_name: The name of the datetime column.

        Returns:
            Filtered DataFrame containing only rows within the time window.
        """
        time_col = pl.col(time_name).dt.time()
        return df.filter(
            time_col.is_between(
                self.start,
                self.end,
                closed=self.closed,  # type: ignore[arg-type] - Polars Literal is a string
            )
        )

    def expected_count(self, periodicity: Period | None) -> int:
        """Count the number of observations expected within this window for a given periodicity.

        Adjusts the counts for the closed boundaries:
        - ``BOTH`` adds one (both boundary timestamps are included)
        - ``NONE`` subtracts one (both are excluded)
        - ``LEFT`` and ``RIGHT`` leave the count unchanged.

        Args:
            periodicity: The Period object from which the timedelta is used for the calculation, or None if irregular.

        Returns:
            The expected number of observations within the window for the given periodicity.

        Raises:
            PeriodicityError: If the periodicity is irregular, as no observations are expected.
            ValueError: If the periodicity is month-based.
        """
        if periodicity is None:
            raise PeriodicityError("Cannot compute expected count for irregular data.")
        td = periodicity.timedelta
        if td is None:
            raise ValueError("Cannot compute expected count for a month-based period (no fixed timedelta).")
        count = self.duration // td
        if self.closed == "both":
            count += 1
        elif self.closed == "none":
            count = max(0, count - 1)
        return count


def get_date_filter(
    time_name: str,
    observation_interval: datetime | tuple[datetime | None, datetime | None],
    dtype: pl.DataType,
) -> pl.Expr:
    """Get Polars expression for observation date interval filtering.

    Args:
        time_name: The name of the time column to create the filter for
        observation_interval: Tuple of (start_date, end_date) defining the time period.
        dtype: The dtype of the time column.

    Returns:
        pl.Expr: Boolean polars expression for date filtering.

    Raises:
        TypeError: If the time zone of a date in ``observation_interval`` doesn't match the time column.
    """
    if isinstance(observation_interval, datetime):
        start_date = observation_interval
        end_date = None
    else:
        start_date, end_date = observation_interval

    if start_date is not None:
        check_time_zone(start_date, dtype, "observation_interval start")
    if end_date is not None:
        check_time_zone(end_date, dtype, "observation_interval end")

    if start_date is None and end_date is None:
        return pl.lit(True).alias(time_name)

    if start_date is not None and end_date is None:
        return pl.col(time_name) >= start_date

    if start_date is None and end_date is not None:
        return pl.col(time_name) <= end_date

    return pl.col(time_name).is_between(start_date, end_date)


def truncate_to_period(date_times: pl.Series, period: Period, time_anchor: TimeAnchor | None = None) -> pl.Series:
    """Truncate a Series of date/time values to the given period.

    All the date/time values in the input series are "rounded" to the specified period, based on the time anchor
    strategy chosen.

    Args:
        date_times: A Series of date/times to be truncated.
        period: The period to which the date/times should be truncated.
        time_anchor: The time anchor to which the date/times should be truncated.

    Returns:
        A `Polars` Series with the truncated date/time values.
    """
    # Need to ensure we're dealing with datetimes rather than just "dates"
    if date_times.dtype == pl.Date:
        date_times = date_times.cast(pl.Datetime("us"))

    # 1. Remove any offset from the time series
    date_times = date_times.dt.offset_by("-" + period.pl_offset)

    # 2. Truncate the (non-offset) time series to the given resolution interval
    #    Here we need to determine where the anchor points are, and if we need to nudge the datetimes towards
    #    the anchor.
    if time_anchor == "end":
        # In this case, the anchor point is at the END of the period. Datetimes on a boundary point are within their
        #   own period, so stay as they are. All others move to the end of the period they fall in.
        truncated = date_times.dt.truncate(period.pl_interval)
        date_times = date_times.zip_with(truncated == date_times, truncated.dt.offset_by(period.pl_interval))
    else:
        # This is a "standard" case, where the anchor point is at the START of the period,
        #   so simply truncate to the start of the period
        date_times = date_times.dt.truncate(period.pl_interval)

    # 3. Re-apply the offset
    date_times = date_times.dt.offset_by(period.pl_offset)

    return date_times


def pad_time(
    df: pl.DataFrame,
    time_name: str,
    periodicity: Period | None,
    time_anchor: TimeAnchor = "start",
    start: datetime | None = None,
    end: datetime | None = None,
) -> pl.DataFrame:
    """Pad the time series in the DataFrame with missing datetime rows, filling in NULLs for missing values.

    This method ensures a complete time series by adding rows for any missing timestamps within the range of
    the original DataFrame's time column. The process:

    1. Truncates existing timestamps to align with the boundary of their periodicity interval
    2. Finds the minimum and maximum timestamps in the dataset
    3. Generates a complete series of timestamps at the correct periodicity between min and max
    4. Identifies which expected timestamps are missing from the actual data
    5. Creates a DataFrame with these missing timestamps
    6. Joins this with the original data to create a complete time series

    The resulting padded DataFrame maintains all original data and column types, with NULL values populated
    for all non-time columns in the added rows.

    Args:
        df: The DataFrame to pad.
        time_name: The name of the time column to pad.
        periodicity: The periodicity of the time series, or None if irregular.
        time_anchor: The time anchor to which the date/times conform to.
        start: The starting datetime value to pad time values from (inclusive), truncated to the periodicity. If not
            provided then the beginning of the dataframe will be used.
        end: The final datetime value to pad time values to (inclusive), truncated to the periodicity. If not provided
            then the end of the dataframe will be used.

    Returns:
        pl.DataFrame of padded data

    Raises:
        PeriodicityError: If the periodicity is irregular, as there are no time steps to pad.
        TypeError: If ``start`` or ``end`` is not a datetime, or its time zone doesn't match the time column.

    """
    if periodicity is None:
        raise PeriodicityError("Cannot pad irregular data.")
    for name, value in (("start", start), ("end", end)):
        if value is not None and not isinstance(value, datetime):
            raise TypeError(f"'{name}' must be a datetime. Got: '{type(value)}'")
    if start is not None:
        check_time_zone(start, df[time_name].dtype, "start")
    if end is not None:
        check_time_zone(end, df[time_name].dtype, "end")

    # Extract the existing datetimes, truncated to the boundary of their periodicity period
    existing_datetimes = truncate_to_period(df[time_name], periodicity, time_anchor)

    # Get the min and max datetime, truncating any given start and end to the periodicity in the same way
    min_datetime = (
        truncate_to_period(pl.Series([start]), periodicity, time_anchor)[0] if start else existing_datetimes.min()
    )
    max_datetime = (
        truncate_to_period(pl.Series([end]), periodicity, time_anchor)[0] if end else existing_datetimes.max()
    )

    if not isinstance(min_datetime, datetime) or not isinstance(max_datetime, datetime):
        raise ValueError("Cannot pad an empty time series.")

    if min_datetime > max_datetime:
        raise ValueError(f"Invalid datetime range to pad. Start: {min_datetime}. End: {max_datetime}")

    # Generate a series of the datetimes we would expect with a full time series between the start and end date.
    # This is cast to the dtype of the existing (truncated) datetimes, so that the two can be compared below.
    expected_datetimes = pl.datetime_range(
        min_datetime,
        max_datetime,
        interval=periodicity.pl_interval,
        eager=True,
    ).cast(existing_datetimes.dtype)

    # Find any missing datetimes between expected and existing. The expected datetimes are always generated as
    # datetimes, so cast them back to the dtype of the time column (which may be a Date).
    missing_datetimes = expected_datetimes.filter(~expected_datetimes.is_in(existing_datetimes.implode()))
    missing_df = pl.DataFrame({time_name: missing_datetimes.cast(df[time_name].dtype)})

    # Perform a join to create a complete time series
    padded_df = missing_df.join(df, on=time_name, how="full", coalesce=True)

    # Sort on time column
    padded_df = padded_df.sort(time_name)

    return padded_df


def check_time_zone(value: datetime, dtype: pl.DataType, name: str) -> None:
    """Check that a datetime is in the same time zone as the column it is compared with.

    Args:
        value: The datetime to check.
        dtype: The dtype of the column.
        name: The name of the parameter, used in the error message.

    Raises:
        TypeError: If the datetime's time zone is not the column's, including one having a time zone and the other not.
    """
    time_zone = dtype.time_zone if isinstance(dtype, pl.Datetime) else None
    if time_zone is None:
        if value.tzinfo is not None:
            raise TypeError(f"'{name}' has a time zone but the column does not: {value}")
        return
    if value.tzinfo is None:
        raise TypeError(f"'{name}' has no time zone but the column is in '{time_zone}': {value}")
    # UTC has several tzinfo implementations, which all name it "UTC"
    value_time_zone = "UTC" if value.tzname() == "UTC" else getattr(value.tzinfo, "key", str(value.tzinfo))
    if value_time_zone != time_zone:
        raise TypeError(f"'{name}' must be in the column's time zone '{time_zone}', got '{value_time_zone}': {value}")


def check_naive_time(value: time, name: str) -> None:
    """Check that a time of day has no time zone.

    Args:
        value: The time to check.
        name: The name of the parameter, used in the error message.

    Raises:
        TypeError: If the time has a time zone.
    """
    if value.tzinfo is not None:
        raise TypeError(f"'{name}' must not have a time zone: {value}")


def gap_size_count(df: pl.DataFrame, column: str) -> pl.DataFrame:
    """Count the gap sizes in the DataFrame column, considering groups of consecutive NULL rows.

    Args:
        df: DataFrame containing column data
        column: The column to count gaps within

    Returns:
        pl.DataFrame with gap size counts.
    """
    null_mask = pl.col(column).is_null()
    df = df.with_columns(
        [
            pl.when(null_mask)
            .then(pl.len().over((null_mask != null_mask.shift(1, fill_value=False)).cum_sum()))
            .otherwise(0)
            .alias(GAP_SIZE_COLUMN)
        ]
    )
    return df


def check_columns_in_dataframe(df: pl.DataFrame, columns: str | Iterable[str]) -> None:
    """Checks that columns exist in the dataframe.

    Args:
        df: DataFrame to check against
        columns: String or Iterable of column name(s) to check

    Raises:
        ColumnNotFoundError: If any of the columns in the list do not exist in the dataframe.
    """
    if isinstance(columns, str):
        columns = [columns]

    invalid_columns = sorted(set(columns) - set(df.columns))
    if invalid_columns:
        raise ColumnNotFoundError(f"Columns not found in dataframe: {invalid_columns}")


def check_time_column_types_match(df: pl.DataFrame, other: pl.DataFrame, time_name: str) -> None:
    """Check that the time columns of two DataFrames have the same type, so they can be joined on time.

    Args:
        df: The DataFrame being joined onto.
        other: The DataFrame being joined.
        time_name: The name of the time column in both DataFrames.

    Raises:
        ColumnTypeError: If the time column types differ.
    """
    other_dtype, dtype = other.schema[time_name], df.schema[time_name]
    if other_dtype != dtype:
        raise ColumnTypeError(
            f"The joined DataFrame's time column type '{other_dtype}' doesn't match the TimeFrame's time column type "
            f"'{dtype}'."
        )


def join_column_on_time(
    df: pl.DataFrame, other: pl.DataFrame, column: str, time_name: str, joined_column: str
) -> pl.DataFrame:
    """Join a column from another DataFrame onto a DataFrame, matching on time.

    Args:
        df: The DataFrame to join onto.
        other: The DataFrame holding the column.
        column: The name of the column in ``other``.
        time_name: The name of the time column in both DataFrames.
        joined_column: The name to give the column in ``df``.

    Returns:
        ``df`` with the joined column, null where ``other`` has no value.

    Raises:
        ColumnNotFoundError: If the column, or the time column, is missing from ``other``.
        ColumnTypeError: If the time column types differ.
        DuplicateColumnError: If ``joined_column`` is already in ``df``.
    """
    check_columns_in_dataframe(other, [time_name, column])
    check_time_column_types_match(df, other, time_name)
    if joined_column in df.columns:
        raise DuplicateColumnError(f"Cannot join column '{column}' as '{joined_column}': that column already exists.")
    other = other.select([time_name, column]).rename({column: joined_column})
    return df.join(other, on=time_name, how="left")


def check_literal_value(value: Any, literal: Any, name: str) -> None:
    """Checks that a value is one of the options allowed by a ``Literal`` type alias.

    Args:
        value: The value to check.
        literal: The ``Literal`` type alias defining the allowed values.
        name: The name of the parameter, used in the error message.

    Raises:
        ValueError: If the value is not one of the allowed options.
    """
    options = get_args(literal)
    if value not in options:
        raise ValueError(f"Invalid {name} '{value}'. Expected one of: {list(options)}")


def configure_period_object(period: str | Period | None) -> Period:
    """Configure a time-stream Period object.

    Converts strings to Period objects (if required).

    Args:
          period: The period to configure.

    Returns:
         A Period object.

    Raises:
        TypeError: If ``period`` is not a string, Period or None.
    """
    if period is None:
        # Default to a period that accepts all datetimes
        return Period.of_microseconds(1)

    if isinstance(period, Period):
        return period
    elif isinstance(period, str):
        # If it's a string, let's assume it's provided as a valid ISO duration string. And create a Period object
        return Period.of_duration(period)
    else:
        raise TypeError(f"Incorrect type for defining a Period object. Expected str | Period. Got {type(period)}")


def handle_duplicates(
    df: pl.DataFrame,
    column: str,
    on_duplicates: DuplicateOption,
) -> pl.DataFrame:
    """Handle duplicate values in a DataFrame column according to the specified option.

    Args:
        df: The Polars DataFrame to operate on.
        column: The name of the column to check for duplicates.
        on_duplicates: Strategy for handling duplicates:
            - ERROR: Raise a DuplicateValueError.
            - KEEP_FIRST: Keep the first occurrence of each duplicate.
            - KEEP_LAST: Keep the last occurrence of each duplicate.
            - MERGE: Merge duplicate rows by coalescing (taking the first non-null) values.
            - DROP: Drop all rows containing duplicates in the specified column.

    Returns:
        A new Polars DataFrame with duplicates handled according to the chosen option.

    Raises:
        DuplicateValueError: If on_duplicates is set to ERROR and duplicates exist.
    """
    if df[column].n_unique() == df.height:
        # Nothing to do!
        return df

    if on_duplicates == "error":
        raise DuplicateValueError()

    elif on_duplicates == "keep_first":
        new_df = df.unique(subset=column, keep="first")

    elif on_duplicates == "keep_last":
        new_df = df.unique(subset=column, keep="last")

    elif on_duplicates == "merge":
        merge_cols = [c for c in df.columns if c != column]
        new_df = df.group_by(column).agg([pl.col(col).drop_nulls().first().alias(col) for col in merge_cols])

    elif on_duplicates == "drop":
        new_df = df.filter(~df[column].is_duplicated())

    else:
        # Should never reach here, unless a new enum value is added in the future and logic has not been added here
        raise UnhandledEnumError(f"Unhandled duplicates option: {on_duplicates}")

    return new_df


def check_alignment(date_times: pl.Series, alignment: Period, time_anchor: TimeAnchor) -> bool:
    """Check that a Series of date/time values conforms to a given alignment period.

    Alignment defines how "precise" the datetimes are; in effect defining the set of allowed timestamps positions
    along the timeline.

    Args:
       date_times: A Series of date/times to be tested.
       alignment: The alignment period that the date/times are checked against.
       time_anchor: The time anchor to which the date/times should conform to.

    Returns:
       True if the Series conforms to the alignment period.
    """
    return date_times.equals(truncate_to_period(date_times, alignment, time_anchor))


def check_periodicity(date_times: pl.Series, periodicity: Period | None, time_anchor: TimeAnchor) -> bool:
    """Check that a Series of date/time values conforms to given periodicity.

    Periodicity defines the allowed "frequency" of the datetimes, i.e., how many datetimes
     entries are allowed within a given period of time.

    Args:
       date_times: A Series of date/times to be tested.
       periodicity: The periodicity period that the date/times are checked against, or None if irregular.
       time_anchor: The time anchor to which the date/times should conform to.

    Returns:
       True if the Series conforms to the periodicity. Always True if irregular.
    """
    if periodicity is None:
        return True
    # Check how many unique values are in the truncated times. It should equal the length of the original
    # time-series if all time values map to single periodicity
    return truncate_to_period(date_times, periodicity, time_anchor).n_unique() == date_times.len()
