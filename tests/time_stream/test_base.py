import re
from datetime import date, datetime, timedelta
from typing import Any, Callable
from unittest.mock import patch

import polars as pl
import pytest
from isoperiod import Period
from polars.testing import assert_frame_equal, assert_frame_not_equal, assert_series_equal

from time_stream.aggregation import Percentile
from time_stream.base import TimeFrame
from time_stream.exceptions import (
    BitwiseFlagUnknownError,
    CategoricalFlagUnknownError,
    ColumnNotFoundError,
    ColumnTypeError,
    DuplicateColumnError,
    DuplicateTimeError,
    FlagSystemError,
    FlagSystemNotFoundError,
    MetadataError,
    NullTimeValueError,
    PeriodicityError,
    ResolutionError,
    TimeMutatedError,
)
from time_stream.flags.flag_manager import BitwiseFlagColumn
from time_stream.flags.flag_system import FlagSystemBase
from time_stream.time_manager import TimeManager
from time_stream.types import FlagSystemLiteral, TimeAnchor

# Ad-hoc measurements, recorded to the minute
IRREGULAR_DF = pl.DataFrame(
    {
        "time": [datetime(2024, 1, 3, 10, 15), datetime(2024, 2, 19, 14, 2), datetime(2024, 2, 20, 9, 41)],
        "value": [1.0, 2.0, 3.0],
    }
)


class TestTimeFrameConstruction:
    @pytest.mark.parametrize(
        "times,kwargs",
        [
            ([datetime(2024, 1, 1), None], {}),
            (pl.Series([None, None], dtype=pl.Datetime), {}),
            (pl.Series([None, None], dtype=pl.Datetime), {"on_duplicates": "keep_first"}),
            ([datetime(2024, 1, 1), None], {"on_misaligned_rows": "resolve"}),
        ],
        ids=["one null", "repeated nulls", "repeated nulls with on_duplicates", "null with on_misaligned_rows"],
    )
    def test_null_time_values_raise(self, times: list | pl.Series, kwargs: dict) -> None:
        """Test that null values in the time column are rejected, whatever the other options are"""
        df = pl.DataFrame({"time": times, "value": [1, 2]})

        with pytest.raises(NullTimeValueError, match="contains .* null value"):
            TimeFrame(df, time_name="time", resolution=Period.of_days(1), **kwargs)

    def test_null_values_in_data_column_allowed(self) -> None:
        """Test that null values outside the time column are fine"""
        df = pl.DataFrame({"time": [datetime(2024, 1, 1), datetime(2024, 1, 2)], "value": [1.0, None]})

        tf = TimeFrame(df, time_name="time", resolution=Period.of_days(1))

        assert tf.df.height == 2


class TestIrregularConstruction:
    @pytest.mark.parametrize(
        "kwargs,expected_resolution,expected_periodicity",
        [
            ({}, Period.of_microseconds(1), None),
            ({"periodicity": "irregular"}, Period.of_microseconds(1), None),
            ({"resolution": "PT1M", "periodicity": "irregular"}, Period.of_minutes(1), None),
            ({"resolution": "PT1M", "periodicity": "IRREGULAR"}, Period.of_minutes(1), None),
            ({"resolution": "PT1M"}, Period.of_minutes(1), Period.of_minutes(1)),
            ({"periodicity": "P1D"}, Period.of_microseconds(1), Period.of_days(1)),
        ],
        ids=[
            "defaults",
            "irregular, no resolution",
            "irregular with resolution",
            "irregular upper case",
            "resolution only",
            "periodicity only",
        ],
    )
    def test_periodicity(self, kwargs: dict, expected_resolution: Period, expected_periodicity: Period | None) -> None:
        """Test the resolution and periodicity given by each combination of the two"""
        tf = TimeFrame(IRREGULAR_DF, "time", **kwargs)

        assert tf.resolution == expected_resolution
        assert tf.periodicity == expected_periodicity
        assert tf.is_irregular == (expected_periodicity is None)

    def test_misaligned_rows_raise(self) -> None:
        """Test that an irregular TimeFrame must still align to its resolution"""
        with pytest.raises(ResolutionError):
            TimeFrame(IRREGULAR_DF, "time", resolution="PT1H", periodicity="irregular")

    def test_offset_allowed(self) -> None:
        """Test that an irregular TimeFrame can have an offset"""
        df = pl.DataFrame({"time": [datetime(2024, 1, 3, 9), datetime(2024, 2, 19, 9)], "value": [1.0, 2.0]})
        tf = TimeFrame(df, "time", resolution="P1D", offset="+T9H", periodicity="irregular")

        assert tf.alignment == Period.of_days(1).with_hour_offset(9)
        assert tf.is_irregular

    def test_duplicates_still_handled(self) -> None:
        """Test that duplicate times in an irregular TimeFrame are handled by on_duplicates"""
        df = pl.concat([IRREGULAR_DF, IRREGULAR_DF.head(1)])

        with pytest.raises(DuplicateTimeError):
            TimeFrame(df, "time", periodicity="irregular")

        tf = TimeFrame(df, "time", periodicity="irregular", on_duplicates="keep_first")
        assert_frame_equal(tf.df, IRREGULAR_DF)


class TestIrregularPadInfill:
    @pytest.mark.parametrize(
        "call,expected_error",
        [
            (lambda tf: tf.pad(), "Cannot pad irregular data."),
            (lambda tf: tf.infill("linear", "value"), "Cannot infill irregular data"),
        ],
        ids=["pad", "infill"],
    )
    def test_raises(self, call: Callable[[TimeFrame], TimeFrame], expected_error: str) -> None:
        """Test that pad and infill raise on an irregular TimeFrame, as it has no expected time steps"""
        tf = TimeFrame(IRREGULAR_DF, "time", resolution="PT1M", periodicity="irregular")

        with pytest.raises(PeriodicityError, match=re.escape(expected_error)):
            call(tf)


class TestSortTime:
    def test_sort_random_dates(self) -> None:
        """Test that random dates are sorted appropriately"""
        times = [date(1990, 1, 1), date(2019, 5, 8), date(1967, 12, 25), date(2059, 8, 12)]
        expected = pl.Series("time", [date(1967, 12, 25), date(1990, 1, 1), date(2019, 5, 8), date(2059, 8, 12)])

        tf = TimeFrame(pl.DataFrame({"time": times}), time_name="time")
        tf = tf.sort_time()
        assert_series_equal(tf.df["time"], expected)

    def test_sort_sorted_dates(self) -> None:
        """Test that already sorted dates are maintained"""
        times = [date(1967, 12, 25), date(1990, 1, 1), date(2019, 5, 8), date(2059, 8, 12)]
        expected = pl.Series("time", times)

        tf = TimeFrame(pl.DataFrame({"time": times}), time_name="time")
        tf = tf.sort_time()
        assert_series_equal(tf.df["time"], expected)

    def test_sort_times(self) -> None:
        """Test that times are sorted appropriately"""
        times = [
            datetime(2024, 1, 1, 12, 59),
            datetime(2024, 1, 1, 12, 55),
            datetime(2024, 1, 1, 12, 18),
            datetime(2024, 1, 1, 1, 5),
        ]

        expected = pl.Series(
            "time",
            [
                datetime(2024, 1, 1, 1, 5),
                datetime(2024, 1, 1, 12, 18),
                datetime(2024, 1, 1, 12, 55),
                datetime(2024, 1, 1, 12, 59),
            ],
        )
        tf = TimeFrame(pl.DataFrame({"time": times}), time_name="time")
        tf = tf.sort_time()
        assert_series_equal(tf.df["time"], expected)

    def test_returns_new_timeframe(self) -> None:
        """Test that a new TimeFrame is returned and the original is unchanged."""
        tf = TimeFrame(pl.DataFrame({"time": [date(1990, 1, 1), date(2019, 5, 8)]}), time_name="time")
        original = tf.copy(share_df=False)
        result = tf.sort_time()
        assert result is not tf
        assert tf == original


class TestSelectColumns:
    times = [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)]
    df = pl.DataFrame({"time": times, "col1": [1, 2, 3], "col2": [4, 5, 6], "col3": [7, 8, 9]})
    metadata = {
        "col1": {"key1": "1", "key2": "10", "key3": "100"},
        "col2": {"key1": "2", "key2": "20", "key3": "200"},
        "col3": {"key1": "3", "key2": "30", "key3": "300"},
    }

    @pytest.mark.parametrize("col", ["col1", ["col1"]], ids=["as str", "as list"])
    def test_select_single_column(self, col: str | list) -> None:
        """Test selecting a single of column."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)
        expected = TimeFrame(self.df.select(["time", "col1"]), time_name="time").with_column_metadata(
            {"col1": self.metadata["col1"]}
        )
        result = tf.select(col)
        assert result == expected

    def test_select_multiple_columns(self) -> None:
        """Test selecting multiple columns."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)
        expected = TimeFrame(self.df.select(["time", "col1", "col2"]), time_name="time").with_column_metadata(
            {"col1": self.metadata["col1"], "col2": self.metadata["col2"]}
        )

        result = tf.select(["col1", "col2"])
        assert result == expected

    def test_select_no_columns_raises_error(self) -> None:
        """Test selecting no columns raises error."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)

        expected_error = "No columns specified"

        with pytest.raises(ColumnNotFoundError, match=expected_error):
            tf.select([])

    def test_select_nonexistent_column(self) -> None:
        """Test selecting a column that does not exist raises error."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)

        expected_error = "Columns not found in dataframe: ['nonexistent_column']"
        with pytest.raises(ColumnNotFoundError, match=re.escape(expected_error)):
            tf.select(["nonexistent_column"])

    def test_select_existing_and_nonexistent_column(self) -> None:
        """Test selecting a column that does not exist, alongside existing columns, still raises error"""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)

        expected_error = "Columns not found in dataframe: ['nonexistent_column']"

        with pytest.raises(ColumnNotFoundError, match=re.escape(expected_error)):
            tf.select(["col1", "col2", "nonexistent_column"])

    def test_select_column_doesnt_mutate_original_tf(self) -> None:
        """When selecting a column, the original tf should be unchanged"""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)
        original_df = tf.df

        expected = TimeFrame(self.df.select(["time", "col1"]), time_name="time").with_column_metadata(
            {"col1": self.metadata["col1"]}
        )

        col1_tf = tf.select(["col1"])
        assert col1_tf == expected
        assert_frame_equal(tf.df, original_df)

        expected = TimeFrame(self.df.select(["time", "col2"]), time_name="time").with_column_metadata(
            {"col2": self.metadata["col2"]}
        )

        col2_tf = tf.select(["col2"])
        assert col2_tf == expected
        assert_frame_equal(tf.df, original_df)

    def test_select_does_not_mutate_input_list(self) -> None:
        """When selecting columns, the list of column names passed in should be unchanged"""
        tf = TimeFrame(self.df, time_name="time")
        columns = ["col1", "col2"]

        tf.select(columns)

        assert columns == ["col1", "col2"]

    def test_select_column_does_not_auto_include_flags(self) -> None:
        """Flag columns are not automatically included when selecting a data column."""
        tf = TimeFrame(self.df, time_name="time").with_flag_system("system", {"A": 1, "B": 2, "C": 4})
        tf = tf.with_flag_column("flag_col", "system")

        result = tf.select(["col1"])
        assert "flag_col" not in result.df.columns
        assert "flag_col" not in result.flag_columns

    def test_select_column_with_explicit_flag_column(self) -> None:
        """Flag columns are preserved when explicitly included in select."""
        tf = TimeFrame(self.df, time_name="time").with_flag_system("system", {"A": 1, "B": 2, "C": 4})
        tf = tf.with_flag_column("flag_col", "system")

        result = tf.select(["col1", "flag_col"])
        assert "flag_col" in result.df.columns
        assert "flag_col" in result.flag_columns

    def test_select_keeps_decoded_flag_column_decoded(self) -> None:
        """A decoded flag column is still decoded after selecting, so flags can still be added to it"""
        tf = TimeFrame(self.df, time_name="time").with_flag_system("system", {"A": 1, "B": 2, "C": 4})
        tf = tf.with_flag_column("flag_col", "system")
        decoded = tf.decode_flag_column("flag_col")

        result = decoded.select(["col1", "flag_col"])

        assert result.get_flag_column("flag_col").is_decoded
        result = result.add_flag("flag_col", "A")
        expected = pl.Series("flag_col", [["A"], ["A"], ["A"]], dtype=pl.List(pl.String))
        assert_series_equal(result.df["flag_col"], expected)


class TestGetItem:
    df = pl.DataFrame(
        {
            "time": [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)],
            "col1": [1, 2, 3],
            "col2": [4, 5, 6],
            "col3": [7, 8, 9],
        }
    )
    metadata = {
        "col1": {"key1": "1", "key2": "10", "key3": "100"},
        "col2": {"key1": "2", "key2": "20", "key3": "200"},
        "col3": {"key1": "3", "key2": "30", "key3": "300"},
    }

    def test_access_time_column(self) -> None:
        """Test accessing the time column."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)
        result = tf["time"]
        expected = TimeFrame(self.df[["time"]], time_name="time")
        assert result == expected

    def test_access_data_column(self) -> None:
        """Test accessing a data column."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)
        result = tf["col1"]
        expected = TimeFrame(self.df.select(["time", "col1"]), time_name="time").with_column_metadata(
            {"col1": self.metadata["col1"]}
        )
        assert result == expected

    def test_access_multiple_data_columns(self) -> None:
        """Test accessing multiple data columns."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)
        result = tf[["col1", "col2"]]

        expected = TimeFrame(
            self.df.select(["time", "col1", "col2"]),
            time_name="time",
        ).with_column_metadata({"col1": self.metadata["col1"], "col2": self.metadata["col2"]})

        assert result == expected

    def test_non_existent_column(self) -> None:
        """Test accessing non-existent data column raises error."""
        tf = TimeFrame(self.df, time_name="time").with_column_metadata(self.metadata)

        expected_error = "Columns not found in dataframe: ['col0']"
        with pytest.raises(ColumnNotFoundError, match=re.escape(expected_error)):
            tf["col0"]  # noqa - expected "no effect" warning


class TestColumnMetadata:
    df = pl.DataFrame(
        {
            "time": [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)],
            "col1": [1, 2, 3],
            "col2": [4, 5, 6],
            "col3": [7, 8, 9],
        }
    )
    metadata = {
        "col1": {"key1": "1", "key2": "10", "key3": "100", "key4": "1000"},
        "col2": {"key1": "2", "key2": "20", "key3": "200"},
    }
    tf = TimeFrame(df, time_name="time").with_column_metadata(metadata)

    def test_all_columns_have_metadata(self) -> None:
        """Test on the init that all columns get initialised with an empty dict if no metadata provided"""
        assert set(self.df.columns) == set(self.tf.column_metadata.keys())
        assert self.tf.column_metadata["col1"] == {"key1": "1", "key2": "10", "key3": "100", "key4": "1000"}
        assert self.tf.column_metadata["col2"] == {"key1": "2", "key2": "20", "key3": "200"}
        assert self.tf.column_metadata["col3"] == {}

    def test_retrieve_metadata_for_single_column(self) -> None:
        """Test retrieving metadata for a single column."""
        expected = {"key1": "1", "key2": "10", "key3": "100", "key4": "1000"}
        result = self.tf.column_metadata["col1"]
        assert result == expected

    def test_retrieve_metadata_for_specific_key(self) -> None:
        """Test retrieving a specific metadata key."""
        expected = "1"
        result = self.tf.column_metadata["col1"]["key1"]
        assert result == expected

    def test_retrieve_metadata_for_nonexistent_column(self) -> None:
        """Test that a KeyError is raised when requesting a non-existent column."""
        with pytest.raises(KeyError):
            _ = self.tf.column_metadata["nonexistent_column"]

    def test_retrieve_metadata_for_nonexistent_key_single_column_strict(self) -> None:
        """Test that error raised when requesting a non-existent metadata key for an existing single column"""
        with pytest.raises(KeyError):
            _ = self.tf.column_metadata["col1"]["nonexistent_key"]

    def test_set_non_dict_raises_error(self) -> None:
        """Test that error raised when setting a non-dict object as the metadata for a column"""
        with pytest.raises(MetadataError):
            _ = self.tf.column_metadata["col1"] = 123  # type: ignore[assignment]  # noqa - expecting typehint error

    def test_set_column_metadata(self) -> None:
        """Test that we can set the column metadata object directly. Existing metadata should be maintained"""
        column_metadata = {"col1": {"key": "value"}}
        self.tf.column_metadata = column_metadata
        column_metadata["col2"] = {"key1": "2", "key2": "20", "key3": "200"}
        column_metadata["col3"] = {}
        column_metadata["time"] = {}
        assert self.tf.column_metadata == column_metadata

    def test_set_column_metadata_column_error(self) -> None:
        """Test that directly setting column metadata with incorrect format raises error."""
        column_metadata = {"missing_col": {"key": "value"}}
        with pytest.raises(KeyError):
            self.tf.column_metadata = column_metadata

    def test_set_column_metadata_none(self) -> None:
        """Test that none resets column metadata to empty dicts for each column"""
        self.tf.column_metadata = None
        column_metadata = {"col1": {}, "col2": {}, "col3": {}, "time": {}}
        assert self.tf.column_metadata == column_metadata

    @pytest.mark.parametrize("metadata", [1234, "network: FDRI", ["a", "b", "c"]], ids=["int", "str", "list"])
    def test_set_column_metadata_not_dict_error(self, metadata: Any) -> None:
        """Test that trying to set the column metadata object to not a dict raises error"""
        with pytest.raises(MetadataError):
            self.tf.column_metadata = metadata

    @pytest.mark.parametrize("metadata", [1234, "network: FDRI", ["a", "b", "c"]], ids=["int", "str", "list"])
    def test_set_nested_column_metadata_not_dict_error(self, metadata: Any) -> None:
        """Test that trying to set the inner column metadata object to not a dict raises error"""
        with pytest.raises(MetadataError):
            self.tf.column_metadata = {"col1": metadata}

    def test_clear_column_metadata(self) -> None:
        """Test that removing the column_metadata object sets it back to an empty dicts for each column"""
        del self.tf.column_metadata
        column_metadata = {"col1": {}, "col2": {}, "col3": {}, "time": {}}

        assert self.tf.column_metadata == column_metadata

    @pytest.mark.parametrize(
        "method", ["with_column_metadata", "setter", "setitem"], ids=["with_column_metadata", "setter", "setitem"]
    )
    def test_column_metadata_is_copied(self, method: str) -> None:
        """Test that changing the dict after setting it doesn't change the TimeFrame column metadata"""
        metadata = {"col1": {"units": "mm", "info": {"source": "gauge"}}}
        tf = TimeFrame(self.df, time_name="time")
        if method == "with_column_metadata":
            tf = tf.with_column_metadata(metadata)
        elif method == "setter":
            tf.column_metadata = metadata
        else:
            tf.column_metadata["col1"] = metadata["col1"]

        metadata["col1"]["units"] = "m"
        metadata["col1"]["info"]["source"] = "radar"

        assert tf.column_metadata["col1"] == {"units": "mm", "info": {"source": "gauge"}}


class TestMetadata:
    df = pl.DataFrame(
        {
            "time": [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)],
            "col1": [1, 2, 3],
            "col2": [4, 5, 6],
            "col3": [7, 8, 9],
        }
    )
    metadata = {"site_id": 1234, "network": "FDRI", "some_info": {1: "a", 2: "b", 3: "c"}}
    tf = TimeFrame(df, time_name="time").with_metadata(metadata)

    def test_retrieve_all_metadata(self) -> None:
        """Test retrieving all metadata"""
        result = self.tf.metadata
        assert result == self.metadata

    @pytest.mark.parametrize(
        "key,expected",
        [
            ("site_id", 1234),
            ("network", "FDRI"),
            ("some_info", {1: "a", 2: "b", 3: "c"}),
        ],
        ids=["int", "str", "dict"],
    )
    def test_retrieve_metadata_for_specific_key(self, key: str, expected: Any) -> None:
        """Test retrieving a specific metadata key."""
        result = self.tf.metadata[key]
        assert result == expected

    def test_retrieve_metadata_for_nonexistent_key_raises_error(self) -> None:
        """Test that an error is raised for a non-existent key."""
        with pytest.raises(KeyError):
            self.tf.metadata["nonexistent_key"]  # noqa - expected "no effect" warning

    def test_set_metadata(self) -> None:
        """Test that we can set the metadata object directly"""
        metadata = {"key": "value"}
        self.tf.metadata = metadata

        assert self.tf.metadata == metadata

    def test_set_metadata_none(self) -> None:
        """Test that none sets to empty dict"""
        self.tf.metadata = None
        assert self.tf.metadata == {}

    @pytest.mark.parametrize("metadata", [1234, "network: FDRI", ["a", "b", "c"]], ids=["int", "str", "list"])
    def test_set_metadata_not_dict_error(self, metadata: Any) -> None:
        """Test that trying to set the metadata object to not a dict raises error"""
        with pytest.raises(MetadataError):
            self.tf.metadata = metadata

    def test_clear_metadata(self) -> None:
        """Test that removing the metadata object sets it back to an empty dict"""
        del self.tf.metadata
        assert self.tf.metadata == {}

    @pytest.mark.parametrize("use_setter", [False, True], ids=["with_metadata", "setter"])
    def test_metadata_is_copied(self, use_setter: bool) -> None:
        """Test that changing the dict after setting it doesn't change the TimeFrame metadata"""
        metadata = {"site": "A", "info": {"network": "FDRI"}}
        tf = TimeFrame(self.df, time_name="time")
        if use_setter:
            tf.metadata = metadata
        else:
            tf = tf.with_metadata(metadata)

        metadata["site"] = "B"
        metadata["info"]["network"] = "other"

        assert tf.metadata == {"site": "A", "info": {"network": "FDRI"}}


class TestWithFlagColumn:
    @staticmethod
    def setup_tf() -> tuple[TimeFrame, type[FlagSystemBase]]:
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3)],
                "value": [10, 20, 30],
                "existing_flags": [0, 1, 2],
            }
        )
        tf = TimeFrame(df=df, time_name="time")
        tf = tf.with_flag_system("quality_control", {"OUT_OF_RANGE": 1, "SPIKE": 2, "LOW_BATTERY": 4})
        flag_system = tf.get_flag_system("quality_control")

        return tf, flag_system

    def test_new_column_registered(self) -> None:
        """Test initialising a flag column with a valid flag system."""
        tf, flag_system = self.setup_tf()

        # Shouldn't have any flag columns to start with
        assert tf._flag_manager._flag_columns == {}

        tf = tf.with_flag_column("flag_column", "quality_control")
        assert tf._flag_manager._flag_columns == {"flag_column": BitwiseFlagColumn("flag_column", flag_system)}  # type: ignore[arg-type]

        assert "flag_column" in tf.flag_columns

    def test_new_column_adds_to_metadata(self) -> None:
        """Test that a new flag column gets added to the column metadata dict."""
        tf, flag_system = self.setup_tf()
        tf = tf.with_flag_column("flag_column", "quality_control")
        expected = {"time": {}, "value": {}, "existing_flags": {}, "flag_column": {}}
        assert tf.column_metadata == expected

    def test_new_column_with_single_value(self) -> None:
        """Test initialising a flag column with a valid flag system and a non-default single value"""
        tf, flag_system = self.setup_tf()

        # Shouldn't have any flag columns to start with
        assert tf._flag_manager._flag_columns == {}

        tf = tf.with_flag_column("flag_column", "quality_control", 1)
        expected_values = pl.Series("flag_column", [1, 1, 1], dtype=pl.Int64)
        assert_series_equal(tf.df["flag_column"], expected_values)

    def test_new_column_with_list_value(self) -> None:
        """Test initialising a flag column with a valid flag system and a non-default list of values"""
        tf, flag_system = self.setup_tf()

        # Shouldn't have any flag columns to start with
        assert tf._flag_manager._flag_columns == {}

        tf = tf.with_flag_column("flag_column", "quality_control", [1, 2, 4])
        expected_values = pl.Series("flag_column", [1, 2, 4], dtype=pl.Int64)
        assert_series_equal(tf.df["flag_column"], expected_values)

    def test_existing_column_keeps_values(self) -> None:
        """Test that an existing column keeps its values when registered without data."""
        tf, flag_system = self.setup_tf()
        tf = tf.with_flag_column("existing_flags", "quality_control")

        assert tf.flag_columns == ["existing_flags"]
        assert_series_equal(tf.df["existing_flags"], pl.Series("existing_flags", [0, 1, 2]))

    def test_existing_column_replaced_by_data(self) -> None:
        """Test that data replaces the values of an existing column."""
        tf, flag_system = self.setup_tf()
        tf = tf.with_flag_column("existing_flags", "quality_control", [4, 2, 1])

        assert tf.flag_columns == ["existing_flags"]
        assert_series_equal(tf.df["existing_flags"], pl.Series("existing_flags", [4, 2, 1]))

    @pytest.mark.parametrize("data", [8, [1, 2, 8]], ids=["scalar", "list"])
    def test_invalid_data_raises(self, data: int | list[int]) -> None:
        """Test that data with values not in the flag system raises an error."""
        tf, _ = self.setup_tf()
        with pytest.raises(BitwiseFlagUnknownError):
            tf.with_flag_column("flag_column", "quality_control", data)

    def test_time_column_raises(self) -> None:
        """Test that the time column cannot be a flag column."""
        tf, _ = self.setup_tf()
        with pytest.raises(ColumnTypeError):
            tf.with_flag_column("time", "quality_control", 0)

    def test_already_registered_raises(self) -> None:
        """Test that registering a flag column twice raises an error."""
        tf, _ = self.setup_tf()
        tf = tf.with_flag_column("flag_column", "quality_control")
        with pytest.raises(FlagSystemError):
            tf.with_flag_column("flag_column", "quality_control")

    def test_new_column_default_dtype_and_values(self) -> None:
        """Test that the default bitwise column is Int64 initialised with zeros."""
        tf, _ = self.setup_tf()
        tf = tf.with_flag_column("flag_column", "quality_control")
        expected = pl.Series("flag_column", [0, 0, 0], dtype=pl.Int64)
        assert_series_equal(tf.df["flag_column"], expected)

    def test_invalid_system_raises(self) -> None:
        """Test that an unknown flag system name raises FlagSystemNotFoundError."""
        tf, _ = self.setup_tf()
        with pytest.raises(FlagSystemNotFoundError):
            tf.with_flag_column("flag_column", "no_such_system")

    def test_returns_new_timeframe(self) -> None:
        """Test that a new TimeFrame is returned and the original is unchanged."""
        tf, _ = self.setup_tf()
        original = tf.copy(share_df=False)
        result = tf.with_flag_column("flag_column", "quality_control")
        assert result is not tf
        assert tf == original


class TestTimeSeriesEquality:
    df_original = pl.DataFrame(
        {"time": [datetime(2024, 1, 1), datetime(2024, 2, 1), datetime(2024, 3, 1)], "value": [10, 20, 30]}
    )
    df_same = pl.DataFrame(
        {"time": [datetime(2024, 1, 1), datetime(2024, 2, 1), datetime(2024, 3, 1)], "value": [10, 20, 30]}
    )
    df_different_values = pl.DataFrame(
        {"time": [datetime(2024, 1, 1), datetime(2024, 2, 1), datetime(2024, 3, 1)], "value": [100, 200, 300]}
    )
    df_different_times = pl.DataFrame(
        {"time": [datetime(2020, 1, 1), datetime(2020, 2, 1), datetime(2020, 3, 1)], "value": [10, 20, 30]}
    )

    flag_systems_1 = {"OK": 1, "WARNING": 2}
    flag_systems_2 = {"NOT_OK": 4, "ERROR": 8}
    metadata = {"site": "DUMMY", "organisation": "UKCEH"}

    tf_original = (
        TimeFrame(
            df=df_original,
            time_name="time",
            resolution=Period.of_days(1),
            periodicity=Period.of_days(1),
        )
        .with_flag_system("quality_flags", flag_systems_1)
        .with_metadata(metadata)
    )

    def test_equal_timeseries(self) -> None:
        """Test that two identical TimeSeries objects are considered equal."""
        tf_same = (
            TimeFrame(
                df=self.df_same,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
        )

        assert self.tf_original == tf_same

    def test_different_data_values(self) -> None:
        """Test that TimeSeries objects with different data values are not equal."""
        tf_different_df = (
            TimeFrame(
                df=self.df_different_values,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
        )

        assert self.tf_original != tf_different_df

        # Test the expected property has changed
        assert_frame_not_equal(self.tf_original.df, tf_different_df.df)
        assert self.tf_original.time_name == tf_different_df.time_name
        assert self.tf_original.resolution == tf_different_df.resolution
        assert self.tf_original.periodicity == tf_different_df.periodicity
        assert self.tf_original.time_anchor == tf_different_df.time_anchor
        assert self.tf_original._flag_manager == tf_different_df._flag_manager
        assert self.tf_original.metadata == tf_different_df.metadata
        assert self.tf_original.column_metadata == tf_different_df.column_metadata

    def test_different_time_values(self) -> None:
        """Test that TimeSeries objects with different time values are not equal."""
        tf_different_times = (
            TimeFrame(
                df=self.df_different_times,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
        )

        assert self.tf_original != tf_different_times

        # Test the expected property has changed
        assert_frame_not_equal(self.tf_original.df, tf_different_times.df)

        assert self.tf_original.time_name == tf_different_times.time_name
        assert self.tf_original.resolution == tf_different_times.resolution
        assert self.tf_original.periodicity == tf_different_times.periodicity
        assert self.tf_original.time_anchor == tf_different_times.time_anchor
        assert self.tf_original._flag_manager == tf_different_times._flag_manager
        assert self.tf_original.metadata == tf_different_times.metadata
        assert self.tf_original.column_metadata == tf_different_times.column_metadata

    def test_different_time_name(self) -> None:
        """Test that TimeSeries objects with different time column name are not equal."""
        tf_different_time_name = (
            TimeFrame(
                df=self.df_original.rename({"time": "timestamp"}),
                time_name="timestamp",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
        )

        assert self.tf_original != tf_different_time_name

        # Test the expected property has changed
        assert_frame_not_equal(self.tf_original.df, tf_different_time_name.df)

        assert self.tf_original.time_name != tf_different_time_name.time_name
        assert self.tf_original.resolution == tf_different_time_name.resolution
        assert self.tf_original.periodicity == tf_different_time_name.periodicity
        assert self.tf_original.time_anchor == tf_different_time_name.time_anchor
        assert self.tf_original._flag_manager == tf_different_time_name._flag_manager
        assert self.tf_original.metadata == tf_different_time_name.metadata
        assert self.tf_original.column_metadata != tf_different_time_name.column_metadata

    def test_irregular_equal(self) -> None:
        """Test that two irregular TimeFrames compare equal on periodicity."""
        tf1 = TimeFrame(IRREGULAR_DF, "time", resolution="PT1M", periodicity="irregular")
        tf2 = TimeFrame(IRREGULAR_DF, "time", resolution="PT1M", periodicity="irregular")
        assert tf1 == tf2

    def test_irregular_not_equal_to_regular(self) -> None:
        """Test that an irregular TimeFrame is not equal to a regular one with the same data."""
        tf_irregular = TimeFrame(IRREGULAR_DF, "time", resolution="PT1M", periodicity="irregular")
        tf_regular = TimeFrame(IRREGULAR_DF, "time", resolution="PT1M")
        assert tf_irregular != tf_regular

    def test_different_periodicity(self) -> None:
        """Test that TimeSeries objects with different periodicity are not equal."""
        tf_different_periodicity = (
            TimeFrame(
                df=self.df_original,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_months(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
        )

        assert self.tf_original != tf_different_periodicity

        # Test the expected property has changed
        assert_frame_equal(self.tf_original.df, tf_different_periodicity.df)

        assert self.tf_original.time_name == tf_different_periodicity.time_name
        assert self.tf_original.resolution == tf_different_periodicity.resolution
        assert self.tf_original.periodicity != tf_different_periodicity.periodicity
        assert self.tf_original.time_anchor == tf_different_periodicity.time_anchor
        assert self.tf_original._flag_manager == tf_different_periodicity._flag_manager
        assert self.tf_original.metadata == tf_different_periodicity.metadata
        assert self.tf_original.column_metadata == tf_different_periodicity.column_metadata

    def test_different_resolution(self) -> None:
        """Test that TimeSeries objects with different resolution are not equal."""
        tf_different_resolution = (
            TimeFrame(
                df=self.df_original,
                time_name="time",
                resolution=Period.of_seconds(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
        )

        assert self.tf_original != tf_different_resolution

        assert_frame_equal(self.tf_original.df, tf_different_resolution.df)

        assert self.tf_original.time_name == tf_different_resolution.time_name
        assert self.tf_original.resolution != tf_different_resolution.resolution
        assert self.tf_original.periodicity == tf_different_resolution.periodicity
        assert self.tf_original.time_anchor == tf_different_resolution.time_anchor
        assert self.tf_original._flag_manager == tf_different_resolution._flag_manager
        assert self.tf_original.metadata == tf_different_resolution.metadata
        assert self.tf_original.column_metadata == tf_different_resolution.column_metadata

    def test_different_time_anchor(self) -> None:
        """Test that TimeSeries objects with different time anchor are not equal."""
        tf_different_time_anchor = (
            TimeFrame(
                df=self.df_original,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
                time_anchor="end",
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
        )

        assert self.tf_original != tf_different_time_anchor

        # Test the expected property has changed
        assert_frame_equal(self.tf_original.df, tf_different_time_anchor.df)

        assert self.tf_original.time_name == tf_different_time_anchor.time_name
        assert self.tf_original.resolution == tf_different_time_anchor.resolution
        assert self.tf_original.periodicity == tf_different_time_anchor.periodicity
        assert self.tf_original.time_anchor != tf_different_time_anchor.time_anchor
        assert self.tf_original._flag_manager == tf_different_time_anchor._flag_manager
        assert self.tf_original.metadata == tf_different_time_anchor.metadata
        assert self.tf_original.column_metadata == tf_different_time_anchor.column_metadata

    def test_different_flag_systems(self) -> None:
        """Test that TimeSeries objects with different flag systems are not equal."""
        tf_different_flags = (
            TimeFrame(
                df=self.df_original,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_2)
            .with_metadata(self.metadata)
        )

        assert self.tf_original != tf_different_flags

        assert_frame_equal(self.tf_original.df, tf_different_flags.df)

        assert self.tf_original.time_name == tf_different_flags.time_name
        assert self.tf_original.resolution == tf_different_flags.resolution
        assert self.tf_original.periodicity == tf_different_flags.periodicity
        assert self.tf_original.time_anchor == tf_different_flags.time_anchor
        assert self.tf_original._flag_manager != tf_different_flags._flag_manager
        assert self.tf_original.metadata == tf_different_flags.metadata
        assert self.tf_original.column_metadata == tf_different_flags.column_metadata

    def test_different_metadata(self) -> None:
        """Test that TimeSeries objects with different metadata are not equal."""
        tf_different_metadata = (
            TimeFrame(
                df=self.df_original,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata({"site": "DIFFERENT", "organisation": "UKCEH"})
        )

        assert self.tf_original != tf_different_metadata

        assert_frame_equal(self.tf_original.df, tf_different_metadata.df)

        assert self.tf_original.time_name == tf_different_metadata.time_name
        assert self.tf_original.resolution == tf_different_metadata.resolution
        assert self.tf_original.periodicity == tf_different_metadata.periodicity
        assert self.tf_original.time_anchor == tf_different_metadata.time_anchor
        assert self.tf_original._flag_manager == tf_different_metadata._flag_manager
        assert self.tf_original.metadata != tf_different_metadata.metadata
        assert self.tf_original.column_metadata == tf_different_metadata.column_metadata

    def test_different_column_metadata(self) -> None:
        """Test that TimeSeries objects with different metadata are not equal."""
        tf_different_column_metadata = (
            TimeFrame(
                df=self.df_original,
                time_name="time",
                resolution=Period.of_days(1),
                periodicity=Period.of_days(1),
            )
            .with_flag_system("quality_flags", self.flag_systems_1)
            .with_metadata(self.metadata)
            .with_column_metadata({"value": {"units": "mm"}})
        )

        assert self.tf_original != tf_different_column_metadata

        assert_frame_equal(self.tf_original.df, tf_different_column_metadata.df)

        assert self.tf_original.time_name == tf_different_column_metadata.time_name
        assert self.tf_original.resolution == tf_different_column_metadata.resolution
        assert self.tf_original.periodicity == tf_different_column_metadata.periodicity
        assert self.tf_original.time_anchor == tf_different_column_metadata.time_anchor
        assert self.tf_original._flag_manager == tf_different_column_metadata._flag_manager
        assert self.tf_original.metadata == tf_different_column_metadata.metadata
        assert self.tf_original.column_metadata != tf_different_column_metadata.column_metadata

    @pytest.mark.parametrize(
        "non_tf",
        [
            "hello",
            123,
            {"key": "value"},
            pl.DataFrame(),
        ],
        ids=["str", "int", "dict", "df"],
    )
    def test_different_object(self, non_tf: Any) -> None:
        """Test that comparing against a non TimeSeries objects are not equal."""
        assert self.tf_original != non_tf


class TestAggregate:
    def test_aggregate_periodicity(self) -> None:
        period = Period.of_hours(1)
        length = 48
        df = pl.DataFrame(
            {
                "timestamp": [period.datetime(period.ordinal(datetime(2025, 1, 1)) + i) for i in range(length)],
                "value": list(range(length)),
            }
        )
        tf = TimeFrame(df=df, time_name="timestamp", resolution=period, periodicity=period)

        expected_df = pl.DataFrame(
            {
                "timestamp": [datetime(2025, 1, 1, 0, 0, 0), datetime(2025, 1, 2, 0, 0, 0)],
                "percentile_95_value": [22, 46],
                "count_value": [24, 24],
                "expected_count_timestamp": [24, 24],
                "valid_value": [True, True],
            }
        )

        aggregated_tf = tf.aggregate(
            aggregation_period=Period.of_days(1), aggregation_function=Percentile, columns="value", p=95
        )

        assert_frame_equal(aggregated_tf.df, expected_df, check_dtypes=False)

    @pytest.mark.parametrize("method", ["aggregate", "rolling_aggregate"])
    def test_invalid_period_type_raises(self, method: str) -> None:
        """A period that is not a string or Period raises a TypeError."""
        df = pl.DataFrame({"time": [datetime(2025, 1, 1)], "value": [1.0]})
        tf = TimeFrame(df, "time", resolution="PT1H")
        with pytest.raises(TypeError):
            getattr(tf, method)(123, "mean", "value")


class TestFilterByFlag:
    @staticmethod
    def setup_bitwise_tf() -> TimeFrame:
        tf = TimeFrame(
            pl.DataFrame(
                {
                    "time": [
                        datetime(2025, 1, 1),
                        datetime(2025, 1, 2),
                        datetime(2025, 1, 3),
                        datetime(2025, 1, 4),
                        datetime(2025, 1, 5),
                    ],
                    "value": [10, 20, 30, 40, 50],
                }
            ),
            "time",
        ).with_flag_system("qc", {"FLAG_A": 1, "FLAG_B": 2, "FLAG_C": 4})
        tf = tf.with_flag_column("flag_col", "qc")
        tf = tf.add_flag("flag_col", "FLAG_A", pl.col("value").is_in([20, 40]))
        tf = tf.add_flag("flag_col", "FLAG_B", pl.col("value").is_in([30, 40]))
        tf = tf.add_flag("flag_col", "FLAG_C", pl.col("value") == 50)
        return tf

    @staticmethod
    def setup_categorical_scalar_tf() -> TimeFrame:
        tf = TimeFrame(
            pl.DataFrame(
                {
                    "time": [
                        datetime(2025, 1, 1),
                        datetime(2025, 1, 2),
                        datetime(2025, 1, 3),
                        datetime(2025, 1, 4),
                        datetime(2025, 1, 5),
                    ],
                    "value": [10, 20, 30, 40, 50],
                }
            ),
            "time",
        ).with_flag_system("qc", {"FLAG_A": 0, "FLAG_B": 1, "FLAG_C": 2}, flag_type="categorical")
        tf = tf.with_flag_column("cat_flag", "qc")
        tf = tf.add_flag("cat_flag", "FLAG_A", pl.col("value").is_in([20, 50]))
        tf = tf.add_flag("cat_flag", "FLAG_B", pl.col("value") == 30)
        tf = tf.add_flag("cat_flag", "FLAG_C", pl.col("value") == 40)
        return tf

    @staticmethod
    def setup_categorical_list_tf() -> TimeFrame:
        tf = TimeFrame(
            pl.DataFrame(
                {
                    "time": [
                        datetime(2025, 1, 1),
                        datetime(2025, 1, 2),
                        datetime(2025, 1, 3),
                        datetime(2025, 1, 4),
                        datetime(2025, 1, 5),
                    ],
                    "value": [10, 20, 30, 40, 50],
                }
            ),
            "time",
        ).with_flag_system("qc", {"FLAG_A": 0, "FLAG_B": 1, "FLAG_C": 2}, flag_type="categorical_list")
        tf = tf.with_flag_column("list_flag", "qc")
        tf = tf.add_flag("list_flag", "FLAG_A", pl.col("value").is_in([20, 40]))
        tf = tf.add_flag("list_flag", "FLAG_B", pl.col("value").is_in([30, 40]))
        tf = tf.add_flag("list_flag", "FLAG_C", pl.col("value") == 50)
        return tf

    def test_bitwise_include_single_flag_by_name(self) -> None:
        """Rows where FLAG_A is set should be returned."""
        tf = self.setup_bitwise_tf()
        result = tf.filter_by_flag("flag_col", "FLAG_A")
        assert result.df["value"].to_list() == [20, 40]

    def test_bitwise_include_single_flag_by_int(self) -> None:
        """Filtering by int value should work identically to filtering by name."""
        tf = self.setup_bitwise_tf()
        result = tf.filter_by_flag("flag_col", 1)
        assert result.df["value"].to_list() == [20, 40]

    def test_bitwise_exclude_single_flag(self) -> None:
        """Rows where FLAG_A is set should be excluded."""
        tf = self.setup_bitwise_tf()
        result = tf.filter_by_flag("flag_col", "FLAG_A", include=False)
        assert result.df["value"].to_list() == [10, 30, 50]

    def test_bitwise_include_multiple_flags(self) -> None:
        """A list of flags uses any-of logic - rows where FLAG_A or FLAG_C is set."""
        tf = self.setup_bitwise_tf()
        result = tf.filter_by_flag("flag_col", ["FLAG_A", "FLAG_C"])
        assert result.df["value"].to_list() == [20, 40, 50]

    def test_bitwise_combined_value_matched_by_constituent_flag(self) -> None:
        """A row with FLAG_A|FLAG_B combined is matched by filtering on FLAG_B alone."""
        tf = self.setup_bitwise_tf()
        result = tf.filter_by_flag("flag_col", "FLAG_B")
        assert result.df["value"].to_list() == [30, 40]

    def test_bitwise_unknown_flag_raises_error(self) -> None:
        """An unrecognised flag name should raise error."""
        tf = self.setup_bitwise_tf()
        with pytest.raises(BitwiseFlagUnknownError):
            tf.filter_by_flag("flag_col", "FLAG_Z")

    def test_bitwise_decoded_include(self) -> None:
        """filter_by_flag works on a decoded bitwise flag column."""
        tf = self.setup_bitwise_tf().decode_flag_column("flag_col")
        result = tf.filter_by_flag("flag_col", "FLAG_A")
        assert result.df["value"].to_list() == [20, 40]

    def test_bitwise_decoded_exclude(self) -> None:
        """Exclusion works correctly on a decoded bitwise flag column."""
        tf = self.setup_bitwise_tf().decode_flag_column("flag_col")
        result = tf.filter_by_flag("flag_col", "FLAG_A", include=False)
        assert result.df["value"].to_list() == [10, 30, 50]

    def test_bitwise_decoded_multiple_flags(self) -> None:
        """Multiple flags use any-of logic on a decoded bitwise flag column."""
        tf = self.setup_bitwise_tf().decode_flag_column("flag_col")
        result = tf.filter_by_flag("flag_col", ["FLAG_A", "FLAG_C"])
        assert result.df["value"].to_list() == [20, 40, 50]

    def test_categorical_scalar_include_by_name(self) -> None:
        """Rows where the flag is FLAG_A should be returned."""
        tf = self.setup_categorical_scalar_tf()
        result = tf.filter_by_flag("cat_flag", "FLAG_A")
        assert result.df["value"].to_list() == [20, 50]

    def test_categorical_scalar_include_by_value(self) -> None:
        """Filtering by int value should work identically to filtering by name."""
        tf = self.setup_categorical_scalar_tf()
        result = tf.filter_by_flag("cat_flag", 1)
        assert result.df["value"].to_list() == [30]

    def test_categorical_scalar_exclude(self) -> None:
        """Rows where the flag is FLAG_C should be excluded."""
        tf = self.setup_categorical_scalar_tf()
        result = tf.filter_by_flag("cat_flag", "FLAG_C", include=False)
        assert result.df["value"].to_list() == [10, 20, 30, 50]

    def test_categorical_scalar_multiple_flags(self) -> None:
        """Rows where the flag is FLAG_A or FLAG_B should be returned."""
        tf = self.setup_categorical_scalar_tf()
        result = tf.filter_by_flag("cat_flag", ["FLAG_A", "FLAG_B"])
        assert result.df["value"].to_list() == [20, 30, 50]

    def test_categorical_scalar_decoded_include(self) -> None:
        """filter_by_flag works on a decoded categorical scalar column."""
        tf = self.setup_categorical_scalar_tf().decode_flag_column("cat_flag")
        result = tf.filter_by_flag("cat_flag", "FLAG_A")
        assert result.df["value"].to_list() == [20, 50]

    def test_categorical_scalar_unknown_flag_raises_error(self) -> None:
        """An unrecognised flag name should raise error."""
        tf = self.setup_categorical_scalar_tf()
        with pytest.raises(CategoricalFlagUnknownError):
            tf.filter_by_flag("cat_flag", "FLAG_Z")

    def test_categorical_list_include_by_name(self) -> None:
        """Rows where FLAG_A is in the list should be returned."""
        tf = self.setup_categorical_list_tf()
        result = tf.filter_by_flag("list_flag", "FLAG_A")
        assert result.df["value"].to_list() == [20, 40]

    def test_categorical_list_exclude(self) -> None:
        """Rows where FLAG_C is in the list should be excluded."""
        tf = self.setup_categorical_list_tf()
        result = tf.filter_by_flag("list_flag", "FLAG_C", include=False)
        assert result.df["value"].to_list() == [10, 20, 30, 40]

    def test_categorical_list_multiple_flags(self) -> None:
        """Rows where FLAG_A or FLAG_C is in the list should be returned."""
        tf = self.setup_categorical_list_tf()
        result = tf.filter_by_flag("list_flag", ["FLAG_A", "FLAG_C"])
        assert result.df["value"].to_list() == [20, 40, 50]

    def test_categorical_list_decoded_include(self) -> None:
        """filter_by_flag works on a decoded categorical list column."""
        tf = self.setup_categorical_list_tf().decode_flag_column("list_flag")
        result = tf.filter_by_flag("list_flag", "FLAG_A")
        assert result.df["value"].to_list() == [20, 40]

    def test_invalid_column_name_raises_error(self) -> None:
        """Passing an unregistered column name should raise error."""
        tf = self.setup_bitwise_tf()
        with pytest.raises(ColumnNotFoundError):
            tf.filter_by_flag("nonexistent_col", "FLAG_A")


class TestQCCheckWithFlagParams:
    """Tests for TimeFrame.qc_check() with the flag_params parameter."""

    @staticmethod
    def setup_tf() -> TimeFrame:
        """Set up a TimeFrame with a bitwise flag column."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, i) for i in range(1, 6)],
                "value": [5.0, 15.0, 3.0, 20.0, 8.0],
            }
        )
        tf = TimeFrame(df=df, time_name="time")
        tf = tf.with_flag_system("flags", {"FLAG_A": 1, "FLAG_B": 2})
        tf = tf.with_flag_column("flag_col", "flags")
        return tf

    def test_no_flag_params_returns_series(self) -> None:
        """Without flag_params, qc_check returns the expected boolean Series."""
        tf = self.setup_tf()
        result = tf.qc_check("range", "value", min_value=0.0, max_value=10.0, within=False)
        expected = pl.Series([False, True, False, True, False])
        assert_series_equal(result, expected, check_names=False)

    def test_with_bitwise_flag(self) -> None:
        """With flag_params, flag is set on rows where the QC check fails."""
        tf = self.setup_tf()
        result = tf.qc_check(
            "range", "value", flag_params=("flag_col", "FLAG_A"), min_value=0.0, max_value=10.0, within=False
        )
        expected = pl.Series("flag_col", [0, 1, 0, 1, 0], dtype=pl.Int64)
        assert_series_equal(result.df["flag_col"], expected)

    def test_original_tf_not_modified(self) -> None:
        """qc_check with flag_params does not modify the original TimeFrame."""
        tf = self.setup_tf()
        tf.qc_check("range", "value", flag_params=("flag_col", "FLAG_A"), min_value=0.0, max_value=10.0, within=False)
        expected = pl.Series("flag_col", [0, 0, 0, 0, 0], dtype=pl.Int64)
        assert_series_equal(tf.df["flag_col"], expected)

    def test_unregistered_flag_column_raises(self) -> None:
        """An unregistered flag column name raises ColumnNotFoundError."""
        tf = self.setup_tf()
        with pytest.raises(ColumnNotFoundError):
            tf.qc_check(
                "range", "value", flag_params=("nonexistent_col", "FLAG_A"), min_value=0.0, max_value=10.0, within=False
            )

    def test_with_categorical_flag(self) -> None:
        """Flag is set correctly when using a categorical flag column."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, i) for i in range(1, 4)],
                "value": [5.0, 15.0, 3.0],
            }
        )
        tf = TimeFrame(df=df, time_name="time")
        tf = tf.with_flag_system("flags", {"FLAG_A": 0, "FLAG_B": 1}, flag_type="categorical")
        tf = tf.with_flag_column("flag_col", "flags")
        result = tf.qc_check(
            "range", "value", flag_params=("flag_col", "FLAG_B"), min_value=0.0, max_value=10.0, within=False
        )
        expected = pl.Series("flag_col", [None, 1, None], dtype=pl.Int32)
        assert_series_equal(result.df["flag_col"], expected)


class TestInfillWithFlagParams:
    """Tests for TimeFrame.infill() with the flag_params parameter."""

    @staticmethod
    def setup_tf() -> TimeFrame:
        """Set up a TimeFrame with nulls and a bitwise flag column."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, i) for i in range(1, 6)],
                "value": [1.0, None, 3.0, None, 5.0],
            }
        )
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_days(1), periodicity=Period.of_days(1))
        tf = tf.with_flag_system("flags", {"FLAG_A": 1, "FLAG_B": 2})
        tf = tf.with_flag_column("flag_col", "flags")
        return tf

    def test_without_flag_params_no_flags_set(self) -> None:
        """Without flag_params, infill returns a TimeFrame with no flags set."""
        tf = self.setup_tf()
        result = tf.infill("linear", "value")
        expected = pl.Series("flag_col", [0, 0, 0, 0, 0], dtype=pl.Int64)
        assert_series_equal(result.df["flag_col"], expected)

    def test_bitwise_flag_set_on_infilled_rows(self) -> None:
        """Flag is set only on rows that were null before infilling."""
        tf = self.setup_tf()
        result = tf.infill("linear", "value", flag_params=("flag_col", "FLAG_A"))
        expected = pl.Series("flag_col", [0, 1, 0, 1, 0], dtype=pl.Int64)
        assert_series_equal(result.df["flag_col"], expected)

    def test_with_infill_mask_flags_only_filled_rows(self) -> None:
        """With an infill_mask, only rows where it is True are filled and flagged."""
        tf = self.setup_tf()
        mask = pl.DataFrame(
            {"time": [datetime(2024, 1, i) for i in range(1, 6)], "allowed": [False, True, False, False, False]}
        )
        result = tf.infill("linear", "value", infill_mask=mask, flag_params=("flag_col", "FLAG_A"))
        expected = tf.df.with_columns(
            pl.Series("value", [1.0, 2.0, 3.0, None, 5.0]), pl.Series("flag_col", [0, 1, 0, 0, 0], dtype=pl.Int64)
        )
        assert_frame_equal(result.df, expected)

    @pytest.mark.parametrize(
        "times,error",
        [
            ([datetime(2024, 1, 1, 12), datetime(2024, 1, 2, 12)], ResolutionError),
            ([datetime(2024, 1, 1), datetime(2024, 1, 1)], DuplicateTimeError),
        ],
        ids=["misaligned", "duplicate times"],
    )
    def test_infill_mask_time_mismatch_raises(self, times: list[datetime], error: type[Exception]) -> None:
        """An infill_mask whose times don't fit the TimeFrame's time steps raises."""
        tf = self.setup_tf()
        mask = pl.DataFrame({"time": times, "allowed": [True] * len(times)})
        with pytest.raises(error):
            tf.infill("linear", "value", infill_mask=mask)

    def test_infill_mask_periodicity_breach_raises(self) -> None:
        """An infill_mask with more than one time per period raises."""
        df = pl.DataFrame({"time": [datetime(2024, 1, i, 9) for i in range(1, 4)], "value": [1.0, None, 3.0]})
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_hours(1), periodicity=Period.of_days(1))
        mask = pl.DataFrame({"time": [datetime(2024, 1, 2, 9), datetime(2024, 1, 2, 10)], "allowed": [True, True]})
        with pytest.raises(PeriodicityError):
            tf.infill("linear", "value", infill_mask=mask)

    def test_with_max_gap_size_flags_only_filled_gaps(self) -> None:
        """With max_gap_size, flags are set only on gaps that were actually filled."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, i) for i in range(1, 8)],
                "value": [1.0, None, 3.0, None, None, None, 7.0],
            }
        )
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_days(1), periodicity=Period.of_days(1))
        tf = tf.with_flag_system("flags", {"FLAG_A": 1, "FLAG_B": 2})
        tf = tf.with_flag_column("flag_col", "flags")
        # max_gap_size=1: only the single-row gap (index 1) gets filled and flagged
        result = tf.infill("linear", "value", max_gap_size=1, flag_params=("flag_col", "FLAG_A"))
        expected = pl.Series("flag_col", [0, 1, 0, 0, 0, 0, 0], dtype=pl.Int64)
        assert_series_equal(result.df["flag_col"], expected)

    def test_nothing_to_infill_flags_unchanged(self) -> None:
        """When there are no nulls, flags remain all zero."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, i) for i in range(1, 4)],
                "value": [1.0, 2.0, 3.0],
            }
        )
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_days(1), periodicity=Period.of_days(1))
        tf = tf.with_flag_system("flags", {"FLAG_A": 1, "FLAG_B": 2})
        tf = tf.with_flag_column("flag_col", "flags")
        result = tf.infill("linear", "value", flag_params=("flag_col", "FLAG_A"))
        expected = pl.Series("flag_col", [0, 0, 0], dtype=pl.Int64)
        assert_series_equal(result.df["flag_col"], expected)

    def test_unregistered_flag_column_raises(self) -> None:
        """An unregistered flag column name raises ColumnNotFoundError."""
        tf = self.setup_tf()
        with pytest.raises(ColumnNotFoundError):
            tf.infill("linear", "value", flag_params=("nonexistent_col", "FLAG_A"))

    def test_original_tf_not_modified(self) -> None:
        """infill with flag_params does not modify the original TimeFrame."""
        tf = self.setup_tf()
        tf.infill("linear", "value", flag_params=("flag_col", "FLAG_A"))
        expected = pl.Series("flag_col", [0, 0, 0, 0, 0], dtype=pl.Int64)
        assert_series_equal(tf.df["flag_col"], expected)


class TestInfillWithMissingRows:
    """Tests for TimeFrame.infill() when the time series is missing time steps."""

    @staticmethod
    def setup_tf() -> TimeFrame:
        """Set up an hourly TimeFrame with the 01:00 and 02:00 rows missing."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, 1, 0), datetime(2024, 1, 1, 3), datetime(2024, 1, 1, 4)],
                "value": [1.0, 4.0, 5.0],
            }
        )
        return TimeFrame(df=df, time_name="time", resolution=Period.of_hours(1), periodicity=Period.of_hours(1))

    def test_missing_rows_padded_and_infilled(self) -> None:
        """Missing time steps are added to the result and infilled."""
        tf = self.setup_tf()
        result = tf.infill("linear", "value")
        expected = pl.DataFrame(
            {
                "time": [datetime(2024, 1, 1, hour) for hour in range(5)],
                "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        assert_frame_equal(result.df, expected)

    def test_time_properties_preserved(self) -> None:
        """The padded result keeps the temporal properties of the original TimeFrame."""
        tf = self.setup_tf()
        result = tf.infill("linear", "value")
        assert result.time_name == tf.time_name
        assert result.resolution == tf.resolution
        assert result.periodicity == tf.periodicity
        assert result.time_anchor == tf.time_anchor
        assert result.df["time"].is_sorted()

    def test_metadata_and_flag_systems_preserved(self) -> None:
        """Metadata and registered flag systems carry over to the padded result."""
        tf = self.setup_tf().with_metadata({"site": "test"}).with_column_metadata({"value": {"units": "m"}})
        tf = tf.with_flag_system("flags", {"FLAG_A": 1})
        result = tf.infill("linear", "value")
        assert result.metadata == {"site": "test"}
        assert result.column_metadata["value"] == {"units": "m"}
        assert result.flag_systems == tf.flag_systems

    def test_existing_nulls_flagged(self) -> None:
        """Rows that were present but null are flagged as infilled."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, 1, 0), datetime(2024, 1, 1, 1), datetime(2024, 1, 1, 3)],
                "value": [1.0, None, 4.0],
            }
        )
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_hours(1), periodicity=Period.of_hours(1))
        tf = tf.with_flag_system("flags", {"FLAG_A": 1})
        tf = tf.with_flag_column("flag_col", "flags")
        result = tf.infill("linear", "value", flag_params=("flag_col", "FLAG_A"))
        assert result.df.filter(pl.col("time") == datetime(2024, 1, 1, 1))["flag_col"].item() == 1

    def test_original_tf_not_modified(self) -> None:
        """Infilling a TimeFrame with missing rows does not modify the original."""
        tf = self.setup_tf()
        tf.infill("linear", "value")
        assert tf.df.height == 3

    def test_date_time_column(self) -> None:
        """A Date time column is padded and infilled, keeping its dtype."""
        df = pl.DataFrame({"time": [date(2024, 1, 1), date(2024, 1, 3)], "value": [1.0, 3.0]})
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_days(1), periodicity=Period.of_days(1))
        result = tf.infill("linear", "value")
        expected = pl.DataFrame(
            {"time": [date(2024, 1, i) for i in range(1, 4)], "value": [1.0, 2.0, 3.0]},
        )
        assert_frame_equal(result.df, expected)

    def test_single_row_returns_unchanged(self) -> None:
        """A single row TimeFrame has nothing to pad or infill, so is returned unchanged."""
        df = pl.DataFrame({"time": [datetime(2024, 1, 1)], "value": [1.0]})
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_days(1), periodicity=Period.of_days(1))
        assert_frame_equal(tf.infill("linear", "value").df, df)

    def test_padded_rows_flagged(self) -> None:
        """Rows added by padding are infilled and flagged."""
        tf = self.setup_tf()
        tf = tf.with_flag_system("flags", {"FLAG_A": 1})
        tf = tf.with_flag_column("flag_col", "flags")
        result = tf.infill("linear", "value", flag_params=("flag_col", "FLAG_A"))
        expected = pl.Series("flag_col", [0, 1, 1, 0, 0], dtype=pl.Int64)
        assert_series_equal(result.df["flag_col"], expected)


class TestUtcTimeFrame:
    """Tests that a UTC time column gives the same results as the same data without a time zone."""

    times = [datetime(2025, 1, 1) + timedelta(hours=h) for h in range(24 * 62) if h not in (5, 30, 31)]
    naive_df = pl.DataFrame({"time": times, "value": [float(i % 24) for i in range(len(times))]})

    @staticmethod
    def to_utc(df: pl.DataFrame) -> pl.DataFrame:
        """Tag every datetime column as UTC."""
        return df.with_columns(pl.col(pl.Datetime).dt.replace_time_zone("UTC"))

    @pytest.mark.parametrize(
        "operation",
        [
            lambda tf: tf.aggregate("P1D", "mean", "value"),
            lambda tf: tf.aggregate("P1M", "sum", "value", missing_criteria=("percent", 90)),
            lambda tf: tf.aggregate("P1D", "nth", "value", n=6),
            lambda tf: tf.rolling_aggregate("PT3H", "mean", "value"),
            lambda tf: tf.pad(),
            lambda tf: tf.infill("linear", "value"),
        ],
        ids=["aggregate daily", "aggregate monthly", "nth", "rolling", "pad", "infill"],
    )
    def test_same_as_naive(self, operation: Callable[[TimeFrame], TimeFrame]) -> None:
        """Test that an operation on a UTC TimeFrame gives the naive result, in UTC."""
        naive_result = operation(TimeFrame(self.naive_df, "time", resolution="PT1H"))
        utc_result = operation(TimeFrame(self.to_utc(self.naive_df), "time", resolution="PT1H"))
        assert_frame_equal(utc_result.df, self.to_utc(naive_result.df))


class TestPad:
    """Tests for TimeFrame.pad()."""

    @pytest.mark.parametrize("anchor", ["start", "end"])
    def test_unaligned_start_end_gives_valid_timeframe(self, anchor: TimeAnchor) -> None:
        """Padding to an unaligned start and end gives a TimeFrame that passes validation."""
        df = pl.DataFrame({"time": [datetime(2024, 1, 1, h) for h in range(3)], "value": [1.0, 2.0, 3.0]})
        tf = TimeFrame(df, "time", resolution="PT1H", time_anchor=anchor)
        padded = tf.pad(start=datetime(2023, 12, 31, 22, 30), end=datetime(2024, 1, 1, 4, 30))
        TimeFrame(padded.df, "time", resolution="PT1H", time_anchor=anchor)


class TestPadFlagColumns:
    """Tests for how TimeFrame.pad() initialises flag columns on the rows it adds."""

    @staticmethod
    def setup_tf(flag_system: dict[str, int | str], flag_type: FlagSystemLiteral = "bitwise") -> TimeFrame:
        """Set up an hourly TimeFrame missing its 01:00 row, with a flag column holding one flag."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, 1, 0), datetime(2024, 1, 1, 2)],
                "value": [1.0, 3.0],
            }
        )
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_hours(1), periodicity=Period.of_hours(1))
        tf = tf.with_flag_system("flags", flag_system, flag_type)
        tf = tf.with_flag_column("flag_col", "flags")
        tf = tf.add_flag("flag_col", next(iter(flag_system)), pl.col("time") == datetime(2024, 1, 1, 0))
        return tf

    def test_bitwise_padded_rows_set_to_zero(self) -> None:
        """A bitwise flag column is 0 on padded rows."""
        tf = self.setup_tf({"FLAG_A": 1, "FLAG_B": 2})
        expected = pl.Series("flag_col", [1, 0, 0], dtype=pl.Int64)
        assert_series_equal(tf.pad().df["flag_col"], expected)

    def test_decoded_bitwise_padded_rows_set_to_empty_list(self) -> None:
        """A decoded bitwise flag column is an empty list on padded rows."""
        tf = self.setup_tf({"FLAG_A": 1, "FLAG_B": 2}).decode_flag_column("flag_col")
        expected = pl.Series("flag_col", [["FLAG_A"], [], []], dtype=pl.List(pl.String))
        assert_series_equal(tf.pad().df["flag_col"], expected)

    def test_categorical_list_padded_rows_set_to_empty_list(self) -> None:
        """A list-mode categorical flag column is an empty list on padded rows."""
        tf = self.setup_tf({"FLAG_A": "a", "FLAG_B": "b"}, "categorical_list")
        expected = pl.Series("flag_col", [["a"], [], []], dtype=pl.List(pl.String))
        assert_series_equal(tf.pad().df["flag_col"], expected)

    def test_categorical_single_padded_rows_left_null(self) -> None:
        """A scalar categorical flag column stays null on padded rows, which is its empty value."""
        tf = self.setup_tf({"FLAG_A": "a", "FLAG_B": "b"}, "categorical")
        expected = pl.Series("flag_col", ["a", None, None], dtype=pl.String)
        assert_series_equal(tf.pad().df["flag_col"], expected)

    def test_existing_nulls_not_filled(self) -> None:
        """Nulls already in a flag column are left as they are."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, 1, 0), datetime(2024, 1, 1, 2)],
                "value": [1.0, 3.0],
                "flag_col": [None, 1],
            }
        )
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_hours(1), periodicity=Period.of_hours(1))
        tf = tf.with_flag_system("flags", {"FLAG_A": 1})
        tf = tf.with_flag_column("flag_col", "flags")
        expected = pl.Series("flag_col", [None, 0, 1], dtype=pl.Int64)
        assert_series_equal(tf.pad().df["flag_col"], expected)


class TestCopy:
    """Tests for TimeFrame.copy()."""

    @staticmethod
    def setup_tf() -> TimeFrame:
        """Set up a daily TimeFrame with non-default duplicate/misalignment options, flags and metadata."""
        df = pl.DataFrame({"time": [datetime(2024, 1, i) for i in range(1, 4)], "value": [1, 2, 3]})
        tf = TimeFrame(
            df=df,
            time_name="time",
            resolution=Period.of_days(1),
            on_duplicates="keep_first",
            on_misaligned_rows="resolve",
            time_anchor="end",
        )
        tf = tf.with_flag_system("qc", {"FLAG_A": 1})
        tf = tf.with_flag_column("flags", "qc")
        return tf.with_metadata({"site": "x"}).with_column_metadata({"value": {"units": "m"}})

    def test_copy_equals_original(self) -> None:
        """A copy is equal to the original TimeFrame."""
        tf = self.setup_tf()
        assert tf.copy() == tf

    def test_time_manager_options_preserved(self) -> None:
        """on_duplicates, on_misaligned_rows and time_anchor survive a copy."""
        tf = self.setup_tf()
        copied = tf.copy()
        assert copied._time_manager._on_duplicates == "keep_first"
        assert copied._time_manager._on_misaligned_rows == "resolve"
        assert copied.time_anchor == "end"

    def test_share_df_true_shares_dataframe(self) -> None:
        """With share_df=True (the default), the copy references the same DataFrame object."""
        tf = self.setup_tf()
        assert tf.copy().df is tf.df

    def test_share_df_false_clones_dataframe(self) -> None:
        """With share_df=False, the copy gets an independent but equal DataFrame."""
        tf = self.setup_tf()
        copied = tf.copy(share_df=False)
        assert copied.df is not tf.df
        assert_frame_equal(copied.df, tf.df)

    def test_metadata_independent(self) -> None:
        """Changing the copy's metadata does not affect the original."""
        tf = self.setup_tf()
        copied = tf.copy()
        copied.metadata["new"] = "value"
        assert "new" not in tf.metadata

    def test_column_metadata_independent(self) -> None:
        """Changing the copy's column metadata does not affect the original."""
        tf = self.setup_tf()
        copied = tf.copy()
        copied.column_metadata.update({"value": {"units": "ft"}})
        assert tf.column_metadata["value"] == {"units": "m"}

    def test_flag_systems_shared(self) -> None:
        """The copy shares the original's flag system classes but has its own flag columns."""
        tf = self.setup_tf()
        copied = tf.copy()
        assert copied.get_flag_system("qc") is tf.get_flag_system("qc")
        assert copied.get_flag_column("flags") is not tf.get_flag_column("flags")

    @pytest.mark.parametrize("change_copy", [True, False], ids=["change copy", "change original"])
    def test_flag_changes_independent(self, change_copy: bool) -> None:
        """New flag systems, flag columns, added flags and decoding on one frame don't affect the other."""
        tf = self.setup_tf()
        copied = tf.copy()
        changed, unchanged = (copied, tf) if change_copy else (tf, copied)
        expected_df = unchanged.df.clone()

        changed.with_flag_system("extra", ["X", "Y"], flag_type="categorical").with_flag_column(
            "extra_flags", "extra"
        ).add_flag("extra_flags", "X").add_flag("flags", "FLAG_A").decode_flag_column("flags")
        changed._flag_manager.register_flag_system("in_place", {"Z": 1})
        changed._flag_manager.register_flag_column("value", "in_place")
        changed._flag_manager.flag_columns["flags"].is_decoded = True

        assert list(unchanged.flag_systems) == ["qc"]
        assert list(unchanged.flag_columns) == ["flags"]
        assert unchanged.get_flag_column("flags").is_decoded is False
        assert_frame_equal(unchanged.df, expected_df)

    def test_does_not_revalidate(self) -> None:
        """copy() does not re-run time validation, since the original TimeFrame is already valid."""
        tf = self.setup_tf()
        with patch.object(TimeManager, "prepare") as mock_prepare:
            tf.copy()
        mock_prepare.assert_not_called()


class TestWithDf:
    """Tests for TimeFrame.with_df()."""

    @staticmethod
    def setup_tf() -> TimeFrame:
        """Set up a daily TimeFrame."""
        df = pl.DataFrame({"time": [datetime(2024, 1, i) for i in range(1, 4)], "value": [1, 2, 3]})
        return TimeFrame(df=df, time_name="time", resolution=Period.of_days(1))

    def test_reordered_rows_are_sorted(self) -> None:
        """A DataFrame with its rows in a different order is sorted back into time order."""
        tf = self.setup_tf()
        result = tf.with_df(tf.df.reverse())
        assert_frame_equal(result.df, tf.df)

    def test_changed_time_values_raise(self) -> None:
        """A DataFrame with different time values is rejected."""
        tf = self.setup_tf()
        with pytest.raises(TimeMutatedError):
            tf.with_df(tf.df.head(2))


class TestWithPeriodicity:
    """Tests for TimeFrame.with_periodicity()."""

    @staticmethod
    def setup_tf() -> TimeFrame:
        """Set up a daily TimeFrame holding one value per month."""
        df = pl.DataFrame({"time": [datetime(2024, 1, 1), datetime(2024, 2, 1)], "value": [1.0, 2.0]})
        return TimeFrame(df=df, time_name="time", resolution=Period.of_days(1))

    @pytest.mark.parametrize("periodicity", ["P1M", Period.of_months(1)], ids=["as str", "as Period"])
    def test_sets_new_periodicity(self, periodicity: str | Period) -> None:
        """The new periodicity is applied, given as either a string or a Period."""
        result = self.setup_tf().with_periodicity(periodicity)
        assert result.periodicity == Period.of_months(1)

    def test_other_time_properties_preserved(self) -> None:
        """Resolution, offset, time anchor and time name are carried over."""
        df = pl.DataFrame({"time": [datetime(2024, 1, 1, 9), datetime(2024, 2, 1, 9)], "value": [1.0, 2.0]})
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_days(1), offset="+T9H", time_anchor="end")

        result = tf.with_periodicity("P1M+T9H")

        assert result.resolution == tf.resolution
        assert result.offset == tf.offset
        assert result.time_anchor == tf.time_anchor
        assert result.time_name == tf.time_name

    def test_original_tf_not_modified(self) -> None:
        """The original TimeFrame keeps its own periodicity."""
        tf = self.setup_tf()
        tf.with_periodicity("P1M")
        assert tf.periodicity == Period.of_days(1)

    def test_periodicity_not_met_by_data_raises(self) -> None:
        """A periodicity the time values do not conform to raises an error."""
        df = pl.DataFrame({"time": [datetime(2024, 1, 1), datetime(2024, 1, 2)], "value": [1.0, 2.0]})
        tf = TimeFrame(df=df, time_name="time", resolution=Period.of_days(1))

        with pytest.raises(PeriodicityError):
            tf.with_periodicity("P1M")

    def test_invalid_periodicity_type_raises(self) -> None:
        """A periodicity that is not a string or Period raises an error."""
        with pytest.raises(TypeError):
            self.setup_tf().with_periodicity(123)  # type: ignore[arg-type]

    def test_to_irregular(self) -> None:
        """A regular TimeFrame can be made irregular."""
        result = self.setup_tf().with_periodicity("irregular")
        assert result.periodicity is None
        assert result.is_irregular

    def test_from_irregular(self) -> None:
        """An irregular TimeFrame can be given a periodicity its data conforms to."""
        tf = TimeFrame(IRREGULAR_DF, "time", resolution="PT1M", periodicity="irregular")
        assert tf.with_periodicity("P1D").periodicity == Period.of_days(1)

    def test_from_irregular_not_met_by_data_raises(self) -> None:
        """An irregular TimeFrame can't be given a periodicity its data doesn't conform to."""
        tf = TimeFrame(IRREGULAR_DF, "time", resolution="PT1M", periodicity="irregular")
        with pytest.raises(PeriodicityError):
            tf.with_periodicity("P1M")


class TestRenameTimeColumnName:
    """Tests for TimeFrame.rename_time_column() with new_time_column name."""

    @staticmethod
    def setup_tf() -> TimeFrame:
        """Set up a TimeFrame."""
        df = pl.DataFrame(
            {
                "time": [datetime(2024, 1, i) for i in range(1, 6)],
                "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        tf = TimeFrame(df, time_name="time")
        return tf

    def test_new_time_name(self) -> None:
        """Replace original time_name with new_time_name with no other modifications to original TimeFrame"""
        tf = self.setup_tf()
        tf_new = tf.rename_time_column("new_time_name")
        expected = pl.DataFrame(
            {
                "new_time_name": [datetime(2024, 1, i) for i in range(1, 6)],
                "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        assert_frame_equal(tf_new.df, expected)
        assert tf.time_name == "time"
        assert "new_time_name" not in tf.df.columns

    def test_new_time_name_same_as_original_time_name(self) -> None:
        """Generate exact copy of original TimeFrame when new_time_name is the same as the original"""
        tf = self.setup_tf()
        tf_new = tf.rename_time_column("time")
        expected = pl.DataFrame(
            {
                "time": [datetime(2024, 1, i) for i in range(1, 6)],
                "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        assert_frame_equal(tf_new.df, expected)
        assert tf_new is not tf

    def test_new_time_name_same_as_data_column(self) -> None:
        """Raise DuplicateColumnError if new_time_name is the same as a data column name"""
        tf = self.setup_tf()
        with pytest.raises(DuplicateColumnError):
            tf.rename_time_column("value")

    def test_new_time_name_is_empty(self) -> None:
        """Raise error if new_time_name is empty"""
        with pytest.raises(ValueError):
            self.setup_tf().rename_time_column("")

    def test_new_time_name_is_none(self) -> None:
        """Raise error if new_time_name is None"""
        with pytest.raises(TypeError):
            self.setup_tf().rename_time_column()  # type: ignore[arg-type]
