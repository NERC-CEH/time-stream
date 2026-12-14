"""
Plotting Module.

Plots the data in a :class:`~time_stream.TimeFrame` with matplotlib.

Metadata keywords read from the TimeFrame:

- Column metadata:
    - ``label`` (name in legends and axis labels)
    - ``units`` (added to the axis label)
    - ``color`` (any matplotlib colour)
    - ``plot_style`` (``"line"``, ``"step"``, ``"bar"`` or ``"scatter"``).
- TimeFrame metadata:
    - ``title`` (shown at the top left).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from isoperiod import Period
from matplotlib.artist import Artist
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MaxNLocator, NullFormatter

from time_stream.exceptions import ColumnNotFoundError, ColumnTypeError
from time_stream.types import PlotStyle, TimeAnchor
from time_stream.utils import (
    check_columns_in_dataframe,
    check_literal_value,
    check_time_zone,
    get_date_filter,
    pad_time,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from time_stream.base import TimeFrame
    from time_stream.flags.flag_manager import FlagColumn

# Metadata keywords
LABEL = "label"
UNITS = "units"
COLOR = "color"
PLOT_STYLE = "plot_style"
TITLE = "title"

# Default colours
SERIES_COLORS = ["#000000", "#ff0000", "#00b200", "#0000ff", "#ff00ff", "#00b2b2", "#b28c00", "#007c00", "#b27a7a"]
UPPER_FILL = "#b3b3ff"
LOWER_FILL = "#ffb3b3"
MISSING_FILL = "#a6a6a6"

# Flag strip colours: unflagged, then a grey scale from the least to the most severe flag
FLAG_NONE = "#f5f5f5"
FLAG_LEAST = "#bdbdbd"
FLAG_MOST = "#1a1a1a"

# Windows of this many days get one tick label per month, as month initials
MONTH_AXIS_DAYS = (85, 400)

# Default figure layout, in inches
FIGURE_WIDTH = 10.0
PANEL_HEIGHT = 4.0
FLAG_ROW_HEIGHT = 0.3
FLAG_STRIP_MIN_HEIGHT = 0.4
TITLES_HEIGHT = 0.6


def plot_timeframe(
    tf: TimeFrame,
    columns: str | Sequence[str | Sequence[str]] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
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
    """Plot a TimeFrame. See :meth:`time_stream.TimeFrame.plot` for the arguments.

    Returns:
        The matplotlib figure.
    """
    panels, columns_to_plot = _panels(tf, columns, subplots)
    styles: dict[str, PlotStyle] = {column: _plot_style(tf, column, plot_style) for column in columns_to_plot}
    envelope_columns = _selected(envelope, columns_to_plot, "envelope")
    mean_columns = _selected(long_term_mean, columns_to_plot, "long_term_mean")
    flag_levels = _flag_levels(tf, flags)
    shown_flags = {flag for levels in flag_levels.values() for flag in levels}
    unknown_flags = sorted(set(flag_colors or {}) - shown_flags)
    if unknown_flags:
        raise ValueError(f"'flag_colors' names flags that are not shown: {unknown_flags}")

    bounds = [("start", start), ("end", end), *(("reference_interval", value) for value in reference_interval or ())]
    for name, value in bounds:
        if value is not None:
            check_time_zone(value, tf.df[tf.time_name].dtype, name)
    if start is not None and end is not None and start > end:
        raise ValueError(f"'start' must not be after 'end'. Got: {start} > {end}")

    window = _window(tf, [*columns_to_plot, *flag_levels], start, end)
    times, starts, ends = _intervals(window[tf.time_name], tf.resolution, tf.time_anchor)

    statistics, record = _time_of_year_statistics(
        tf, window, envelope_columns, mean_columns, start, end, reference_interval
    )

    flag_strip_height = max(FLAG_ROW_HEIGHT * len(flag_levels), FLAG_STRIP_MIN_HEIGHT) if flag_levels else 0.0
    width, height = figsize or (FIGURE_WIDTH, PANEL_HEIGHT * len(panels) + flag_strip_height + TITLES_HEIGHT)
    fig = plt.figure(figsize=(width, height), layout="constrained")
    height_ratios = [PANEL_HEIGHT] * len(panels) + ([flag_strip_height] if flag_levels else [])
    axes = fig.subplots(len(height_ratios), 1, sharex=True, squeeze=False, height_ratios=height_ratios)[:, 0]

    colors = _colors(tf, columns_to_plot)
    legend: dict[str, Artist] = {}
    for ax, panel in zip(axes, panels):
        panel_legend = _draw_panel(
            ax,
            tf,
            panel,
            window,
            (times, starts, ends),
            styles,
            colors,
            statistics,
            envelope_columns,
            envelope_colors or (UPPER_FILL, LOWER_FILL),
            mean_columns,
            show_missing,
            log_y,
            ylim,
        )
        for label, handle in panel_legend.items():
            legend.setdefault(label, handle)

    if flag_levels:
        flag_key = _draw_flag_strip(axes[-1], tf, window, starts, ends, flag_levels, flag_colors or {})
        fig.legend(flag_key.values(), flag_key.keys(), loc="outside right lower", frameon=False, title="Flags")

    if len(legend) > 1:
        fig.legend(legend.values(), legend.keys(), loc="outside right upper", frameon=False)

    x_start, x_end = float(np.nanmin(starts)), float(np.nanmax(ends))
    if "scatter" in styles.values():
        # Points at the first and last times would otherwise sit half outside the axes
        margin = 0.02 * (x_end - x_start)
        x_start, x_end = x_start - margin, x_end + margin
    _format_time_axis(axes[-1], x_start, x_end)

    axes[0].set_title(title or tf.metadata.get(TITLE) or "", loc="left", fontsize="x-large")
    years = window[tf.time_name].dt.year()
    axes[0].set_title(_period_label(years[0], years[-1]), loc="right", fontsize="x-large")
    if record is not None:
        # All the data is the period of record; a reference interval only covers part of it
        record_name = "Reference interval" if any(reference_interval or ()) else "Period of record"
        fig.supxlabel(f"{record_name}: {record[0]} to {record[1]}", x=0.0, ha="left", fontsize="medium")
    return fig


def _panels(
    tf: TimeFrame, columns: str | Sequence[str | Sequence[str]] | None, subplots: bool
) -> tuple[list[list[str]], list[str]]:
    """Group the columns to plot into panels.

    Args:
        tf: The TimeFrame being plotted.
        columns: A column, a list of columns sharing one panel, or a list of lists with one list per panel.
        subplots: Whether to give every column its own panel.

    Returns:
        The columns in each panel, and all the columns to plot.

    Raises:
        ColumnNotFoundError: If there are no columns to plot, or a column does not exist.
        ColumnTypeError: If a column is not numeric.
    """
    if columns is None:
        panels = [[column for column in tf.data_columns if tf.df[column].dtype.is_numeric()]]
    elif isinstance(columns, str):
        panels = [[columns]]
    elif all(isinstance(column, str) for column in columns):
        panels = [[str(column) for column in columns]]
    else:
        panels = [[column] if isinstance(column, str) else list(column) for column in columns]

    if subplots:
        panels = [[column] for panel in panels for column in panel]

    if not panels or not all(panels):
        raise ColumnNotFoundError("No columns to plot.")

    columns_to_plot = [column for panel in panels for column in panel]
    check_columns_in_dataframe(tf.df, columns_to_plot)
    for column in columns_to_plot:
        if column == tf.time_name or not tf.df[column].dtype.is_numeric():
            raise ColumnTypeError(f"Column '{column}' is not numeric, so cannot be plotted.")
    return panels, columns_to_plot


def _plot_style(tf: TimeFrame, column: str, plot_style: PlotStyle | dict[str, PlotStyle] | None) -> PlotStyle:
    """The style to draw a column in: the argument, then the column metadata, then the default for the TimeFrame.

    Args:
        tf: The TimeFrame being plotted.
        column: The column to style.
        plot_style: A style for every column, or a mapping of column to style.

    Returns:
        The plot style.
    """
    if isinstance(plot_style, dict):
        unknown_columns = sorted(set(plot_style) - set(tf.df.columns))
        if unknown_columns:
            raise ColumnNotFoundError(f"'plot_style' columns not found in the TimeFrame: {unknown_columns}")
    style = plot_style.get(column) if isinstance(plot_style, dict) else plot_style
    if style is None:
        style = tf.column_metadata[column].get(PLOT_STYLE)
    if style is None:
        style = _default_style(tf)
    check_literal_value(style, PlotStyle, PLOT_STYLE)
    return style


def _default_style(tf: TimeFrame) -> PlotStyle:
    """The default style for a TimeFrame, from its temporal properties.

    Irregular data, and sparse data (periodicity coarser than the alignment), is drawn as points, instantaneous data as
    a line, and data valid over a period as steps across that period.

    Args:
        tf: The TimeFrame being plotted.

    Returns:
        The plot style.
    """
    if tf.is_irregular or tf.periodicity != tf.alignment:
        return "scatter"
    if tf.time_anchor == "point":
        return "line"
    return "step"


def _selected(value: bool | str | Sequence[str], columns_to_plot: list[str], name: str) -> list[str]:
    """The columns an option applies to.

    Args:
        value: ``True`` for every column to plot, ``False`` for none, or the column name(s).
        columns_to_plot: The columns to plot.
        name: The name of the option, used in the error message.

    Returns:
        The selected columns.

    Raises:
        ColumnNotFoundError: If a selected column is not being plotted.
    """
    if isinstance(value, bool):
        return list(columns_to_plot) if value else []
    selected = [value] if isinstance(value, str) else list(value)
    not_plotted = [column for column in selected if column not in columns_to_plot]
    if not_plotted:
        raise ColumnNotFoundError(f"'{name}' columns are not being plotted: {not_plotted}")
    return selected


def _flag_levels(
    tf: TimeFrame, flags: str | Sequence[str] | dict[str, Sequence[int | str]] | None
) -> dict[str, list[str]]:
    """The flags to show for each flag column, from the least to the most severe.

    Args:
        tf: The TimeFrame being plotted.
        flags: Flag column name(s), showing every flag in their flag system, or a mapping of flag column to flags.

    Returns:
        Mapping of flag column name to flag names.

    Raises:
        ValueError: If a flag column is given no flags.
    """
    if flags is None:
        return {}
    if isinstance(flags, str):
        flags = [flags]
    if not isinstance(flags, dict):
        flags = {name: list(tf.get_flag_column(name).flag_system.__members__) for name in flags}

    levels = {}
    for name, values in flags.items():
        if not values:
            raise ValueError(f"No flags given for flag column '{name}'.")
        flag_system = tf.get_flag_column(name).flag_system
        levels[name] = [_member_name(flag_system.__members__, flag_system.get_flag(value)) for value in values]
    return levels


def _member_name(members: Mapping[str, Any], member: Any) -> str:
    """The name of a flag system member.

    Args:
        members: The flag system's members, by name.
        member: The member.

    Returns:
        The member's name.
    """
    return next(name for name, candidate in members.items() if candidate is member)


def _window(tf: TimeFrame, columns: list[str], start: datetime | None, end: datetime | None) -> pl.DataFrame:
    """The rows to plot, padded with nulls for any missing time steps.

    Irregular data has no expected time steps, so is not padded.

    Args:
        tf: The TimeFrame being plotted.
        columns: The columns needed.
        start: Start of the window (inclusive).
        end: End of the window (inclusive).

    Returns:
        The time column and the given columns, within the window.

    Raises:
        ValueError: If there is nothing to plot in the window.
    """
    date_filter = get_date_filter(tf.time_name, (start, end), tf.df[tf.time_name].dtype)
    df = tf.df.select(tf.time_name, *dict.fromkeys(columns)).filter(date_filter)

    periodicity = tf.periodicity
    if periodicity is not None and (not df.is_empty() or (start is not None and end is not None)):
        df = pad_time(df, tf.time_name, periodicity, tf.time_anchor, start, end)

    if df.is_empty():
        raise ValueError("No data to plot in the time window.")
    return df


def _to_num(times: pl.Series) -> np.ndarray:
    """Convert datetimes to matplotlib date numbers.

    Args:
        times: Date or datetime values.

    Returns:
        Float days since the matplotlib epoch.
    """
    return np.asarray(mdates.date2num(times.to_numpy()), dtype=float)


def _intervals(
    times: pl.Series, resolution: Period, time_anchor: TimeAnchor
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The time of each value, and the interval it is valid over.

    A ``start`` anchored value is valid over ``[t, t + resolution)`` and an ``end`` anchored one over
    ``(t - resolution, t]``. A ``point`` value is valid only at ``t``, so gets ``[t, t + resolution)``, for the flag
    strip, missing shading, and steps or bars if chosen.

    Args:
        times: The time column.
        resolution: The resolution of the TimeFrame.
        time_anchor: The time anchor of the TimeFrame.

    Returns:
        Matplotlib date numbers of each time, interval start and interval end.
    """
    if times.dtype == pl.Date:
        times = times.cast(pl.Datetime("us"))
    step = resolution.pl_interval
    if time_anchor == "end":
        starts, ends = times.dt.offset_by(f"-{step}"), times
    else:
        starts, ends = times, times.dt.offset_by(step)
    return _to_num(times), _to_num(starts), _to_num(ends)


def _step_xy(starts: np.ndarray, ends: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The outline of values held flat across their intervals, broken wherever the intervals do not meet.

    Args:
        starts: Interval starts.
        ends: Interval ends.
        values: The value over each interval.

    Returns:
        The x and y coordinates of the outline.
    """
    x = np.column_stack([starts, ends]).ravel()
    y = np.repeat(values, 2)
    breaks = np.flatnonzero(starts[1:] != ends[:-1]) + 1
    return np.insert(x, 2 * breaks, ends[breaks - 1]), np.insert(y, 2 * breaks, np.nan)


def _runs(starts: np.ndarray, ends: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge consecutive intervals with the same key into runs.

    Args:
        starts: Interval starts.
        ends: Interval ends.
        keys: The key of each interval.

    Returns:
        The key, start and end of each run.
    """
    new_run = np.ones(len(keys), dtype=bool)
    new_run[1:] = (keys[1:] != keys[:-1]) | (starts[1:] != ends[:-1])
    first = np.flatnonzero(new_run)
    last = np.append(first[1:], len(keys)) - 1
    return keys[first], starts[first], ends[last]


def _time_of_year_statistics(
    tf: TimeFrame,
    window: pl.DataFrame,
    envelope_columns: list[str],
    mean_columns: list[str],
    start: datetime | None,
    end: datetime | None,
    reference_interval: tuple[datetime | None, datetime | None] | None,
) -> tuple[pl.DataFrame, tuple[str, str] | None]:
    """The minimum and maximum (for the envelope) and mean for each time of year, on each row of the window.

    Calculated with :meth:`~time_stream.TimeFrame.time_of_year_aggregate`, on the TimeFrame padded to the window, so
    missing time steps in the window get a result too.

    Args:
        tf: The TimeFrame being plotted.
        window: The rows being plotted.
        envelope_columns: Columns to calculate the minimum and maximum of.
        mean_columns: Columns to calculate the mean of.
        start: Start of the window (inclusive).
        end: End of the window (inclusive).
        reference_interval: Start and end (inclusive) of the data to calculate from. ``None`` for either uses all data.

    Returns:
        ``min_<column>``, ``max_<column>`` and ``mean_<column>`` for each row of the window, and the months of the
        first and last data used (e.g. ``"October 2013"``).
    """
    columns = list(dict.fromkeys([*envelope_columns, *mean_columns]))
    if not columns:
        return pl.DataFrame(), None

    tf_statistics = tf.select(columns)
    if not tf.is_irregular:
        tf_statistics = tf_statistics.pad(start, end)
    if envelope_columns:
        tf_statistics = tf_statistics.time_of_year_aggregate(
            "min", envelope_columns, reference_interval=reference_interval
        ).time_of_year_aggregate("max", envelope_columns, reference_interval=reference_interval)
    if mean_columns:
        tf_statistics = tf_statistics.time_of_year_aggregate(
            "mean", mean_columns, reference_interval=reference_interval
        )

    statistics = [
        *(f"{name}_{c}" for c in envelope_columns for name in ("min", "max")),
        *(f"mean_{c}" for c in mean_columns),
    ]
    by_row = (
        window.select(tf.time_name)
        .join(tf_statistics.df.select(tf.time_name, *statistics), on=tf.time_name, how="left", maintain_order="left")
        .drop(tf.time_name)
        .cast(pl.Float64)
    )

    # The months of the first and last values the statistics were calculated from
    date_filter = get_date_filter(tf.time_name, reference_interval or (None, None), tf.df[tf.time_name].dtype)
    used = tf.df.select(tf.time_name, *columns).filter(date_filter)
    months = used.filter(pl.any_horizontal(pl.col(columns).is_not_null()))[tf.time_name].sort().dt.strftime("%B %Y")
    record = (months[0], months[-1]) if not months.is_empty() else None
    return by_row, record


def _colors(tf: TimeFrame, columns: list[str]) -> dict[str, Any]:
    """The colour of each column: from its metadata, otherwise the next unused default colour.

    Args:
        tf: The TimeFrame being plotted.
        columns: The columns being plotted.

    Returns:
        Mapping of column to colour.
    """
    chosen = {column: tf.column_metadata[column].get(COLOR) for column in columns}
    unused = [color for color in SERIES_COLORS if color not in chosen.values()]
    for column, color in chosen.items():
        if color is None:
            chosen[column] = unused.pop(0) if unused else SERIES_COLORS[len(chosen) % len(SERIES_COLORS)]
    return chosen


def _lighter(color: Any) -> tuple[float, float, float]:
    """A colour halfway to white.

    Args:
        color: Any matplotlib colour.

    Returns:
        The lighter colour as RGB.
    """
    r, g, b = to_rgb(color)
    return (r + 1) / 2, (g + 1) / 2, (b + 1) / 2


def _label(tf: TimeFrame, column: str) -> str:
    """The display name of a column: its ``label`` metadata, otherwise its name.

    Args:
        tf: The TimeFrame being plotted.
        column: The column.

    Returns:
        The label.
    """
    return str(tf.column_metadata[column].get(LABEL) or column)


def _y_label(tf: TimeFrame, panel: list[str]) -> str:
    """The y axis label of a panel: the label and units of a single column, or the units shared by all columns.

    Args:
        tf: The TimeFrame being plotted.
        panel: The columns in the panel.

    Returns:
        The axis label, empty if there is none.
    """
    units = {tf.column_metadata[column].get(UNITS) for column in panel}
    unit = units.pop() if len(units) == 1 else None
    if len(panel) == 1:
        label = _label(tf, panel[0])
        return f"{label} ({unit})" if unit else label
    return str(unit or "")


def _y_limits(
    arrays: list[np.ndarray], log_y: bool, ylim: tuple[float | None, float | None] | None
) -> tuple[float, float]:
    """Y axis limits covering the values, on round numbers, from zero when the values are closer to zero than
    they are spread.

    Args:
        arrays: Every set of values drawn on the panel.
        log_y: Whether the y axis is logarithmic.
        ylim: Limits given by the user, overriding either end.

    Returns:
        The lower and upper limits.
    """
    values = np.concatenate([array[np.isfinite(array)] for array in arrays]) if arrays else np.array([])
    if log_y:
        values = values[values > 0]
    if values.size == 0:
        lower, upper = (1.0, 10.0) if log_y else (0.0, 1.0)
    elif log_y:
        lower, upper = values.min() / 1.25, values.max() * 1.25
    else:
        lower, upper = float(values.min()), float(values.max())
        spread = upper - lower
        lower = 0.0 if 0 <= lower < spread else lower - spread * 0.02
        upper += spread * 0.02
        if upper <= lower:
            pad = abs(lower) * 0.1 or 1.0
            lower, upper = lower - pad, upper + pad
        ticks = np.asarray(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lower, upper))
        below, above = ticks[ticks <= lower], ticks[ticks >= upper]
        lower = below.max() if below.size else lower
        upper = above.min() if above.size else upper

    if ylim is not None:
        bottom, top = ylim
        if bottom is not None:
            lower = bottom
        if top is not None:
            upper = top
    return float(lower), float(upper)


def _draw_panel(
    ax: Axes,
    tf: TimeFrame,
    panel: list[str],
    window: pl.DataFrame,
    intervals: tuple[np.ndarray, np.ndarray, np.ndarray],
    styles: dict[str, PlotStyle],
    colors: dict[str, Any],
    statistics: pl.DataFrame,
    envelope_columns: list[str],
    envelope_colors: tuple[Any, Any],
    mean_columns: list[str],
    show_missing: bool,
    log_y: bool,
    ylim: tuple[float | None, float | None] | None,
) -> dict[str, Artist]:
    """Draw the columns of one panel.

    The first envelope in a panel is filled; any others are outlined in the colour of their column.

    Args:
        ax: The axes to draw on.
        tf: The TimeFrame being plotted.
        panel: The columns to draw.
        window: The rows being plotted.
        intervals: The time, interval start and interval end of each row.
        styles: The plot style of each column.
        colors: The colour of each column.
        statistics: The time of year statistics for each row.
        envelope_columns: Columns to draw the envelope of.
        envelope_colors: The colours above the maximum and below the minimum of the envelope.
        mean_columns: Columns to draw the long-term mean of.
        show_missing: Whether to shade where values are missing.
        log_y: Whether the y axis is logarithmic.
        ylim: Y axis limits given by the user.

    Returns:
        Legend handles, by label.
    """
    times, starts, ends = intervals
    legend: dict[str, Artist] = {}
    drawn: list[np.ndarray] = []
    envelopes: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    multiple = len(panel) > 1

    def xy(style: PlotStyle, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _step_xy(starts, ends, values) if style in ("step", "bar") else (times, values)

    for column in panel:
        style, color, label = styles[column], colors[column], _label(tf, column)
        values = window[column].cast(pl.Float64).to_numpy()
        drawn.append(values)

        if style == "bar":
            has_value = np.isfinite(values)
            widths = ends[has_value] - starts[has_value]
            ax.bar(starts[has_value], values[has_value], widths, align="edge", color=color, linewidth=0.5, zorder=3)
            legend[label] = Patch(color=color)
        else:
            x, y = xy(style, values)
            marker, linestyle = ("o", "none") if style == "scatter" else ("none", "-")
            (line,) = ax.plot(x, y, color=color, marker=marker, markersize=3, linestyle=linestyle, zorder=3)
            legend[label] = line

        if column in mean_columns:
            mean_label = f"{label} long-term mean" if multiple else "Long-term mean"
            x, y = xy(style, statistics[f"mean_{column}"].to_numpy())
            (line,) = ax.plot(x, y, color=_lighter(color), linestyle="--", linewidth=1.5, zorder=2)
            legend[mean_label] = line
            drawn.append(y)

        if column in envelope_columns:
            upper = statistics[f"max_{column}"].to_numpy()
            lower = statistics[f"min_{column}"].to_numpy()
            x, upper = xy(style, upper)
            _, lower = xy(style, lower)
            envelopes.append((column, x, upper, lower))
            drawn.extend([upper, lower])

    bottom, top = _y_limits(drawn, log_y, ylim)
    if log_y:
        ax.set_yscale("log")
    ax.set_ylim(bottom, top)

    for index, (column, x, upper, lower) in enumerate(envelopes):
        prefix = f"{_label(tf, column)} " if multiple else ""
        if index == 0:
            above, below = envelope_colors
            ax.fill_between(x, upper, top, color=above, linewidth=0, zorder=1)
            ax.fill_between(x, bottom, lower, color=below, linewidth=0, zorder=1)
            legend[f"{prefix}Maximum"] = Patch(color=above)
            legend[f"{prefix}Minimum"] = Patch(color=below)
        else:
            (line,) = ax.plot(x, upper, color=colors[column], linestyle=":", linewidth=1, zorder=2)
            ax.plot(x, lower, color=colors[column], linestyle=":", linewidth=1, zorder=2)
            legend[f"{prefix}maximum and minimum"] = line

    if show_missing:
        missing = window.select(pl.any_horizontal(pl.col(panel).is_null()))[:, 0].to_numpy()
        keys, run_starts, run_ends = _runs(starts, ends, missing)
        spans = [(s, e - s) for s, e in zip(run_starts[keys], run_ends[keys])]
        if spans:
            ax.broken_barh(spans, (0, 1), transform=ax.get_xaxis_transform(), color=MISSING_FILL, zorder=1.5)
            legend["Missing"] = Patch(color=MISSING_FILL)

    ax.set_ylabel(_y_label(tf, panel))
    ax.tick_params(axis="y", which="both", right=True, labelright=True)
    if log_y:
        _format_log_axis(ax)
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    return legend


def _format_log_axis(ax: Axes) -> None:
    """Label a logarithmic y axis with plain numbers (0.5, 1, 10) rather than powers of ten.

    Minor ticks are labelled only when the axis spans less than a decade, as matplotlib does by default.

    Args:
        ax: The axes to format.
    """

    def minor_label(value: float, _: int) -> str:
        bottom, top = ax.get_ylim()
        return f"{value:g}" if np.log10(top / bottom) < 1 else ""

    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(minor_label))


def _flag_colors(count: int) -> list[tuple[float, ...]]:
    """Grey scale colours for flags, from the least to the most severe.

    Args:
        count: The number of flags.

    Returns:
        A colour per flag.
    """
    least, most = np.array(to_rgb(FLAG_LEAST)), np.array(to_rgb(FLAG_MOST))
    fractions = np.linspace(0, 1, count) if count > 1 else np.array([0.5])
    return [tuple(float(c) for c in least + (most - least) * f) for f in fractions]


def _flag_level(df: pl.DataFrame, flag_column: FlagColumn, flags: list[str]) -> np.ndarray:
    """The most severe flag set on each row, as its position in ``flags`` counting from 1, or 0 for none.

    Args:
        df: The rows being plotted.
        flag_column: The flag column.
        flags: Flag names, from the least to the most severe.

    Returns:
        The level of each row.
    """
    level = pl.lit(0)
    for index, flag in enumerate(flags, start=1):
        level = pl.when(flag_column.filter_expr([flag]).fill_null(False)).then(index).otherwise(level)
    return df.select(level.alias("level"))["level"].to_numpy()


def _draw_flag_strip(
    ax: Axes,
    tf: TimeFrame,
    window: pl.DataFrame,
    starts: np.ndarray,
    ends: np.ndarray,
    flag_levels: dict[str, list[str]],
    flag_colors: dict[str, Any],
) -> dict[str, Artist]:
    """Draw a strip with a row per flag column, each value coloured by its most severe flag.

    The key names each flag once when every flag has one colour and every colour one flag; otherwise each entry is
    prefixed with its flag column's label.

    Args:
        ax: The axes to draw on.
        tf: The TimeFrame being plotted.
        window: The rows being plotted.
        starts: Interval starts.
        ends: Interval ends.
        flag_levels: Flag names for each flag column, from the least to the most severe.
        flag_colors: Colours for flags by name; others are on a grey scale of severity.

    Returns:
        The colour key, by label.
    """
    key_entries: list[tuple[str, str, Any]] = []

    for row, (name, flags) in enumerate(flag_levels.items()):
        greys = _flag_colors(len(flags))
        colors = [FLAG_NONE, *(flag_colors.get(flag, grey) for flag, grey in zip(flags, greys))]
        levels = _flag_level(window, tf.get_flag_column(name), flags)
        run_levels, run_starts, run_ends = _runs(starts, ends, levels)
        for level in np.unique(run_levels):
            in_level = run_levels == level
            spans = list(zip(run_starts[in_level], run_ends[in_level] - run_starts[in_level]))
            color = colors[level]
            # The edge keeps runs shorter than a pixel visible
            ax.broken_barh(spans, (row - 0.4, 0.8), facecolors=color, edgecolors=color, linewidth=0.5)
        key_entries.extend((_label(tf, name), flag, color) for flag, color in zip(flags, colors[1:]))

    colors_by_flag: dict[str, set[str]] = {}
    flags_by_color: dict[str, set[str]] = {}
    for _, flag, color in key_entries:
        colors_by_flag.setdefault(flag, set()).add(to_hex(color))
        flags_by_color.setdefault(to_hex(color), set()).add(flag)
    one_to_one = all(len(c) == 1 for c in colors_by_flag.values()) and all(len(f) == 1 for f in flags_by_color.values())

    key: dict[str, Artist] = {"None": Patch(color=FLAG_NONE)}
    for label, flag, color in key_entries:
        name = flag if len(flag_levels) == 1 or one_to_one else f"{label}: {flag}"
        key.setdefault(name, Patch(color=color))

    ax.set_yticks(range(len(flag_levels)), [_label(tf, name) for name in flag_levels])
    ax.set_ylim(len(flag_levels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return key


def _format_time_axis(ax: Axes, x_start: float, x_end: float) -> None:
    """Set the time axis limits and ticks: month initials for windows of a few months to a year

    Args:
        ax: The bottom axes, sharing its time axis with the others.
        x_start: Start of the axis, as a matplotlib date number.
        x_end: End of the axis, as a matplotlib date number.
    """
    ax.set_xlim(x_start, x_end)
    if MONTH_AXIS_DAYS[0] <= x_end - x_start <= MONTH_AXIS_DAYS[1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(NullFormatter())
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=16))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: f"{mdates.num2date(x):%b}"[0]))
        ax.tick_params(axis="x", which="minor", length=0)
    else:
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _period_label(first: int, last: int) -> str:
    """The years covered by the window, e.g. ``2025`` or ``2025/2026``.

    Args:
        first: First year in the window.
        last: Last year in the window.

    Returns:
        The label.
    """
    if first == last:
        return str(first)
    if last == first + 1:
        return f"{first}/{last}"
    return f"{first}-{last}"
