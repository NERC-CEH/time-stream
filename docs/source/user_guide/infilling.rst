.. _infilling:

===========
Infilling
===========

.. rst-class:: lead

    Missing data happens. Fill the gaps with precision and care.

Why use Time-Stream?
====================

It is inevitable that real-world monitoring data has gaps, whether that's from: communications outages,
sensor swaps or power cuts. With **Time-Stream**, you can fill those missing values with a robust
infilling procedure that benefits from deep knowledge of the time properties of your data.

One-liner
---------

With **Time-Stream** you state intent, not mechanics:

.. code-block:: python

    tf.infill("linear", "flow", max_gap_size=3)

That's it, a single line with clear intent: "I want to use the *linear* infill method on my *flow* data,
but only for *gaps* ≤ 3 steps".

Complex example
---------------

Let's take our example 15-minute river flow data that contains a few short outages. You might want to:

- Fill only gaps up to 3 consecutive steps (≤45 minutes).
- Use `linear interpolation
  <https://docs.scipy.org/doc/scipy/tutorial/interpolate/1D.html#piecewise-linear-interpolation>`_ to infill tiny gaps
  (1 step) and a more complex interpolator (e.g. `PCHIP
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html>`_) for ≥2 step gaps.

**Input:**

An example 15-minute river flow dataset, from 10 January 2024 to the end of 2025, including some missing data.

.. jupyter-execute::
   :hide-code:

   from examples import aggregation

   aggregation.sample_data()

**Code:**

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:time_stream_example]
    :end-before: [end:time_stream_example]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.time_stream_example()

Key benefits
------------

- **Conservative**: You set the rules; the library enforces them.
- **Time aware**: Honours the resolution and periodicity properties of your data.
- **Simple code**: One call conveys the method, scope, and policy.

In more detail
==============

The :meth:`~time_stream.TimeFrame.infill` method is the entry point for infilling your
timeseries data in **Time-Stream**. There are various infill methods available; from using alternative data from
another source, to delegating to well established methods from the `SciPy data science library
<https://docs.scipy.org/doc/scipy/reference/interpolate.html>`_. All methods are combined with the time-integrity
of your **TimeFrame**.

Let's look at the method in more detail:

.. automethod:: time_stream.TimeFrame.infill
   :no-index:

Infill methods
--------------

The ``infill_method`` parameter lets you choose how missing values are estimated by passing a method name as a string.
Each method has its strengths, depending on your data. The currently available methods are:

Alternative data methods
~~~~~~~~~~~~~~~~~~~~~~~~

``alt_data``
^^^^^^^^^^^^
:class:`time_stream.infill.AltData`

    **What it does:** Infills from an alternative source - either another column in your TimeFrame
    or a separate DataFrame - applying a single fixed correction factor across the entire column.

    **When to use:**
        - When you have a secondary data source that can stand in for missing values, such as a nearby gauge or a
          modelled estimate
        - When the relationship between your primary and secondary data is stable and you know (or can estimate) the
          scaling - for example, a nearby gauge that consistently reads 10% higher.

    **Additional args:**
        ``alt_data_column``: The name of the column providing the alternative data.

        ``correction_factor``: An optional multiplier to apply to the alternative data (default: 1.0).

        ``alt_df``: A separate Polars DataFrame containing the alternative data. If omitted, the
        column is taken from the current TimeFrame.

    **Example usage:**

        ``tf_filled = tf.infill("alt_data", "flow", alt_data_column="flow_model", alt_df=model_df)``

    See :ref:`alt_data_examples` for a worked example.

``alt_data_dynamic``
^^^^^^^^^^^^^^^^^^^^
:class:`time_stream.infill.AltDataDynamic`

    **What it does:** Like ``alt_data``, but instead of a fixed correction factor it *calculates*
    one per gap from the data surrounding it. For each contiguous gap, a time window is defined
    around the gap and the correction factor is computed as the ratio of the primary data to the
    alternative data within that window. The alternative data for the missing interval is then
    scaled by this local factor.

    **When to use:**
        - When you have a secondary data source that can stand in for missing values, such as a nearby gauge or a
          modelled estimate
        - When the relationship between the primary and secondary data varies over time and you want the correction to
          adapt to each gap's local context rather than applying a single global value.

    **Additional args:**
        ``alt_data_column``: The name of the column providing the alternative data.

        ``alt_df``: A separate Polars DataFrame containing the alternative data. If omitted, the column is taken
        from the current TimeFrame.

        ``window_size``: A period around the missing data to be used to calculate the correction factor,
        as an ISO 8601 duration string, a :class:`isoperiod.Period`, or a :class:`datetime.timedelta`.

        ``window_side``: Optional. By default, windows on both sides of the missing data are used to infill.
        If "left", only data to left of missing data is used to infill. If "right", only data to right of
        missing data is used to infill.

        ``min_threshold``: Minimum number of datapoints to use to calculate the correction factor.

        ``max_threshold``: Maximum number of datapoints to use to calculate the correction factor.

    **Example usage:**

    .. code-block:: python

        tf_filled = tf.infill(
            "alt_data_dynamic",
            "flow",
            alt_data_column="flow_model",
            alt_df=model_df,
            window_size="P3D",
            min_threshold=2,
            max_threshold=4,
            window_side="left",
        )

    See :ref:`alt_data_dynamic_examples` for worked examples covering thresholds, one-sided windows,
    and window size formats.

Polynomial interpolation
~~~~~~~~~~~~~~~~~~~~~~~~

``linear``
^^^^^^^^^^
:class:`time_stream.infill.LinearInterpolation`

    **What it does:** Straight-line interpolation between neighbouring known points.

    **When to use:** Simple and neutral; best for short gaps where the underlying signal is
    unlikely to curve significantly.

    **Additional args:** None.

    **Example usage:** ``tf_filled = tf.infill("linear", "flow", max_gap_size=3)``

``quadratic``
^^^^^^^^^^^^^
:class:`time_stream.infill.QuadraticInterpolation`

    **What it does:** Second-order polynomial curve through neighbouring known points.

    **When to use:** Captures gentle curvature; suitable when changes are not strictly linear
    but you do not need a high-order fit.

    **Additional args:** None.

    **Example usage:** ``tf_filled = tf.infill("quadratic", "flow", max_gap_size=3)``

``cubic``
^^^^^^^^^
:class:`time_stream.infill.CubicInterpolation`

    **What it does:** Third-order polynomial curve through neighbouring known points.

    **When to use:** Produces smooth transitions; can be useful for variables with cyclical
    patterns or gradually changing curvature.

    **Additional args:** None.

    **Example usage:** ``tf_filled = tf.infill("cubic", "flow", max_gap_size=3)``

``bspline``
^^^^^^^^^^^
:class:`time_stream.infill.BSplineInterpolation`

    **What it does:** B-spline interpolation with a configurable polynomial order.

    **When to use:** When you want full control over the interpolation order. The other
    polynomial methods (linear, quadratic, cubic) are convenience wrappers around this.

    **Additional args:**
        ``order``: Order of the B-spline (1-5, where 1=linear, 2=quadratic, 3=cubic).

    **Example usage:** ``tf_filled = tf.infill("bspline", "flow", max_gap_size=3, order=4)``

Shape-preserving methods
~~~~~~~~~~~~~~~~~~~~~~~~

``pchip``
^^^^^^^^^
:class:`time_stream.infill.PchipInterpolation`

    **What it does:** Piecewise Cubic Hermite Interpolating Polynomial.

    **When to use:** Preserves monotonicity and avoids overshoot; can help to avoid unrealistic
    fluctuations between known values. A good default when you want a smooth curve that respects
    the shape of your data.

    **Additional args:** None.

    **Example usage:** ``tf_filled = tf.infill("pchip", "flow", max_gap_size=3)``

``akima``
^^^^^^^^^
:class:`time_stream.infill.AkimaInterpolation`

    **What it does:** Akima spline - a smooth curve fit that reduces oscillations near outliers.

    **When to use:** Best for data with significant local variations and potential outliers,
    where standard cubic interpolation might overshoot.

    **Additional args:** None.

    **Example usage:** ``tf_filled = tf.infill("akima", "flow", max_gap_size=5)``

Fixed value
~~~~~~~~~~~

``fixed_value``
^^^^^^^^^^^^^^^
:class:`time_stream.infill.FixedValue`

    **What it does:** Fills every missing value with a value you choose.

    **When to use:** When the true value in a gap is known, such as shortwave radiation, which is zero at night.
    It doesn't look at surrounding data, so gaps at the start and end of the series are filled too.

    **Additional args:**
        ``value``: The value to fill with. It must fit the column's data type: ``0.5`` cannot fill an integer column.

    **Example usage:** ``tf_filled = tf.infill("fixed_value", "radiation", value=0)``

.. note::

   All methods honour the maximum gap limit: they will only fill runs of missing values up to your chosen length,
   leaving longer gaps as NaN.

.. note::

    For infill methods using interpolation techniques, NaN values at the very beginning and very end of a timeseries
    will remain NaN; there is no pre- or post- data to constrain the infilling method. ``fixed_value`` needs no
    surrounding data, so it fills these too.

Column selection
----------------

The ``column_name`` parameter lets you specify which column to infill; only this column will be used by the infill
function.


Observation interval
--------------------

The ``observation_interval`` parameter lets you specify an observation interval to restrict infilling
to a **specific time window**. This is useful when:

- You only want to work with a subset of data (e.g. one hydrological year).
- You want to fill recent gaps without touching the historical record.
- You need to use different methods for different parts of your timeseries.

Example:

.. code-block:: python

   from datetime import datetime

   tf_recent = tf.infill(
       "linear",
       "flow",
       observation_interval=(datetime(2024, 1, 1), datetime(2024, 12, 31)),
   )

This will only attempt infilling **between January to December 2024**; gaps outside that interval remain untouched.

Max gap size
------------

Use the ``max_gap_size`` parameter to prevent **over-eager interpolation**. Only gaps less than this
(measured in consecutive missing **steps**) will be infilled.

Example:

.. code-block:: python

   # Fill single-step gaps only (≤ 15 minutes at 15-min resolution)
   tf1 = tf.infill("linear", "flow", max_gap_size=1)

   # Fill gaps up to 2 steps (≤ 30 minutes)
   tf2 = tf.infill("akima", "flow", max_gap_size=2)

.. note::

   The definition of "gap size" depends on the **TimeFrame resolution**.
   At 15-minute resolution, ``max_gap_size=2`` = 30 minutes; at daily resolution,
   ``max_gap_size=2`` = 2 days.

Infill mask
-----------

Use the ``infill_mask`` parameter to limit the infill to specific **time steps you choose**. It is a Polars DataFrame
of the time column and one Boolean column, ``True`` where infilling is allowed. Its times must match your TimeFrame's
resolution, offset and periodicity. It works with every infill method.

For example, shortwave radiation is zero at night, so night-time gaps can be filled with ``0`` while daytime gaps are
left alone.

**Input:**

A 3-hourly radiation series with gaps at 03:00 and 21:00 (night) and 12:00 (day):

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.infill_mask_data()

**Code:**

Here night is taken as before 06:00 or after 18:00:

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:infill_mask_infill]
    :end-before: [end:infill_mask_infill]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.infill_mask_infill()

The night-time gaps are filled with ``0``, including the one at the end of the series. The 12:00 gap is left null.

.. note::

   Time steps where the mask is null, or that are missing from the mask, are **not** infilled.

   ``max_gap_size`` measures the whole gap, not just the part the mask allows. With ``max_gap_size=4``, a 10-step gap
   with 3 night-time steps is not infilled.

Flagging infilled values
------------------------

When :meth:`~time_stream.TimeFrame.infill` replaces a null value with an interpolated one, you
often want a record of which rows were touched. Pass ``flag_params=(flag_column_name, flag_value)``
and **Time-Stream** will add the given flag to every row that went from null to non-null during
the infill. The flag column must already exist - see :doc:`flagging` for how to create one.

**Code:**

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:flagged_infill]
    :end-before: [end:flagged_infill]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.flagged_infill()

Only rows whose value changed from null to non-null are flagged; rows that were already populated,
or that remain null because the gap exceeded ``max_gap_size``, are left untouched.

Missing time steps
------------------

A gap is not always a null value - the rows themselves can be absent from your data. Before infilling,
:meth:`~time_stream.TimeFrame.infill` pads the timeseries, so missing time steps are added to the result and
then filled just like nulls. The returned :class:`~time_stream.TimeFrame` can therefore hold more rows than
the one you called it on.

**Input:**

An hourly series where the 02:00 and 03:00 rows are missing altogether, and the 05:00 value is null:

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.missing_rows_data()

**Code:**

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:missing_rows_infill]
    :end-before: [end:missing_rows_infill]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.missing_rows_infill()

Both kinds of gap are treated the same way: the added rows and the existing null are infilled, and each is
flagged as ``INFILLED`` (bit value 1). Padding leaves the added rows null in every other column, but flag
columns are initialised to their empty value - ``0`` for a bitwise system - so flagging works on them.

Examples
========

.. _alt_data_examples:

Alternative data infilling
--------------------------

The ``"alt_data"`` infill method allows you to fill missing values in a column using data from an alternative source.

You can specify the alternative data in two ways:

1.  **From a column within the same TimeFrame**: If the alternative data is already present as a column in your
    current :class:`~time_stream.TimeFrame` object, you can directly reference it.
2.  **From a separate DataFrame**: You can provide an entirely separate
    Polars DataFrame containing the alternative data.

In both cases, you can also apply a ``correction_factor`` to the alternative data before it's used for infilling.

Infilling from a separate DataFrame
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let's say you have a primary dataset with missing "flow" values, and a separate ``alt_df`` holding a second example
flow dataset, which can be used to infill these gaps. The second dataset runs about a quarter higher, so a
``correction_factor`` of 0.8 scales it down.

**Input:**

.. tab-set::
    :class: outline padded-tabs

    .. tab-item:: Main Data

        .. jupyter-execute::
            :hide-code:

            from examples import infilling

            infilling.main_data()

    .. tab-item:: Alternative Data

        .. jupyter-execute::
            :hide-code:

            from examples import infilling

            infilling.alt_data()

**Code:**

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:alt_data_infill]
    :end-before: [end:alt_data_infill]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.alt_data_infill()

.. _alt_data_dynamic_examples:

Alternative data dynamic infilling
-----------------------------------

The ``"alt_data_dynamic"`` infill method computes a correction factor from data surrounding each gap,
rather than applying a fixed correction factor upfront.

Basic usage
~~~~~~~~~~~

**Code:**

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:alt_data_dynamic_infill]
    :end-before: [end:alt_data_dynamic_infill]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.alt_data_dynamic_infill()

Using thresholds
~~~~~~~~~~~~~~~~

Use ``min_threshold`` and ``max_threshold`` to control how many data points are used when computing
the correction factor. ``min_threshold`` ensures enough data is available before infilling; ``max_threshold``
caps the window so that only the data nearest the gap is used.

**Code:**

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:alt_data_dynamic_infill_with_thresholds]
    :end-before: [end:alt_data_dynamic_infill_with_thresholds]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.alt_data_dynamic_infill_with_thresholds()

One-sided windows
~~~~~~~~~~~~~~~~~

By default the correction factor is computed from data on both sides of a gap. Use ``window_side``
to restrict it to one side only - useful when data quality or availability differs on either side.

**Code:**

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:alt_data_dynamic_infill_one_sided]
    :end-before: [end:alt_data_dynamic_infill_one_sided]
    :dedent:

**Output:**

.. jupyter-execute::
    :hide-code:

    from examples import infilling

    infilling.alt_data_dynamic_infill_one_sided()

Specifying window size
~~~~~~~~~~~~~~~~~~~~~~

``window_size`` accepts an ISO 8601 duration string, a :class:`isoperiod.Period`, or a
:class:`datetime.timedelta` - all three are equivalent:

.. literalinclude:: ../examples/infilling.py
    :language: python
    :start-after: [start:alt_data_dynamic_window_size_formats]
    :end-before: [end:alt_data_dynamic_window_size_formats]
    :dedent:

Visualisation of interpolation methods
=======================================

A quick visualisation of the results from the different interpolation infill methods is sometimes useful. However,
bear in mind that this is a very simplistic example and the correct method to use is dependent on your data.
You should do your research into which is most appropriate.

.. jupyter-execute::
   :hide-code:

   from examples import infilling

   infilling.all_infills()

.. plot:: examples/infilling.py plot_all_infills

API reference
=============

.. autosummary::

    ~time_stream.infill
    ~time_stream.TimeFrame.infill
