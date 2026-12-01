# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scalar TS6 evaluation matching the MODFLOW 6.6.2 list-stress manager."""

from dataclasses import dataclass

import numpy as np


_TIME_RELATIVE_TOLERANCE = 100. * np.finfo(np.float64).eps
_NO_SERIES_VALUE = 3.e30


def _mf6_same_time(*, first, second):
    """Use the symmetric comparison from MF6 MathUtil.is_close.

    :param first: One simulation time.
    :param second: The time against which it is compared.
    """
    return abs(first - second) <= _TIME_RELATIVE_TOLERANCE * max(abs(first), abs(second))


@dataclass(frozen=True)
class MF6ScalarSeries:
    """One name in an MF6 TS6 input file, with scaled observations.

    :param name: Case-insensitive series identifier.
    :param method: STEPWISE, LINEAR or LINEAREND.
    :param times: Increasing observation times in model time units.
    :param values: Values after applying the declared scale factor.
    """

    name: str
    method: str
    times: np.ndarray
    values: np.ndarray

    def value(self, *, start, end):
        """Return the MF6 value for one prescribed solver timestep.

        :param start: Beginning of the timestep in model time units.
        :param end: End of the timestep in model time units.
        :raises ValueError: If MF6 requires data beyond the supplied series.
        """
        times, values = self.times, self.values
        if not np.isfinite(start) or not np.isfinite(end) or end < start:
            raise ValueError('TS6 requires finite, ordered timestep endpoints')
        if self.method == 'LINEAREND' or _mf6_same_time(first=start, second=end):
            query = end if self.method == 'LINEAREND' else start
            if _mf6_same_time(first=query, second=times[0]):
                return float(values[0])
            if _mf6_same_time(first=query, second=times[-1]):
                return float(values[-1])
            if query < times[0] or (query > times[-1] and self.method != 'STEPWISE'):
                raise ValueError(f'TS6 {self.name}: no interpolation data at {query:g}')
            if self.method == 'STEPWISE':
                return float(values[np.searchsorted(times, query, side='right') - 1])
            return float(np.interp(query, times, values))

        # Ordinary list-stress packages use TsManager without end extension.
        # MF6 integrates from the latest node preceding the start time. When
        # no such node exists, get_integrated_value returns its initialized zero.
        if start < times[0] and not _mf6_same_time(first=start, second=times[0]):
            return 0.
        if end > times[-1] and not _mf6_same_time(first=end, second=times[-1]):
            raise ValueError(f'TS6 {self.name}: no integration data through {end:g}')
        low = max(start, float(times[0]))
        high = min(end, float(times[-1]))
        if high <= low:
            return 0.
        first = max(0, int(np.searchsorted(times, low, side='right')) - 1)
        last = int(np.searchsorted(times, high, side='left'))
        left = np.maximum(times[first:last], low)
        right = np.minimum(times[first + 1:last + 1], high)
        value = values[first:last]
        if self.method == 'LINEAR':
            slopes = np.diff(values[first:last + 1]) / np.diff(times[first:last + 1])
            midpoints = left + 0.5 * (right - left)
            value = value + slopes * (midpoints - times[first:last])
        return float(np.dot(right - left, value) / (end - start))


def _attribute_values(*, package, name):
    """Extract the first (and only) FloPy TS6 attribute record.

    :param package: FloPy TS6 child package.
    :param name: FloPy record attribute name.
    """
    field = getattr(package, name, None)
    records = None if field is None else field.get_data()
    return () if records is None or not len(records) else tuple(records[0])


def scalar_series(*, package):
    """Read all named scalar series attached to one MF6 boundary package.

    :param package: FloPy stress package with optional TS6 child packages.
    :return: Lower-case series names mapped to their scaled observations.
    """
    group = getattr(package, 'ts', None)
    result = {}
    for child in (() if group is None else group._packages):
        names = _attribute_values(package=child, name='time_series_namerecord')
        methods = _attribute_values(package=child, name='interpolation_methodrecord')
        uniform_method = _attribute_values(package=child, name='interpolation_methodrecord_single')
        if uniform_method:
            methods = uniform_method * len(names)
        factors = _attribute_values(package=child, name='sfacrecord')
        uniform_factor = _attribute_values(package=child, name='sfacrecord_single')
        if uniform_factor:
            factors = uniform_factor * len(names)
        if not factors:
            factors = (1.,) * len(names)
        if not names or len(methods) != len(names) or len(factors) != len(names):
            raise ValueError(f'TS6 {child.filename}: incomplete names, methods or scale factors')
        records = child.timeseries.get_data()
        if records is None or len(records.dtype.names) != len(names) + 1:
            raise ValueError(f'TS6 {child.filename}: missing observation fields')
        times = np.asarray(records[records.dtype.names[0]], dtype=np.float64)
        for field, name, method, factor in zip(records.dtype.names[1:], names, methods, factors, strict=True):
            key = str(name).lower()
            method = str(method).upper()
            if key in result or method not in {'STEPWISE', 'LINEAR', 'LINEAREND'}:
                raise ValueError(f'TS6 {child.filename}: duplicate name or invalid method for {name!r}')
            values = np.asarray(records[field], dtype=np.float64)
            available = values != _NO_SERIES_VALUE
            observation_times = times[available]
            observation_values = values[available] * float(factor)
            if (not len(observation_times) or not np.isfinite(observation_times).all()
                    or not np.isfinite(observation_values).all() or np.any(np.diff(observation_times) <= 0.)):
                raise ValueError(f'TS6 {child.filename}: {name!r} needs finite, increasing observations')
            result[key] = MF6ScalarSeries(name=key, method=method,
                times=observation_times, values=observation_values)
    return result


def validate_list_rate_names(*, package):
    """Check authored numerical list fields before trusting FloPy's numeric coercion.

    An undeclared TS6 name containing digits can otherwise reach the solver as a
    valid floating-point number. Binary external lists already contain numbers.

    :param package: Disk-backed structured-grid stress package loaded by FloPy.
    :return: None.
    """
    from pathlib import Path
    import shlex

    children = package.ts._packages
    if not children:
        return
    names = {
        str(name).lower() for child in children
        for name in _attribute_values(package=child, name="time_series_namerecord")
    }
    count = {"wel": 1, "rch": 1, "chd": 1, "drn": 2, "ghb": 2, "riv": 3}[package.package_type]
    source = Path(package.get_file_path())
    auxiliary = package.auxiliary.get_data()
    if auxiliary is not None:
        count += len(auxiliary[0]) - 1
    external = set()

    def check_record(*, words, origin, line_number):
        """Verify the numerical fields following the structured cell indices.

        :param words: Tokenized input record.
        :param origin: File containing the record.
        :param line_number: One-based line number.
        :return: None.
        """
        for token in words[3:3 + count]:
            if token.lower() not in names:
                try:
                    float(token.lower().replace("d", "e"))
                except ValueError as error:
                    raise ValueError(f"{package.package_name}: undefined TS6 name {token!r} "
                                     f"in {origin.name} line {line_number}") from error

    def records(*, path):
        """Read list tokens, preserving quoted names and removing MF6 comments.

        :param path: Source text.
        :return: Iterator over numbered token lists.
        """
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, start=1):
                content = line.partition("#")[0].partition("!")[0].strip()
                if content:
                    words = shlex.split(content) if "'" in content or '"' in content else content.split()
                    yield number, words

    in_period = False
    for line_number, words in records(path=source):
        keyword = words[0].upper()
        if keyword == "BEGIN":
            in_period = len(words) > 1 and words[1].upper() == "PERIOD"
            continue
        if keyword == "END":
            in_period = False
        elif in_period and keyword == "OPEN/CLOSE":
            data_file = Path(package.model_or_sim.model_ws) / words[1]
            if data_file in external or "(BINARY)" in (word.upper() for word in words[2:]):
                continue
            external.add(data_file)
            for index, fields in records(path=data_file):
                check_record(words=fields, origin=data_file, line_number=index)
        elif in_period:
            check_record(words=words, origin=source, line_number=line_number)
