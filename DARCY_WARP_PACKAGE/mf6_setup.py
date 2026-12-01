# SPDX-License-Identifier: AGPL-3.0-or-later
"""Portable DarcyWarp setup files compiled from structured MF6 workspaces."""

from collections import OrderedDict
from contextlib import closing, contextmanager
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4
import io
import json
import os
import sqlite3
import zlib

import numpy as np


_FORMAT_VERSION = 1
_APPLICATION_ID = 0x44575250  # DWRP
_CACHED_VALUES = 32
_STATIC_ARRAYS = ('interfaces', 'active', 'initial', 'kx', 'ky', 'kz',
                  'cell_type', 'ss', 'sy', 'pass_through')


def resolved_path(*, path):
    """Expand user-relative paths and resolve them against the current directory.

    :param path: Filesystem path supplied by the caller.
    :return: Absolute path suitable for SQLite URIs and run identities.
    """
    return Path(path).expanduser().resolve()


def _json_default(value):
    """Convert NumPy scalars used by boundary records to Python scalars.

    :param value: A JSON value the standard encoder cannot handle.
    :return: Equivalent Python scalar.
    """
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot store {type(value).__name__} in a DarcyWarp setup')


def _json_bytes(value):
    """Encode one JSON payload with exact double-precision round trips.

    :param value: Setup metadata or boundary inputs.
    :return: UTF-8 JSON bytes.
    """
    return json.dumps(value, allow_nan=False, separators=(',', ':'), default=_json_default).encode()


def _tuples(value):
    """Restore nested boundary records using their immutable tuple representation.

    :param value: JSON data containing nested sequences and scalars.
    :return: Same data with lists converted to tuples.
    """
    if isinstance(value, list):
        return tuple(_tuples(value=entry) for entry in value)
    return value


def _encoded_value(*, value):
    """Encode one input identically for compilation and workspace identity.

    :param value: Array or JSON-compatible physical field.
    :return: Storage kind, uncompressed bytes and binary digest.
    """
    if isinstance(value, np.ndarray):
        buffer = io.BytesIO()
        np.save(buffer, value, allow_pickle=False)
        kind, raw = 'array', buffer.getvalue()
    else:
        kind, raw = 'json', _json_bytes(value=value)
    digest = sha256(kind.encode())
    digest.update(raw)
    return kind, raw, digest.digest()


class _InputDigests:
    """Hash original imported values without compressing or storing a second model."""

    def write(self, *, value):
        """Return the content key used by the prepared forcing schema.

        :param value: Translated physical input.
        :return: Hexadecimal input digest.
        """
        return _encoded_value(value=value)[2].hex()


class _SetupValues:
    """Store deduplicated arrays and boundary records as bounded-size values."""

    def __init__(self, *, database):
        self.database = database
        self.cache = OrderedDict()

    def write(self, *, value):
        """Store one immutable value by content, retaining exact array dtypes.

        :param value: A NumPy array or a JSON-compatible boundary record.
        :return: Content identifier.
        """
        kind, raw, key = _encoded_value(value=value)
        if key not in self.cache and self.database.execute(
                'SELECT 1 FROM values_by_digest WHERE digest = ?', (key,)).fetchone() is None:
            self.database.execute('INSERT INTO values_by_digest VALUES (?, ?, ?)',
                                  (key, kind, zlib.compress(raw, level=1)))
        self._remember(key=key, value=None)
        return key.hex()

    def _remember(self, *, key, value):
        """Bound recent values retained during sequential I/O.

        :param key: Binary content identifier.
        :param value: Recently accessed value.
        :return: None.
        """
        self.cache[key] = value
        self.cache.move_to_end(key)
        if len(self.cache) > _CACHED_VALUES:
            self.cache.popitem(last=False)

    def read(self, *, digest):
        """Decode one immutable forcing or static array.

        :param digest: Hexadecimal content identifier.
        :return: Read-only NumPy array or an immutable record.
        """
        key = bytes.fromhex(digest)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        record = self.database.execute(
            'SELECT kind, payload FROM values_by_digest WHERE digest = ?', (key,)).fetchone()
        if record is None:
            raise ValueError('DarcyWarp setup is missing a referenced input')
        kind, payload = record
        raw = zlib.decompress(payload)
        if sha256(kind.encode() + raw).digest() != key:
            raise ValueError('DarcyWarp setup input failed its content checksum')
        if kind == 'array':
            value = np.load(io.BytesIO(raw), allow_pickle=False)
            value.setflags(write=False)
        elif kind == 'json':
            value = _tuples(value=json.loads(raw))
        else:
            raise ValueError(f'Unknown DarcyWarp setup input encoding {kind!r}')
        self._remember(key=key, value=value)
        return value


def _network_spec(*, network):
    """Encode SFR reach geometry and ordered connectivity.

    :param network: Validated SFR network.
    :return: JSON-compatible network description.
    """
    return dict(reaches=[asdict(reach) for reach in network.reaches],
                connections=[(source, target, fraction)
                             for target, incoming in enumerate(network.predecessors)
                             for source, fraction, diversion in incoming if diversion < 0],
                diversions=network.diversions)


def _read_network(*, spec):
    """Recreate one SFR network shared by all forcing records for its package.

    :param spec: Stored geometry and directed edges.
    :return: Validated native SFR network.
    """
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork

    reaches = [Reach(**{key: _tuples(value=value) for key, value in entry.items()})
               for entry in spec['reaches']]
    return SFRNetwork(reaches=reaches, connections=spec['connections'], diversions=spec['diversions'])


def _write_forcing(*, values, forcing):
    """Encode a translated forcing record with shared static inputs.

    :param values: Setup value store.
    :param forcing: Native solver arguments for one timestep.
    :return: Compact references to stored inputs.
    """
    groundwater = {key: values.write(value=value) if value is not None else None
                   for key, value in forcing.items() if key != 'sfr_packages'}
    channels = [{field.name: values.write(value=getattr(package, field.name))
                 for field in fields(package)
                 if field.name not in {'network', 'previous', 'timestep', 'routing_backend'}
                 and getattr(package, field.name) is not None}
                for package in forcing['sfr_packages']]
    return dict(groundwater=groundwater, channels=channels)


def _physical_header(*, model, schedules, values, ignore_inactive_boundaries):
    """Describe static physical inputs independently of their source path.

    :param model: Imported groundwater geometry and physical properties.
    :param schedules: Original package definitions and channel geometry.
    :param values: Content-addressed value writer.
    :param ignore_inactive_boundaries: Excluded-cell import policy.
    :return: Metadata common to raw and prepared inputs.
    """
    static = {name: values.write(value=getattr(model, name))
              for name in _STATIC_ARRAYS if getattr(model, name) is not None}
    packages = [dict(package_type=package.package_type, package_name=package.package_name)
                for package in model.packages]
    channels = [dict(network=_network_spec(network=controls['network']), storage_weight=controls['storage_weight'])
                for package, _, controls in schedules if package.package_type == 'sfr']
    return dict(name=model.name, shape=model.shape, dx=model.dx, dy=model.dy,
                    length_units=model.length_units, time_units=model.time_units,
                    newton_under_relaxation=model.newton_under_relaxation,
                    periods=[(transient, lengths.tolist()) for transient, lengths in model.periods],
                    arrays=static, packages=packages, channels=channels,
                    ignore_inactive_boundaries=ignore_inactive_boundaries)


def _forcing_records(*, model, schedules, values, ignore_inactive_boundaries):
    """Translate the complete authored forcing and time grid.

    :param model: Imported physical grid.
    :param schedules: Parsed package inputs, including resolved external fields.
    :param values: Content-addressed value writer.
    :param ignore_inactive_boundaries: Excluded-cell policy.
    :return: Iterator of period, step, encoded input identifiers and diagnostics.
    """
    from DARCY_WARP_PACKAGE.mf6_import import _has_timestep_forcing, _stress_period

    elapsed = 0.
    for kper, (transient, lengths) in enumerate(model.periods):
        varying = _has_timestep_forcing(model=model, schedules=schedules, kper=kper)
        for kstp, length in enumerate(lengths):
            end = elapsed + float(length)
            if not kstp or varying:
                diagnostics = {}
                forcing = _stress_period(model=model, schedules=schedules, kper=kper,
                    ignore_inactive_boundaries=ignore_inactive_boundaries, diagnostics=diagnostics,
                    time_window=(elapsed, end))
                inputs = _write_forcing(values=values, forcing=forcing)
                encoded = _json_bytes(value=inputs)
            yield kper, kstp, encoded, diagnostics
            elapsed = end


def _physical_digest(*, metadata, records):
    """Hash the physical schema and the ordered forcing content identifiers.

    :param metadata: Static setup metadata, including referenced array hashes.
    :param records: Ordered period, step and forcing content references.
    :return: Versioned SHA-256 identity shared by equivalent imports.
    """
    header = dict(metadata)
    for key in ("id", "backtracking", "outer_dvclose", "gross_budget_version"):
        header.pop(key, None)
    digest = sha256(b"DarcyWarp physical inputs v1\0")
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    for period, step, inputs in records:
        digest.update(_json_bytes(value=[period, step]))
        digest.update(sha256(inputs).digest())
    return "sha256-v1:" + digest.hexdigest()


def workspace_physical_id(*, model, schedules, ignore_inactive_boundaries):
    """Identify the resolved inputs through the same schema used by the compiler.

    :param model: Validated imported model.
    :param schedules: Original parsed forcing schedules.
    :param ignore_inactive_boundaries: Explicit excluded-cell policy.
    :return: Location-independent physical identity.
    """
    values = _InputDigests()
    args = dict(model=model, schedules=schedules, values=values,
                ignore_inactive_boundaries=ignore_inactive_boundaries)
    return _physical_digest(metadata=_physical_header(**args),
                            records=((period, step, encoded) for period, step, encoded, _ in _forcing_records(**args)))


def _write_setup(*, database, model, schedules, backtracking, ignore_inactive_boundaries, outer_dvclose=None):
    """Compile model geometry and forcing over the original MF6 timeline.

    :param database: New setup database.
    :param model: Validated MF6 model.
    :param schedules: Translated package schedules.
    :param outer_dvclose: IMS nonlinear head-change tolerance in model length units.
    :param backtracking: Native IMS backtracking controls, if specified.
    :param ignore_inactive_boundaries: Explicit import-time repair for invalid list entries.
    :return: Number of compiled timesteps.
    """
    database.executescript(f'''
        PRAGMA application_id = {_APPLICATION_ID};
        PRAGMA user_version = {_FORMAT_VERSION};
        CREATE TABLE setup (metadata BLOB NOT NULL);
        CREATE TABLE values_by_digest (digest BLOB PRIMARY KEY, kind TEXT NOT NULL, payload BLOB NOT NULL);
        CREATE TABLE forcing (id INTEGER PRIMARY KEY, inputs BLOB NOT NULL UNIQUE);
        CREATE TABLE steps (
            period INTEGER NOT NULL, step INTEGER NOT NULL, forcing_id INTEGER NOT NULL,
            diagnostics BLOB NOT NULL, PRIMARY KEY (period, step)
        ) WITHOUT ROWID;
    ''')
    values = _SetupValues(database=database)
    metadata = _physical_header(model=model, schedules=schedules, values=values,
                                ignore_inactive_boundaries=ignore_inactive_boundaries)
    metadata.update(id=uuid4().hex, backtracking=backtracking, outer_dvclose=outer_dvclose, gross_budget_version=1)
    database.execute('INSERT INTO setup VALUES (?)', (_json_bytes(value=metadata),))
    count = 0
    previous_encoded = None
    for kper, kstp, encoded, diagnostics in _forcing_records(
            model=model, schedules=schedules, values=values, ignore_inactive_boundaries=ignore_inactive_boundaries):
        if not kstp or encoded is not previous_encoded:
            database.execute('INSERT INTO forcing (inputs) VALUES (?) ON CONFLICT(inputs) DO NOTHING', (encoded,))
            forcing_id, = database.execute('SELECT id FROM forcing WHERE inputs = ?', (encoded,)).fetchone()
        previous_encoded = encoded
        database.execute('INSERT INTO steps VALUES (?, ?, ?, ?)',
                         (kper, kstp, forcing_id, _json_bytes(value=diagnostics)))
        count += 1
    database.commit()
    return count


def prepare_mf6_setup(*, model_directory, setup_file, overwrite=False, ignore_inactive_boundaries=False):
    """Compile an MF6 workspace into a self-contained DarcyWarp setup file.

    The setup is an explicit snapshot. Recompile it after changing MF6 input
    files. Compilation resolves stress inheritance, array multipliers and
    scalar time series for the original timestep sequence.

    :param model_directory: MF6 input directory containing mfsim.nam.
    :param setup_file: Destination for the permanent DarcyWarp setup.
    :param overwrite: Replace an existing setup after successful compilation.
    :param ignore_inactive_boundaries: Explicitly omit invalid excluded-cell list entries.
    :return: Setup path, compilation wall time, stored timesteps and file size.
    """
    from DARCY_WARP_PACKAGE.mf6_import import _mf6_backtracking, _mf6_outer_dvclose, _schedules, import_simulation, load_mf6_workspace

    started = perf_counter()
    path = resolved_path(path=setup_file)
    if not overwrite and path.exists():
        raise FileExistsError(path)
    if path.suffix.lower() != '.dw':
        raise ValueError('Use a .dw extension for a DarcyWarp setup file')
    path.parent.mkdir(parents=True, exist_ok=True)
    simulation = load_mf6_workspace(directory=resolved_path(path=model_directory))
    model = import_simulation(simulation=simulation)
    schedules = _schedules(model=model)
    backtracking = _mf6_backtracking(simulation=simulation)
    with TemporaryDirectory(prefix='.darcywarp-setup-', dir=path.parent) as staging:
        staged = Path(staging) / path.name
        with closing(sqlite3.connect(staged)) as database:
            count = _write_setup(database=database, model=model, schedules=schedules,
                                 backtracking=backtracking, outer_dvclose=_mf6_outer_dvclose(simulation=simulation),
                                 ignore_inactive_boundaries=ignore_inactive_boundaries)
        if overwrite:
            staged.replace(path)
        else:
            os.link(staged, path)
    return dict(setup_file=str(path), compilation_seconds=perf_counter() - started,
                timesteps=count, bytes=path.stat().st_size)


class PreparedSetup:
    """Immutable static inputs and a streaming reader for native forcing."""

    def __init__(self, *, path):
        from DARCY_WARP_PACKAGE.mf6_import import ImportedModel

        self.path = resolved_path(path=path)
        with closing(self._connect()) as database:
            values = _SetupValues(database=database)
            metadata = json.loads(database.execute('SELECT metadata FROM setup').fetchone()[0])
            self.physical_id = self._stored_physical_id(database=database, metadata=metadata)
            arrays = {name: values.read(digest=metadata['arrays'][name]) if name in metadata['arrays'] else None
                      for name in _STATIC_ARRAYS}
        self.id = metadata['id']
        self.gross_budget_version = metadata.get('gross_budget_version')
        self.backtracking = _tuples(value=metadata['backtracking'])
        self.outer_dvclose = metadata.get('outer_dvclose')
        self.ignore_inactive_boundaries = metadata['ignore_inactive_boundaries']
        self.model = ImportedModel(name=metadata['name'], shape=tuple(metadata['shape']), dx=metadata['dx'],
            dy=metadata['dy'], length_units=metadata['length_units'], time_units=metadata['time_units'],
            newton_under_relaxation=metadata['newton_under_relaxation'],
            periods=tuple((transient, np.asarray(lengths, dtype=float)) for transient, lengths in metadata['periods']),
            packages=tuple(SimpleNamespace(**package) for package in metadata['packages']), **arrays)
        channels = iter(metadata['channels'])
        self.schedules = []
        for package in self.model.packages:
            if package.package_type == 'sfr':
                spec = next(channels)
                controls = dict(network=_read_network(spec=spec['network']), storage_weight=spec['storage_weight'])
                self.schedules.append((package, None, controls))
        if next(channels, None) is not None:
            raise ValueError('DarcyWarp setup SFR network count differs from the package count')

    @staticmethod
    def _stored_physical_id(*, database, metadata):
        """Identify static fields and ordered forcing in the same database snapshot.

        :param database: Read-only SQLite transaction.
        :param metadata: Static setup metadata.
        :return: Content identity.
        """
        records = database.execute("SELECT period, step, inputs FROM steps JOIN forcing "
                                   "ON forcing.id=steps.forcing_id ORDER BY period, step")
        return _physical_digest(metadata=metadata, records=records)

    def _connect(self):
        """Open and check the DarcyWarp single-file format.

        :return: Read-only setup database.
        """
        database = sqlite3.connect(f'{self.path.as_uri()}?mode=ro', uri=True)
        try:
            database.execute("BEGIN")
            application, = database.execute('PRAGMA application_id').fetchone()
            version, = database.execute('PRAGMA user_version').fetchone()
            if application != _APPLICATION_ID or version != _FORMAT_VERSION:
                raise ValueError('Unsupported DarcyWarp setup format. Recompile from the MF6 workspace.')
        except BaseException:
            database.close()
            raise
        return database

    @contextmanager
    def for_run(self, *, routing_backend):
        """Read steps with bounded memory and preserve shared forcing identity.

        :param routing_backend: Warp device or CPU SFR override for this run.
        :return: Step reader that returns native arguments and input diagnostics.
        """
        with closing(self._connect()) as database:
            metadata = json.loads(database.execute("SELECT metadata FROM setup").fetchone()[0])
            current = self._stored_physical_id(database=database, metadata=metadata)
            if metadata["id"] != self.id or current != self.physical_id:
                raise ValueError("DarcyWarp setup was replaced during run initialisation")
            yield _PreparedForcing(database=database, schedules=self.schedules, routing_backend=routing_backend)


class _PreparedForcing:
    """Consume one step at a time, sharing only a limited set of recent arrays."""

    def __init__(self, *, database, schedules, routing_backend):
        self.database = database
        self.values = _SetupValues(database=database)
        self.networks = tuple(controls['network'] for _, _, controls in schedules)
        self.routing_backend = routing_backend
        self.channel_inputs = ()
        self.forcing_id = None
        self.forcing = None

    def read(self, *, kper, kstp):
        """Fetch the exact precomputed inputs for a unique MF6 step.

        :param kper: Zero-based stress period.
        :param kstp: Zero-based timestep.
        :return: Native forcing arguments and import diagnostics.
        """
        from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage

        record = self.database.execute('SELECT forcing_id, diagnostics FROM steps WHERE period = ? AND step = ?',
                                       (kper, kstp)).fetchone()
        if record is None:
            raise ValueError(f'DarcyWarp setup is missing period {kper + 1}, step {kstp + 1}')
        identifier, diagnostics = record
        if self.forcing_id != identifier:
            inputs = json.loads(self.database.execute('SELECT inputs FROM forcing WHERE id = ?', (identifier,)).fetchone()[0])
            forcing = {key: None if digest is None else self.values.read(digest=digest)
                       for key, digest in inputs['groundwater'].items()}
            for key in ('wel_entries', 'drn_entries', 'riv_entries', 'reducing_wel_entries', 'evt_entries'):
                if forcing[key] is not None:
                    forcing[key] = list(forcing[key])
            packages = []
            for index, (network, channel) in enumerate(zip(self.networks, inputs['channels'], strict=True)):
                if self.forcing is not None and channel == self.channel_inputs[index]:
                    package = self.forcing['sfr_packages'][index]
                else:
                    package = SFRPackage(network=network, routing_backend=self.routing_backend,
                        **{key: self.values.read(digest=digest) for key, digest in channel.items()})
                packages.append(package)
            forcing['sfr_packages'] = tuple(packages)
            self.channel_inputs = inputs['channels']
            self.forcing_id, self.forcing = identifier, forcing
        return self.forcing, json.loads(diagnostics)
