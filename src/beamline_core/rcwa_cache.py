"""Persistent cache for the broadband grating's all-order RCWA solutions."""

import json
import sqlite3

import numpy as np


_CACHE_SCHEMA = 2
_CHECKED_LEGACY = set()


class RCWANodeCache:
    def __init__(self, legacy_path, cancel):
        self.db = None
        self.pending = {}
        if legacy_path is None:
            return
        try:
            legacy_path = legacy_path.resolve()
            legacy_path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(legacy_path.with_suffix('.sqlite3'), timeout=5.)
            version = self.db.execute('PRAGMA user_version').fetchone()[0]
            if version > _CACHE_SCHEMA:
                self.close()
                return
            if version == _CACHE_SCHEMA and legacy_path in _CHECKED_LEGACY:
                return
            try:
                info = legacy_path.stat()
                revision = (info.st_mtime_ns, info.st_size)
            except OSError:
                revision = None
            if version != _CACHE_SCHEMA or (revision is not None and self._legacy_revision() != revision):
                self._synchronize(legacy_path, revision, cancel)
            _CHECKED_LEGACY.add(legacy_path)
        except (OSError, sqlite3.Error):
            # Another worker may be indexing a large legacy file. Keep the
            # connection available to read and write nodes once it commits.
            pass
        except BaseException:
            self.close()
            raise

    def _legacy_revision(self):
        return self.db.execute('SELECT mtime_ns, size FROM legacy_revision').fetchone()

    def _synchronize(self, legacy_path, revision, cancel):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('CREATE TABLE IF NOT EXISTS nodes (key TEXT PRIMARY KEY, '
                            'power BLOB NOT NULL) WITHOUT ROWID')
            self.db.execute('CREATE TABLE IF NOT EXISTS legacy_revision (mtime_ns INTEGER, size INTEGER)')
            if revision is not None and self._legacy_revision() != revision:
                self._import_missing_nodes(legacy_path, revision, cancel)
            self.db.execute(f'PRAGMA user_version={_CACHE_SCHEMA}')

    def _import_missing_nodes(self, legacy_path, revision, cancel):
        try:
            legacy = json.loads(legacy_path.read_bytes())
        except (OSError, ValueError):
            return
        if not isinstance(legacy, dict):
            return
        indexed = {key for key, in self.db.execute('SELECT key FROM nodes')}

        def missing_rows():
            for index, (key, value) in enumerate(legacy.items()):
                if index % 256 == 0:
                    cancel()
                if key in indexed:
                    continue
                try:
                    orders = 2*int(key.split('/')[2])+1
                    array = np.asarray(value, dtype='<f8')
                except (IndexError, TypeError, ValueError, OverflowError):
                    continue
                if array.shape == (2, orders) and np.isfinite(array).all():
                    yield key, array.tobytes()

        self.db.executemany('INSERT OR IGNORE INTO nodes VALUES (?,?)', missing_rows())
        self.db.execute('DELETE FROM legacy_revision')
        self.db.execute('INSERT INTO legacy_revision VALUES (?,?)', revision)

    def get(self, key, orders):
        if self.db is not None:
            try:
                row = self.db.execute('SELECT power FROM nodes WHERE key=?', (key,)).fetchone()
                if row is not None and len(row[0]) == 16*orders:
                    value = np.frombuffer(row[0], dtype='<f8').reshape(2, orders)
                    if np.isfinite(value).all():
                        return value
            except (sqlite3.Error, TypeError, ValueError):
                pass
        return None

    def add(self, key, value):
        if self.db is not None:
            self.pending[key] = value.astype('<f8', copy=False).tobytes()
            if len(self.pending) >= 128:
                self.flush()

    def flush(self):
        if self.db is not None and self.pending:
            try:
                with self.db:
                    self.db.executemany('INSERT OR REPLACE INTO nodes VALUES (?,?)', self.pending.items())
            except sqlite3.Error:
                pass
            finally:
                self.pending.clear()

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
