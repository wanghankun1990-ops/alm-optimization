"""Small file-backed JSON cache that refreshes when a source file changes."""
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=32)
def _read_json_cached(path, mtime_ns, size):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_json(path):
    # resolve() calls the Windows final-path API, which can be denied for
    # otherwise readable workspace files in restricted environments.
    path=Path(path).absolute()
    stat=path.stat()
    return _read_json_cached(str(path),stat.st_mtime_ns,stat.st_size)
