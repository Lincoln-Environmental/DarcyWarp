"""Fetch only versioned model inputs, verifying each Git blob."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REV = "880629642ec8b6c7d09940b37a86e95c0ee82d4c"


def fetch(dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    tree = json.loads(
        urlopen(
            f"https://api.github.com/repos/pypest/pyemu/git/trees/{REV}?recursive=1"
        ).read()
    )

    def download(item):
        name = item["path"]
        path = dest / Path(name).name
        if path.suffix in {".grb", ".csv", ".lst", ".cbc", ".hds"}:
            return
        for attempt in range(3):
            try:
                data = urlopen(
                    f"https://raw.githubusercontent.com/pypest/pyemu/{REV}/{name}",
                    timeout=30,
                ).read()
                if (
                    hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                    != item["sha"]
                ):
                    raise ValueError(name)
                path.write_bytes(data)
                return
            except OSError:
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(
                download,
                [
                    e
                    for e in tree["tree"]
                    if e["path"].startswith("examples/freyberg_mf6/")
                    and e["type"] == "blob"
                ],
            )
        )


if __name__ == "__main__":
    fetch(Path("model"))
