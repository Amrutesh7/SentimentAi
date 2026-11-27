"""Download and safely extract the small DynaSent Round 1 source file."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from sentiment_ai.utils.config import PROJECT_ROOT
from sentiment_ai.utils.logging_config import configure_logging

LOGGER = logging.getLogger(__name__)
ARCHIVE_URL = "https://github.com/cgpotts/dynasent/raw/main/dynasent-v1.1.zip"
EXPECTED_SHA256 = "33001cf394618aa38f9530c43ca87072b92f5ee609a02afa2d168d25560cedfd"
MAX_ARCHIVE_BYTES = 30 * 1024 * 1024
DATASET_FILENAME = "dynasent-v1.1-round01-yelp-train.jsonl"


def download_dataset(destination: str | Path | None = None) -> Path:
    """Download with a size cap/checksum and extract only the expected JSONL file."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(destination) if destination else raw_dir / DATASET_FILENAME
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output_path}")

    temporary_path: Path | None = None
    created_output = False
    try:
        digest = hashlib.sha256()
        byte_count = 0
        with tempfile.NamedTemporaryFile(
            dir=raw_dir, suffix=".download", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            with urlopen(ARCHIVE_URL, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    byte_count += len(chunk)
                    if byte_count > MAX_ARCHIVE_BYTES:
                        raise ValueError(
                            "Dataset archive exceeded the 30 MB safety limit."
                        )
                    digest.update(chunk)
                    temporary.write(chunk)
        if digest.hexdigest() != EXPECTED_SHA256:
            raise ValueError(
                "Downloaded archive checksum does not match the "
                "published dataset archive."
            )

        with ZipFile(temporary_path) as archive:
            matches = [
                name for name in archive.namelist()
                if Path(name).name == DATASET_FILENAME and not name.endswith("/")
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected exactly one {DATASET_FILENAME} in the archive."
                )
            with archive.open(matches[0]) as source, output_path.open("xb") as target:
                created_output = True
                shutil.copyfileobj(source, target)
        LOGGER.info("Downloaded and extracted %s", output_path)
        return output_path
    except Exception:
        if created_output:
            output_path.unlink(missing_ok=True)
        raise
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None, help="Optional output file path")
    arguments = parser.parse_args()
    configure_logging()
    print(download_dataset(arguments.output))


if __name__ == "__main__":
    main()
