"""Package clean project source for upload to Google Colab."""

from __future__ import annotations

from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
    "dist",
}
EXCLUDED_DATA_DIRECTORIES = {"raw", "interim", "processed"}
EXCLUDED_ARTIFACT_DIRECTORIES = {"models", "tokenizers", "metadata"}


def should_include(path: Path) -> bool:
    """Keep source/config/docs, excluding local data, caches, and artifacts."""
    relative = path.relative_to(PROJECT_ROOT)
    if any(part in EXCLUDED_DIRECTORIES for part in relative.parts):
        return False
    if relative.parts[0] in {"data", "Artifacts"}:
        if len(relative.parts) >= 2:
            subdirectory = relative.parts[1]
            if relative.parts[0] == "data" and subdirectory in EXCLUDED_DATA_DIRECTORIES:
                return path.name == ".gitkeep"
            if (
                relative.parts[0] == "Artifacts"
                and subdirectory in EXCLUDED_ARTIFACT_DIRECTORIES
            ):
                return path.name == ".gitkeep"
    if path.name == ".env" or path.name.startswith(".env."):
        return path.name == ".env.example"
    return True


def package_project(destination: str | Path | None = None) -> Path:
    """Create a source ZIP whose root contains pyproject.toml and README.md."""
    if destination:
        archive_path = Path(destination)
    else:
        archive_path = PROJECT_ROOT / "dist" / "sentimentai_source.zip"
        version = 2
        while archive_path.exists():
            archive_path = PROJECT_ROOT / "dist" / f"sentimentai_source_{version}.zip"
            version += 1
    if not archive_path.is_absolute():
        archive_path = PROJECT_ROOT / archive_path
    if not archive_path.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("Output archive must be inside the project directory.")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {archive_path}")

    try:
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for file_path in PROJECT_ROOT.rglob("*"):
                if file_path.is_file() and file_path != archive_path and should_include(file_path):
                    archive.write(file_path, file_path.relative_to(PROJECT_ROOT))
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise
    return archive_path


if __name__ == "__main__":
    destination = sys.argv[1] if len(sys.argv) > 1 else None
    print(package_project(destination))
