"""Download and extract the Home Credit Default Risk dataset via the Kaggle API."""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

COMPETITION = "home-credit-default-risk"
COMPETITION_RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"
DEFAULT_RAW_DIR = Path("data/raw")


def has_kaggle_credentials(kaggle_dir: Path | None = None) -> bool:
    """Return True if Kaggle API credentials exist via token file or environment variables."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    if kaggle_dir is None:
        config_dir = os.environ.get("KAGGLE_CONFIG_DIR")
        kaggle_dir = Path(config_dir) if config_dir else Path.home() / ".kaggle"

    return (kaggle_dir / "kaggle.json").is_file() or (kaggle_dir / "access_token").is_file()


def _create_kaggle_api() -> Any:
    """Lazily import KaggleApi to avoid import-time auth side effects during tests."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    return KaggleApi()


def _extract_leftover_zips(output_dir: Path) -> None:
    """Extract and remove any leftover zip archives in output_dir."""
    for archive_path in sorted(output_dir.glob("*.zip")):
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(output_dir)
        archive_path.unlink()


def download_competition_data(
    output_dir: Path = DEFAULT_RAW_DIR,
    competition: str = COMPETITION,
    force: bool = False,
    kaggle_dir: Path | None = None,
    api_factory: Callable[[], Any] | None = None,
) -> list[Path]:
    """Download and unzip competition CSVs into output_dir.

    Raises RuntimeError with actionable instructions if credentials are missing
    or if competition rules have not been accepted.
    """
    if api_factory is None and not has_kaggle_credentials(kaggle_dir=kaggle_dir):
        expected_path = (kaggle_dir or (Path.home() / ".kaggle")) / "kaggle.json"
        raise RuntimeError(
            f"Kaggle credentials not found at '{expected_path}' and no "
            "KAGGLE_API_TOKEN or KAGGLE_USERNAME/KAGGLE_KEY environment variables are set. "
            "Generate a token at https://www.kaggle.com/settings/api, save kaggle.json "
            f"to '{expected_path}', and accept competition rules at {COMPETITION_RULES_URL}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    api = (api_factory or _create_kaggle_api)()

    try:
        api.authenticate()
        api.competition_download_files(
            competition,
            path=str(output_dir),
            force=force,
            quiet=False,
            unzip=True,
        )
    except SystemExit as exc:
        raise RuntimeError(
            "Kaggle authentication failed. Verify ~/.kaggle/kaggle.json or "
            "KAGGLE_API_TOKEN and try again."
        ) from exc
    except Exception as exc:
        message = str(exc)
        status = getattr(exc, "status", None)
        if status == 403 or "403" in message or "forbidden" in message.lower():
            raise RuntimeError(
                f"Kaggle returned 403 Forbidden for '{competition}'. "
                f"Please accept the competition rules at {COMPETITION_RULES_URL} and retry."
            ) from exc
        raise RuntimeError(f"Failed to download '{competition}' from Kaggle: {message}") from exc

    _extract_leftover_zips(output_dir)
    csv_files = sorted(output_dir.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(
            f"Download completed but no CSV files were found in '{output_dir}'."
        )
    return csv_files


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for downloading raw Home Credit CSV files."""
    parser = argparse.ArgumentParser(description="Download Home Credit Default Risk CSV files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Destination directory for extracted raw CSV files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist locally.",
    )
    args = parser.parse_args(argv)

    try:
        csv_files = download_competition_data(output_dir=args.output_dir, force=args.force)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Downloaded {len(csv_files)} CSV files to {args.output_dir}:")
    for csv_path in csv_files:
        size_mb = csv_path.stat().st_size / (1024 * 1024)
        print(f"  - {csv_path.name} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
