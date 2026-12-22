"""Tests for Kaggle competition download helper."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from src.data.download import download_competition_data, has_kaggle_credentials, main


def test_has_kaggle_credentials_checks_files_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect credentials from kaggle.json, access_token, or environment variables."""
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)

    assert not has_kaggle_credentials(kaggle_dir=tmp_path)

    (tmp_path / "kaggle.json").write_text('{"username":"u","key":"k"}', encoding="utf-8")
    assert has_kaggle_credentials(kaggle_dir=tmp_path)

    (tmp_path / "kaggle.json").unlink()
    monkeypatch.setenv("KAGGLE_USERNAME", "u")
    monkeypatch.setenv("KAGGLE_KEY", "k")
    assert has_kaggle_credentials(kaggle_dir=tmp_path)


def test_missing_credentials_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail with actionable instructions when no Kaggle credentials are present."""
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(RuntimeError, match="kaggle.json"):
        download_competition_data(output_dir=tmp_path / "raw", kaggle_dir=tmp_path / "empty")


def test_403_error_mentions_competition_rules(tmp_path: Path) -> None:
    """Surface a clear competition rules acceptance error on HTTP 403."""

    class ForbiddenApi:
        def authenticate(self) -> None:
            return None

        def competition_download_files(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("403 Client Error: Forbidden")

    with pytest.raises(RuntimeError, match="accept the competition rules"):
        download_competition_data(
            output_dir=tmp_path / "raw",
            api_factory=ForbiddenApi,
        )


def test_download_extracts_zip_and_returns_csvs(tmp_path: Path) -> None:
    """Extract downloaded competition zip archive into output_dir and remove zip."""

    class FakeApi:
        def authenticate(self) -> None:
            return None

        def competition_download_files(
            self,
            competition: str,
            path: str,
            force: bool = False,
            quiet: bool = False,
            unzip: bool = True,
        ) -> None:
            zip_path = Path(path) / f"{competition}.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("application_train.csv", "SK_ID_CURR,TARGET\n1,0\n")
                archive.writestr("bureau.csv", "SK_ID_CURR,SK_ID_BUREAU\n1,10\n")

    csvs = download_competition_data(
        output_dir=tmp_path / "raw",
        api_factory=FakeApi,
    )
    assert [p.name for p in csvs] == ["application_train.csv", "bureau.csv"]
    assert not list((tmp_path / "raw").glob("*.zip"))


def test_cli_returns_nonzero_when_credentials_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI exits with status 1 and prints helpful error on missing credentials."""
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "missing"))

    code = main(["--output-dir", str(tmp_path / "raw")])
    captured = capsys.readouterr()
    assert code == 1
    assert "kaggle.json" in captured.err
