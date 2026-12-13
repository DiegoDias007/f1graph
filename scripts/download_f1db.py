"""Download and extract the latest F1DB CSV release from GitHub."""

from __future__ import annotations

import argparse
import io
import tarfile
import zipfile
from pathlib import Path

import httpx

from f1graph.config import get_settings

GITHUB_LATEST_RELEASE_URL = "https://api.github.com/repos/f1db/f1db/releases/latest"


def find_csv_asset(release_json: dict) -> tuple[str, str]:
    assets = release_json.get("assets", [])
    preferred_names = ("f1db-csv.zip", "f1db-csv.tgz", "f1db-csv.tar.gz")
    for preferred in preferred_names:
        for asset in assets:
            if asset.get("name") == preferred:
                return asset["name"], asset["browser_download_url"]
    for asset in assets:
        name = str(asset.get("name", ""))
        if "csv" in name and name.endswith((".zip", ".tgz", ".tar.gz")):
            return name, asset["browser_download_url"]
    raise RuntimeError("No CSV release asset found in latest F1DB GitHub release.")


def extract_csvs(archive_bytes: bytes, asset_name: str, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    if asset_name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
            for member in zf.infolist():
                if member.is_dir() or not member.filename.endswith(".csv"):
                    continue
                target = output_dir / Path(member.filename).name
                target.write_bytes(zf.read(member.filename))
                extracted.append(target)
    else:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith(".csv"):
                    continue
                stream = tf.extractfile(member)
                if stream is None:
                    continue
                target = output_dir / Path(member.name).name
                target.write_bytes(stream.read())
                extracted.append(target)

    return sorted(extracted)


def download_f1db(output_dir: Path, force: bool = False) -> list[Path]:
    existing = sorted(output_dir.glob("f1db-*.csv"))
    if existing and not force:
        print(
            f"F1DB CSVs already present in {output_dir} ({len(existing)} files). "
            "Use --force to redownload."
        )
        return existing

    headers = {"Accept": "application/vnd.github+json", "User-Agent": "f1graph-downloader"}
    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        rel_resp = client.get(GITHUB_LATEST_RELEASE_URL)
        rel_resp.raise_for_status()
        release = rel_resp.json()
        tag = release.get("tag_name", "unknown")
        asset_name, download_url = find_csv_asset(release)
        print(f"Downloading F1DB {tag} ({asset_name})...")

        asset_resp = client.get(download_url)
        asset_resp.raise_for_status()

    files = extract_csvs(asset_resp.content, asset_name, output_dir)
    print(f"Extracted {len(files)} CSV files into {output_dir}.")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Download latest F1DB CSV dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload even if CSVs already exist.",
    )
    args = parser.parse_args()

    settings = get_settings()
    download_f1db(settings.raw_data_dir, force=args.force)


if __name__ == "__main__":
    main()
