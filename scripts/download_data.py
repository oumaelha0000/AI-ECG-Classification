"""Télécharge le dataset Mendeley gwbz3fsgp8 v2 (CC BY 4.0) et vérifie chaque SHA-256.

Relançable : les fichiers déjà présents et intègres sont ignorés.
"""
import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://data.mendeley.com/public-api/datasets/gwbz3fsgp8"
FOLDERS = {  # nom de dossier Mendeley (préfixe) -> classe
    "ECG Images of Myocardial Infarction": "MI",
    "ECG Images of Patient that have abnormal": "AHB",
    "ECG Images of Patient that have History": "HMI",
    "Normal Person": "Normal",
}


def get(url, tries=4):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch(item, directory):
    details = item["content_details"]
    target = directory / Path(item["filename"]).name
    expected = details["sha256_hash"]
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    content = get(details["download_url"])
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 incorrect : {target.name}")
    target.write_bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    for folder in json.loads(get(f"{API}/folders/2")):
        label = next((c for p, c in FOLDERS.items() if folder["name"].startswith(p)), None)
        if label is None:
            raise ValueError(f"Dossier inattendu : {folder['name']}")
        files = json.loads(get(f"{API}/files?folder_id={folder['id']}&version=2"))
        directory = args.out / label
        directory.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda item: fetch(item, directory), files))
        print(f"{label}: {len(files)} images vérifiées", flush=True)


if __name__ == "__main__":
    main()
