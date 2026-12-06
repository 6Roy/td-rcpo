"""Verify a Diffusers distribution against the upstream Git/LFS manifest."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from prepare_counting_models import fetch_file

REPO = "stabilityai/stable-diffusion-3.5-medium"
REV = "b940f670f0eda2d07fbb75229e779da1ad11eb80"
COMPONENTS = {"scheduler", "transformer", "vae", "text_encoder", "text_encoder_2",
              "text_encoder_3", "tokenizer", "tokenizer_2", "tokenizer_3"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata-endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    response = requests.get(f"{args.metadata_endpoint}/api/models/{REPO}/revision/{REV}", params={"blobs": "true"}, timeout=30)
    response.raise_for_status()
    info = response.json()
    assert info["sha"] == REV
    files = [f for f in info["siblings"] if f["rfilename"] in ("model_index.json", "LICENSE.md")
             or (f["rfilename"].split("/")[0] in COMPONENTS and ".fp16" not in f["rfilename"])]
    assert {f["rfilename"].split("/")[0] for f in files} >= COMPONENTS
    catalog = requests.get(f"https://www.modelscope.cn/api/v1/models/{REPO}/repo/files",
                           params={"Revision": "master", "Recursive": "true"}, timeout=30)
    catalog.raise_for_status()
    mirror = {f["Path"]: f for f in catalog.json()["Data"]["Files"]}

    def download(entry):
        path = entry["rfilename"]
        dist = mirror[path]
        if entry["size"] != dist["Size"] or (entry.get("lfs") and entry["lfs"]["sha256"] != dist["Sha256"]):
            raise ValueError(f"Distribution differs from upstream at {path}")
        (args.output / path).parent.mkdir(parents=True, exist_ok=True)
        fetch_file("https://www.modelscope.cn/models", REPO, dist["Revision"], entry, args.output)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, files))
    (args.output / "revision.json").write_text(json.dumps({"model": REPO, "revision": REV, "files": files}, indent=2))
