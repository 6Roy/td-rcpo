"""Stage frozen scorers at immutable Hub revisions, checking content before use."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

MODELS = {
    "pick": ("yuvalkirstain/PickScore_v1", "a4e4367c6dfa7288a00c550414478f865b875800", {"config.json", "model.safetensors"}),
    "pick_processor": ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "1c2b8495b28150b8a4922ee1c8edee224c284c0c", {"preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json", "special_tokens_map.json"}),
    "dino": ("timm/vit_large_patch16_dinov3.lvd1689m", "30c1109559f65dea34316b0d4842d35c5771fe11", {"model.safetensors", "config.json"}),
    "imagereward": ("THUDM/ImageReward", "5736be03b2652728fb87788c9797b0570450ab72", {"ImageReward.pt", "med_config.json"}),
    "aesthetic_clip": ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41", {"config.json", "preprocessor_config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "special_tokens_map.json"}),
    "bert_tokenizer": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594", {"vocab.txt", "tokenizer_config.json", "config.json"}),
}


def fetch_file(endpoint, repo, revision, entry, folder):
    name, size = entry["rfilename"], entry["size"]
    path = folder / name
    temporary = path.with_suffix(path.suffix + ".part")
    expected = entry["lfs"]["sha256"] if entry.get("lfs") else entry["blobId"]

    def digest(file):
        result = hashlib.sha256() if entry.get("lfs") else hashlib.sha1(f"blob {size}\0".encode())
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                result.update(chunk)
        return result.hexdigest()

    if path.exists() and path.stat().st_size == size and digest(path) == expected:
        return
    url = f"{endpoint}/{repo}/resolve/{revision}/{name}"
    for attempt in range(4):
        try:
            start = temporary.stat().st_size if temporary.exists() else 0
            if start > size:
                temporary.unlink()
                start = 0
            if start != size:
                with requests.get(url, headers={"Range": f"bytes={start}-"} if start else {}, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError(f"Unexpected range for {name}")
                    mode = "ab" if start and response.status_code == 206 else "wb"
                    with temporary.open(mode) as stream:
                        for chunk in response.iter_content(2 << 20):
                            stream.write(chunk)
            if temporary.stat().st_size < size:
                raise ValueError(f"Incomplete response for {name}, resuming from disk")
            if temporary.stat().st_size != size or digest(temporary) != expected:
                temporary.unlink()
                raise ValueError(f"Content verification failed for {name}")
            temporary.replace(path)
            print(f"verified {repo}/{name} ({size} bytes)", flush=True)
            return
        except (requests.RequestException, ValueError) as exc:
            if attempt == 3:
                raise
            print(f"retry {repo}/{name}: {type(exc).__name__}", flush=True)
            time.sleep(2 ** attempt)


MS_REPOS = {
    "pick": "AI-ModelScope/PickScore_v1", "pick_processor": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    "dino": "timm/vit_large_patch16_dinov3.lvd1689m", "imagereward": "ZhipuAI/ImageReward",
    "aesthetic_clip": "AI-ModelScope/clip-vit-large-patch14", "bert_tokenizer": "AI-ModelScope/bert-base-uncased",
}


def metadata(url, params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=(15, 45))
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


def stage(key, args):
    repo, revision, wanted = MODELS[key]
    folder = args.output / key
    folder.mkdir(parents=True, exist_ok=True)
    info = metadata(f"{args.endpoint}/api/models/{repo}/revision/{revision}", {"blobs": "true"})
    assert info["sha"] == revision
    files = [f for f in info["siblings"] if f["rfilename"] in wanted]
    if {f["rfilename"] for f in files} != wanted:
        raise ValueError(f"Incomplete manifest for {repo}")
    host = args.endpoint
    origin = repo
    revisions = {f["rfilename"]: revision for f in files}
    if args.modelscope:
        host = "https://www.modelscope.cn/models"
        origin = MS_REPOS[key]
        response = metadata(f"https://www.modelscope.cn/api/v1/models/{origin}/repo/files", {"Revision":"master","Recursive":"true"})
        mirror = {f["Path"]:f for f in response["Data"]["Files"]}
        revisions = {f["rfilename"]: mirror[f["rfilename"]]["Revision"] for f in files}
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda f: fetch_file(host, origin, revisions[f["rfilename"]], f, folder), files))
    (folder / "revision.json").write_text(json.dumps({"model": repo, "revision": revision, "files": files}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--modelscope", action="store_true")
    parser.add_argument("models", nargs="*", default=list(MODELS))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda key: stage(key, args), args.models))
