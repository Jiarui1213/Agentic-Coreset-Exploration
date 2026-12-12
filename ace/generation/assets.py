"""Assets support for ACE."""

import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request
from ace.protocol import file_ref, verify_ref

ASSET_REQUEST_SCHEMA = {
    "type": "list of objects; use [] when no external checkpoint is needed",
    "common": {
        "name": "unique Python identifier",
        "provider": "exactly huggingface or https",
        "sha256": "optional verified 64-character hex digest; never invent one",
    },
    "huggingface": {
        "repo_id": "existing public model repository",
        "filename": "exact checkpoint filename in that repository",
        "revision": "optional verified revision; defaults to main",
    },
    "https": {"url": "direct public HTTPS checkpoint URL"},
    "rules": "Use only observed repository IDs, filenames, revisions and hashes. If a checkpoint is unavailable, revise the plan or use a justified fresh initialization; do not claim pretrained initialization.",
}


def validate_asset_requests(requests):
    if not isinstance(requests, list):
        raise ValueError("assets must be a list of public weight request objects; use [] if none are needed")
    names = set()
    for item in requests:
        if not isinstance(item, dict):
            raise ValueError("Each asset must be an object with name and provider")
        name = item.get("name")
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError("Each asset needs a unique Python identifier in name")
        names.add(name)
        provider = item.get("provider")
        if provider not in ("huggingface", "https"):
            raise ValueError("Asset " + name + " needs provider exactly huggingface or https")
        required = ("repo_id", "filename") if provider == "huggingface" else ("url",)
        for key in required:
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError("Asset " + name + " with provider " + provider + " requires " + key)
        if provider == "https" and urllib.parse.urlparse(item["url"]).scheme != "https":
            raise ValueError("Weights require a direct HTTPS URL")
        revision = item.get("revision", "main")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("Asset revision must be a nonempty string")
        digest = item.get("sha256")
        if digest is not None and (
            not isinstance(digest, str)
            or len(digest) != 64
            or any((c not in "0123456789abcdef" for c in digest))
        ):
            raise ValueError("Asset sha256 must be an observed lowercase 64-character hex digest or omitted")
    return requests


def fetch_assets(requests, folder, deadline):
    requests = validate_asset_requests(requests)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for item in requests:
        name = item["name"]
        if not name.isidentifier() or name in result:
            raise ValueError("Unique asset identifier required")
        if time.monotonic() >= deadline:
            raise TimeoutError("Weight download deadline reached")
        destination = folder / (name + ".weights")
        source = dict(item)
        if item["provider"] == "huggingface":
            from huggingface_hub import HfApi, hf_hub_download

            revision = HfApi().model_info(item["repo_id"], revision=item.get("revision", "main")).sha
            source["revision"] = revision
            downloaded = hf_hub_download(item["repo_id"], item["filename"], revision=revision)
            shutil.copy2(downloaded, destination)
        elif item["provider"] == "https":
            if urllib.parse.urlparse(item["url"]).scheme != "https":
                raise ValueError("Weights require HTTPS")
            with (
                urllib.request.urlopen(item["url"], timeout=min(30, deadline - time.monotonic())) as response,
                destination.open("wb") as out,
            ):
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Weight download deadline reached")
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        else:
            raise ValueError("Supported weight providers: huggingface, https")
        if time.monotonic() >= deadline:
            raise TimeoutError("Weight download exceeded deadline")
        ref = file_ref(destination)
        if item.get("sha256") and ref["sha256"] != item["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        result[name] = dict(ref, source=source)
    (folder / "provenance.json").write_text(json.dumps(result, indent=2))
    return result


def stage_assets(records, workspace):
    result = {}
    root = Path(workspace) / "assets"
    for name, record in records.items():
        if not name.isidentifier():
            raise ValueError("Invalid asset name")
        source = verify_ref(record)
        root.mkdir(exist_ok=True, parents=True)
        destination = root / (name + ".weights")
        shutil.copy2(source, destination)
        result[name] = str(destination.resolve())
    return result
