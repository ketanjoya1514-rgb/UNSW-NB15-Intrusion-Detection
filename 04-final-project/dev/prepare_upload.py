"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

dev/prepare_upload.py - copies exactly the files to upload, with the practice01_ prefix, into two folders (NOT uploaded itself):

    upload_webportal     7 .py files (prefixed) + requirements.txt + policy.yaml + practice01_report.md + 2 model files = 12 files
    upload_gradescope    the same 7 .py files + requirements.txt + policy.yaml + practice01_report.md (add token.txt later) = 10 files

It also checks every rule the portal checks at upload time: names start with the NetID, model names follow
<netid>_<task>_<name>.<ext>, each model is at most 12 MB, nothing else is included.

Usage (from the Final-Project-Assignment-main folder):
    venv312\\Scripts\\python.exe dev\\prepare_upload.py
"""

from __future__ import annotations

import filecmp
import re
import shutil
from pathlib import Path

NETID = "practice01"
ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "StudentTemplates"
PY_FILES = ["main.py", "multiClassClassification.py", "checkPolicy.py", "binaryClassification.py",
            "generateIOCReport.py", "warmUp.py", "forestModel.py"]
MODELS = [f"{NETID}_binaryClassification_rf.json", f"{NETID}_multiClassClassification_rf.json"]
REPORT = f"{NETID}_report.md"   # the written report (required on both; a missing report scores 0)
MODEL_PATTERN = re.compile(rf"^{NETID}_(multiClassClassification|checkPolicy|binaryClassification|generateIOCReport)_[A-Za-z0-9-]+\.(onnx|joblib|pkl|ubj|gguf|json)$")


def fill(folder: Path, with_models: bool) -> list[str]:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    names = []
    for name in PY_FILES:
        shutil.copy2(TEMPLATES / name, folder / f"{NETID}_{name}")
        names.append(f"{NETID}_{name}")
    shutil.copy2(TEMPLATES / "requirements.txt", folder / "requirements.txt")
    shutil.copy2(ROOT / "policy.yaml", folder / "policy.yaml")
    shutil.copy2(TEMPLATES / REPORT, folder / REPORT)
    names += ["requirements.txt", "policy.yaml", REPORT]
    if with_models:
        for name in MODELS:
            assert MODEL_PATTERN.match(name), name
            size = (TEMPLATES / name).stat().st_size
            assert size <= 12_000_000, f"{name} is {size / 1e6:.2f} MB (> 12 MB)"
            shutil.copy2(TEMPLATES / name, folder / name)
            names.append(name)
    return names


def main() -> None:
    portal = fill(ROOT / "upload_webportal", with_models=True)
    gradescope = fill(ROOT / "upload_gradescope", with_models=False)
    for folder, names in (("upload_webportal", portal), ("upload_gradescope", gradescope)):
        print(f"\n{folder}\\  ({len(names)} files)")
        for name in names:
            print(f"    {name:<46} {(ROOT / folder / name).stat().st_size / 1e6:8.3f} MB")
    # The Gradescope .py/requirements/policy files must be byte-for-byte the ones uploaded to the portal.
    for name in gradescope:
        assert filecmp.cmp(ROOT / "upload_webportal" / name, ROOT / "upload_gradescope" / name, shallow=False), name
    print("\nupload_gradescope still needs token.txt (from the portal run) before you upload it.")


if __name__ == "__main__":
    main()
