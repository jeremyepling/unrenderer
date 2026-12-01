"""Validate new review rounds and stage the existing static Vercel site."""

import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_REVISION = "0947d1a"
ARCHIVE_REPORTS = ("vote-round", "vote-grouping")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def entries(items, context):
    require(isinstance(items, list) and items, f"{context} must be a nonempty list")
    keys = set()
    for item in items:
        key = item.get("id", "")
        require(isinstance(key, str) and ID.fullmatch(key) and key not in keys, f"{context}: invalid or duplicate ID {key!r}")
        keys.add(key)
    return keys


def review_manifest(folder, round_id):
    manifest = load(folder / "review.json")
    require(manifest["id"] == round_id and all(has_text(manifest.get(key)) for key in ("title", "goal")),
            f"{round_id}: expected matching ID, title, and goal")
    cases = manifest["cases"]
    entries(cases, round_id)
    for case in cases:
        case_id = case["id"]
        require(has_text(case.get("title")) and case.get("images"), f"{case_id}: expected a title and at least one image")
        for image in case["images"]:
            require(all(has_text(image.get(key)) for key in ("src", "alt", "label")), f"{case_id}: incomplete image")
            relative = PurePosixPath(image["src"])
            require(not (relative.is_absolute() or ".." in relative.parts or set(image["src"]) & set(":\\?#%")),
                    f"{case_id}: keep public review images in the round folder")
            picture = folder.joinpath(*relative.parts).resolve()
            require(picture.is_relative_to(folder.resolve()) and picture.is_file(), f"{case_id}: missing {relative}")
        entries(case["questions"], case_id)
        for question in case["questions"]:
            qid = question["id"]
            require(has_text(question.get("prompt")) and question["type"] in {"choice", "multiple", "comment"},
                    f"{case_id}/{qid}: invalid question")
            if question["type"] != "comment":
                entries(question["choices"], f"{case_id}/{qid}")
                require(all(has_text(choice.get("label")) for choice in question["choices"]), f"{case_id}/{qid}: missing choice label")
    return len(cases)


def validate(experiments):
    rounds = experiments / "review" / "rounds"
    index = load(rounds / "index.json")
    ids = entries(index["rounds"], "Rounds")
    require(index["defaultRound"] in ids, "Default round is missing from the catalogue")
    return {round_id: review_manifest(rounds / round_id, round_id) for round_id in sorted(ids)}


def stage(experiments, destination):
    require(not destination.exists(), f"Choose a fresh output directory: {destination}")
    archive = subprocess.check_output([
        "git", "archive", "--format=zip", ARCHIVE_REVISION, *[f"experiments/{name}" for name in ARCHIVE_REPORTS]
    ], cwd=ROOT)
    shutil.copytree(experiments, destination, ignore=shutil.ignore_patterns(".vercel", "__pycache__"))
    with ZipFile(BytesIO(archive)) as legacy:
        for entry in legacy.infolist():
            if not entry.is_dir():
                parent, report, *tail = PurePosixPath(entry.filename).parts
                require(parent == "experiments" and report in ARCHIVE_REPORTS and tail, f"Unexpected archive file {entry.filename}")
                target = destination.joinpath(report, *tail)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(legacy.read(entry))
    published = experiments / "published-reports.json"
    if published.exists():
        for report in load(published)["reports"]:
            name, revision = report["name"], report["revision"]
            require(ID.fullmatch(name) and re.fullmatch(r"[0-9a-f]{40}", revision), "Expected report name and pinned commit")
            relative_paths = [PurePosixPath(path) for path in report["files"]]
            require(relative_paths and all(not p.is_absolute() and ".." not in p.parts and
                    not set(str(p)) & set(":\\") for p in relative_paths), "Invalid public report paths")
            prefix = f"experiments/{name}/"
            bundle = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", revision,
                                               *[prefix + str(p) for p in relative_paths]], cwd=ROOT)
            with ZipFile(BytesIO(bundle)) as source:
                for entry in source.infolist():
                    if not entry.is_dir():
                        require(entry.filename.startswith(prefix) and ".." not in PurePosixPath(entry.filename).parts,
                                "Unexpected report archive path")
                        target = destination / name / entry.filename[len(prefix):]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(source.read(entry))
            require((destination / name / "index.html").is_file(), f"Missing published report homepage: {name}")
    for report in ("review", "pilot-01", "native-ownership", *ARCHIVE_REPORTS):
        require((destination / report / "index.html").is_file(), f"Missing homepage for {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="Fresh destination for the public deploy bundle")
    args = parser.parse_args()
    experiments = ROOT / "experiments"
    print(json.dumps(validate(experiments)))
    if args.stage:
        stage(experiments, args.stage)


if __name__ == "__main__":
    main()
