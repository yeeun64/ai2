"""Local research runs and validation for the MoMA protocol."""

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import yaml

from .contracts import check_preprocess, stage_readiness, validate_dag
from .io import sha256, write_json
from .metadata import run_metadata


def probe(command):
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"returncode": None, "error": str(error)}
    return {"returncode": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr}


def environment(args):
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "scikit-learn", "Pillow",
                 "PyYAML", "jsonschema", "pyarrow", "pandas", "matplotlib"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "packages": packages, "disk_free_bytes": shutil.disk_usage(".").free,
              "mem_available_kb": next((int(line.split()[1])
                                         for line in Path("/proc/meminfo").read_text().splitlines()
                                         if line.startswith("MemAvailable:")), None),
              "codex_version": probe(["codex", "--version"]),
              "nvcc": probe(["nvcc", "--version"]),
              "gpu_devices": {path: Path(path).exists()
                              for path in ("/dev/dxg", "/dev/nvidiactl", "/dev/nvidia0")},
              "nvidia_smi_from_research_process": probe([
                  "nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.free",
                  "--format=csv,noheader"]),
              "torch_cuda": probe([args.torch_python or sys.executable, "-c",
                  "import torch; print(torch.__version__, torch.version.cuda, "
                  "torch.cuda.is_available(), flush=True); "
                  "print(torch.arange(4, device='cuda').square().tolist())"])}
    write_json(args.output, result)
    return result


def configuration():
    with Path("config/research.yaml").open() as stream:
        return yaml.safe_load(stream)


def static_check(_args):
    from jsonschema import Draft202012Validator

    config = configuration()
    check_preprocess(config["primary_model"])
    with Path("config/stages.yaml").open() as stream:
        stages = yaml.safe_load(stream)
    validate_dag(stages)
    schemas = sorted(Path("schemas").glob("*.schema.json"))
    for path in schemas:
        Draft202012Validator.check_schema(json.loads(path.read_text()))
    return {"status": "passed", "empirical_research_validated": False,
            "stages": len(stages), "schemas": len(schemas)}


def readiness(args):
    with Path("config/stages.yaml").open() as stream:
        stages = yaml.safe_load(stream)
    validate_dag(stages)
    artifacts = json.loads(Path(args.evidence).read_text()) if args.evidence else {}
    verified = set()
    for name, evidence in artifacts.items():
        path = Path(evidence["path"])
        if path.is_file() and sha256(path) == evidence["sha256"]:
            verified.add(name)
    # This checkpoint CLI does not authorize confirmation or replay a design.
    return stage_readiness(stages, args.role, verified, set())


def inventory(args):
    from .photos import run_inventory
    return run_inventory(args.scope, args.evidence, args.output)


def review_queue(args):
    from .review import prepare_queue
    return prepare_queue(args.photos, args.output)


def review_intake(args):
    from .review import audit_review_submissions
    private = Path("local_input").resolve()
    folder, output = Path(args.review_dir).resolve(), Path(args.output).resolve()
    if not folder.is_relative_to(private) or not output.is_relative_to(private):
        raise ValueError("Keep reviewer submissions and their intake report under local_input")
    files = [p for p in folder.rglob("*.csv") if p.is_file() and p.resolve().is_relative_to(private)]
    result = audit_review_submissions(args.photos, files)
    write_json(output, result)
    return {field: result[field] for field in ("status", "review_files", "reviewer_rows",
                                               "accepted_format_photos", "adjudicated_walls")}


def installation_import(args):
    from .photos import import_installations
    return import_installations(args.inventory, args.manifest, args.output)


def gpu_encode(args):
    from .encode import encode
    return encode(configuration(), args.manifest, args.model_repo, args.weights, args.registry,
                  args.output, args.device_uuid, args.batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate")
    check.set_defaults(handler=static_check)
    env = commands.add_parser("environment")
    env.add_argument("--output", required=True)
    env.add_argument("--torch-python")
    env.set_defaults(handler=environment)
    metadata_parser = commands.add_parser("metadata")
    metadata_parser.add_argument("--exhibitions", required=True)
    metadata_parser.add_argument("--collection")
    metadata_parser.add_argument("--output", required=True)
    metadata_parser.add_argument("--public-only", action="store_true")
    metadata_parser.set_defaults(handler=lambda args: run_metadata(
        configuration(), args.exhibitions, args.collection, args.output, public_only=args.public_only))
    photo_parser = commands.add_parser("inventory")
    photo_parser.add_argument("--scope", required=True)
    photo_parser.add_argument("--evidence", required=True)
    photo_parser.add_argument("--output", required=True)
    photo_parser.set_defaults(handler=inventory)
    local_photos = commands.add_parser("import-installations")
    for name in ("inventory", "manifest", "output"):
        local_photos.add_argument("--" + name, required=True)
    local_photos.set_defaults(handler=installation_import)
    review_parser = commands.add_parser("review-queue")
    review_parser.add_argument("--photos", required=True)
    review_parser.add_argument("--output", required=True)
    review_parser.set_defaults(handler=review_queue)
    intake = commands.add_parser("review-intake")
    intake.add_argument("--photos", default="local_input/maid-pilot/review/photo_manifest.jsonl")
    intake.add_argument("--review-dir", default="local_input/review")
    intake.add_argument("--output", default="local_input/review_intake.json")
    intake.set_defaults(handler=review_intake)
    gpu_parser = commands.add_parser("encode")
    for option in ("manifest", "model-repo", "weights", "registry", "output", "device-uuid"):
        gpu_parser.add_argument("--" + option, required=True)
    gpu_parser.add_argument("--batch", type=int, default=1)
    gpu_parser.set_defaults(handler=gpu_encode)
    status_parser = commands.add_parser("readiness")
    status_parser.add_argument("--role", choices=["pilot", "discovery", "confirmation"], required=True)
    status_parser.add_argument("--evidence")
    status_parser.set_defaults(handler=readiness)
    args = parser.parse_args()
    print(json.dumps(args.handler(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
