"""Offline DINOv2 encoder for locally verified canonical artwork files."""

import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from .contracts import check_preprocess, oom_retry
from .io import fingerprint, sha256, write_json
from .photos import inspect_local_image
from .visual import canonical_rgb, full_content_tensor, l2_normalize


def verify_model(path, weights, provenance):
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    changes = subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                             check=True, capture_output=True, text=True).stdout.strip()
    if changes or provenance["revision"] != head:
        raise ValueError("DINOv2 source checkout differs from the pinned revision")
    if sha256(weights) != provenance["weights_sha256"]:
        raise ValueError("DINOv2 weights differ from their recorded hash")


def encode(config, manifest, model_repo, weights, registry, output, device_uuid, initial_batch):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("blocked_resource: the project environment lacks CUDA PyTorch") from error
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("blocked_resource: expose one A5000 to the research process")
    gpu = torch.cuda.get_device_properties(0)
    if "A5000" not in gpu.name:
        raise RuntimeError(f"blocked_resource: expected an RTX A5000, found {gpu.name}")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", device_uuid):
        raise ValueError("Use the host-reported GPU UUID")
    reported = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                              check=True, capture_output=True, text=True).stdout.splitlines()
    if len(reported) == 1 and reported[0].strip() != device_uuid:
        raise ValueError("Provided UUID differs from the visible A5000")

    provenance = json.loads(Path(registry).read_text())
    parameters = config["primary_model"]
    check_preprocess(parameters)
    if (parameters["name"], parameters["dimension"], parameters["pooling"],
            parameters["inference_dtype"], parameters["resolution"]) != ("dinov2_vitb14", 768, "cls", "fp16", 448):
        raise ValueError("The pinned encoder contract differs from the v1.0 primary measurement")
    verify_model(Path(model_repo), Path(weights), provenance)
    manifests = json.loads(Path(manifest).read_text())
    if not manifests or len({work["object_id"] for work in manifests}) != len(manifests):
        raise ValueError("The canonical manifest requires one approved input per ObjectID")
    if initial_batch < 1:
        raise ValueError("Microbatch must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock_path = Path(".scratch") / f"{device_uuid}.lock"
    lock_path.parent.mkdir(exist_ok=True)
    artifacts = []
    current = {"batch": initial_batch, "preprocess": fingerprint(parameters), "dtype": "fp16"}

    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.hub.set_dir(str(Path(".scratch/torch").resolve()))
        model = torch.hub.load(str(Path(model_repo).resolve()), "dinov2_vitb14",
                               source="local", pretrained=False)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        model.requires_grad_(False).eval().to(device="cuda", dtype=torch.float16)
        cursor = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        measured_seconds = 0.0
        with torch.inference_mode():
            warmup = torch.zeros((1, 3, 448, 448), device="cuda", dtype=torch.float16)
            model.forward_features(warmup)
            torch.cuda.synchronize()
            del warmup
            while cursor < len(manifests):
                batch = manifests[cursor:cursor + current["batch"]]
                arrays, input_audit = [], []
                for item in batch:
                    inspect_local_image(item["local_path"], item["sha256"])
                    rgb = canonical_rgb(item["local_path"])
                    tensor, _, geometry = full_content_tensor(rgb)
                    arrays.append(tensor)
                    input_audit.append({"object_id": item["object_id"], "canonical_sha256": item["sha256"],
                                        "source_url": item["source_url"], **geometry})
                try:
                    start = time.perf_counter()
                    tensors = torch.from_numpy(np.stack(arrays)).to(device="cuda", dtype=torch.float16)
                    try:
                        cls = model.forward_features(tensors)["x_norm_clstoken"]
                        output_vectors = l2_normalize(cls.float().cpu().numpy())
                    finally:
                        del tensors
                    torch.cuda.synchronize()
                    measured_seconds += time.perf_counter() - start
                    del cls
                except torch.cuda.OutOfMemoryError:
                    if "cls" in locals():
                        del cls
                    torch.cuda.empty_cache()
                    current = oom_retry(current)
                    continue
                for item, vector in zip(input_audit, output_vectors):
                    path = output / f'{item["object_id"]}.npy'
                    temporary = path.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.save(stream, vector, allow_pickle=False)
                    temporary.replace(path)
                    artifacts.append({**item, "path": path.name, "sha256": sha256(path),
                                      "vector_norm": float(np.linalg.norm(vector)),
                                      "feature_config_sha256": current["preprocess"],
                                      "model_revision": provenance["revision"],
                                      "weights_sha256": provenance["weights_sha256"]})
                cursor += len(batch)

        result = {"status": "computed", "gpu_uuid": device_uuid, "gpu_name": gpu.name,
                  "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                  "initial_batch": initial_batch, "final_batch": current["batch"],
                  "count": len(artifacts), "seconds_after_warmup": measured_seconds,
                  "images_per_second": len(artifacts) / measured_seconds,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "fp32_and_batch_stability": "not_run", "artifacts": artifacts}
        write_json(output / "gpu_profile.json", result)
    return result
