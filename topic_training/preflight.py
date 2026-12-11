"""Prove CUDA autograd and a pinned official HFL base-model backward pass."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys


MODEL_ID = "hfl/chinese-roberta-wwm-ext"
CACHE_ROOT = Path("D:/MewHelp AI/.models/ch10/huggingface")


def package_versions():
    names = ("torch", "transformers", "accelerate", "huggingface-hub", "numpy",
             "safetensors", "httpx", "fastapi", "uvicorn")
    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_preflight(model_id, download, revision):
    report = {
        "status": "failed", "model": model_id, "cuda_available": False,
        "gpu": None, "capability": None, "compiled_arches": [], "bf16": None,
        "model_revision": None, "model_type": None, "parameter_count": None,
        "trainable_parameter_count": None, "backward_passed": False,
        "device_backward_passed": False, "peak_gpu_memory_bytes": None,
        "versions": package_versions(),
    }
    try:
        if model_id != MODEL_ID:
            raise ValueError(f"Only the approved HFL base model is accepted: {MODEL_ID}")
        import torch

        report["cuda_available"] = torch.cuda.is_available()
        if not report["cuda_available"]:
            raise RuntimeError("CUDA is unavailable in this Python environment")
        capability = torch.cuda.get_device_capability(0)
        report["gpu"] = torch.cuda.get_device_name(0)
        report["capability"] = list(capability)
        report["compiled_arches"] = torch.cuda.get_arch_list()
        report["bf16"] = torch.cuda.is_bf16_supported()
        arch = f"sm_{capability[0]}{capability[1]}"
        if arch not in report["compiled_arches"]:
            raise RuntimeError(f"CUDA torch wheel lacks native {arch} support")
        torch.cuda.reset_peak_memory_stats(0)
        x = torch.randn(8, 8, device="cuda", requires_grad=True)
        x.square().mean().backward()
        if x.grad is None or not torch.isfinite(x.grad).all().item():
            raise RuntimeError("CUDA device backward pass produced invalid gradients")
        report["device_backward_passed"] = True

        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from app.topics.taxonomy import load_taxonomy

        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
        cache_dir = Path(os.environ.get("HF_HUB_CACHE", str(CACHE_ROOT / "hub")))
        cache_dir.mkdir(parents=True, exist_ok=True)
        if download:
            info = HfApi().model_info(model_id, revision=revision, timeout=15)
            pinned_revision = info.sha
            if not pinned_revision or len(pinned_revision) != 40:
                raise RuntimeError("Official HFL repository did not supply a full revision SHA")
            config_path = hf_hub_download(
                repo_id=model_id, filename="config.json", revision=pinned_revision,
                cache_dir=cache_dir, etag_timeout=15,
            )
            snapshot = snapshot_download(
                repo_id=model_id, revision=pinned_revision, cache_dir=cache_dir,
                etag_timeout=15,
                allow_patterns=["config.json", "tokenizer*.json", "special_tokens_map.json",
                                "vocab.txt", "model.safetensors", "model-*.safetensors",
                                "model.safetensors.index.json", "pytorch_model.bin",
                                "pytorch_model.bin.index.json"],
            )
        else:
            if not revision or len(revision) != 40:
                raise ValueError("Offline preflight requires --revision with a full commit SHA")
            pinned_revision = revision
            snapshot = snapshot_download(
                repo_id=model_id, revision=pinned_revision, cache_dir=cache_dir,
                local_files_only=True,
            )
            config_path = str(Path(snapshot) / "config.json")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        report["model_revision"] = pinned_revision
        report["model_type"] = config.get("model_type")
        if report["model_type"] != "bert":
            raise RuntimeError("Official HFL config has unexpected model_type")
        taxonomy = load_taxonomy()
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, trust_remote_code=False, local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            snapshot, num_labels=len(taxonomy.labels),
            problem_type="multi_label_classification",
            id2label={i: name for i, name in enumerate(taxonomy.labels)},
            label2id={name: i for i, name in enumerate(taxonomy.labels)},
            trust_remote_code=False, local_files_only=True,
        )
        report["parameter_count"] = sum(p.numel() for p in model.parameters())
        report["trainable_parameter_count"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        if report["parameter_count"] != report["trainable_parameter_count"]:
            raise RuntimeError("Base model contains frozen parameters")
        batch = tokenizer(["训练环境反向验证"], return_tensors="pt").to("cuda")
        target = torch.zeros((1, len(taxonomy.labels)), dtype=torch.float32, device="cuda")
        model.to("cuda")(**batch, labels=target).loss.backward()
        if not any(p.grad is not None for p in model.base_model.parameters()):
            raise RuntimeError("Base model did not receive gradients")
        report["backward_passed"] = True
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if "torch" in sys.modules and report["cuda_available"]:
            report["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated(0)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run_preflight(args.model, args.download, args.revision)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
