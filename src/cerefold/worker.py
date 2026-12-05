"""One resident model worker on one visible GPU; JSON task requests on stdin."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

from .common import write_json
from .config import MOL1_ACCELERATION_ENV, sampling_controls_enabled
from .features import build_model_input
from .predictions import candidates


def is_cuda_oom(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError)


def native_arguments(model: str, settings: dict, work: Path, dump: Path) -> list[str]:
    if model not in ("mol-1-rsi", "protenix-v2-rsi"):
        raise ValueError(f"Unsupported model: {model}")
    p = settings["presets"][model]
    asset = settings["local"]["assets"][model]
    if model == "mol-1-rsi":
        argv = [
            "--model_name", "mol-1-rsi",
            "--input_json_path", str(work / "batch.json"),
            "--dump_dir", str(dump),
            "--load_checkpoint_path", asset["checkpoint"],
            "--seeds", "42",
            "--use_seeds_in_json", "true",
            "--dtype", p["dtype"],
            "--model.N_cycle", str(p["n_cycle"]),
            "--sample_diffusion.N_step", str(p["n_step"]),
            "--sample_diffusion.N_sample", str(settings["n_sample"]),
            "--use_msa", "true",
            "--use_template", str(p["use_template"]).lower(),
            "--msa_pair_as_unpair", "true",
            "--num_workers", "0",
            "--enable_tf32", "false",
            "--need_atom_confidence", "false",
            "--sorted_by_ranking_score", "false",
        ]
    else:
        argv = [
            "--model_name", "protenix-v2",
            "--input_json_path", str(work / "batch.json"),
            "--dump_dir", str(dump),
            "--seeds", "42",
            "--use_seeds_in_json", "true",
            "--dtype", p["dtype"],
            "--model.N_cycle", str(p["n_cycle"]),
            "--sample_diffusion.N_step", str(p["n_step"]),
            "--sample_diffusion.N_sample", str(settings["n_sample"]),
            "--use_msa", "true",
            "--use_template", str(p["use_template"]).lower(),
            "--msa_pair_as_unpair", "true",
            "--num_workers", "0",
            "--triangle_attention", "cuequivariance",
            "--triangle_multiplicative", "cuequivariance",
            "--enable_diffusion_shared_vars_cache", "false",
            "--enable_efficient_fusion", "true",
            "--enable_tf32", "true" if p["dtype"] == "bf16" else "false",
            "--mc_dropout_apply_rate", "0",
            "--need_atom_confidence", "false",
            "--sorted_by_ranking_score", "false",
        ]
    sampler_mode = p.get("sampler_mode", "edm")
    argv += ["--sample_diffusion.sampler_mode", str(sampler_mode)]
    for key, value in p.get("sampler", {}).items():
        if isinstance(value, bool):
            formatted = str(value).lower()
        elif isinstance(value, list):
            formatted = ",".join(map(str, value))
        else:
            formatted = str(value)
        argv += [f"--sample_diffusion.sampler.{key}", formatted]
    return argv


class Native:
    def __init__(self, model: str, settings: dict, work: Path, dump: Path):
        import torch
        import cuequivariance_torch  # noqa: F401
        import cuequivariance_ops_torch  # noqa: F401

        if torch.cuda.device_count() != 1:
            raise RuntimeError("A model worker requires exactly one visible GPU")
        if torch.cuda.get_device_capability() != (8, 0):
            raise RuntimeError("CereFold accelerated release currently requires A100/sm80")

        if model not in ("mol-1-rsi", "protenix-v2-rsi"):
            raise ValueError(f"Unsupported model: {model}")
        self.model = model
        self.settings = settings
        self.preset = settings["presets"][model]
        self.work = work
        self.dump = dump
        self.package = "mol" if model == "mol-1-rsi" else "protenix"

        asset = settings["local"]["assets"][model]
        checkpoint = Path(asset["checkpoint"]).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing model checkpoint: {checkpoint}")

        artifact = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
        if "model" not in artifact:
            raise ValueError(f"Checkpoint missing 'model' state_dict: {checkpoint}")
        if model == "mol-1-rsi":
            spec = artifact.get("inference")
            if spec is not None and spec.get("model") != "mol-1-rsi":
                raise ValueError(f"Checkpoint inference spec mismatch for {model}: {spec}")
        else:
            spec = artifact.get("inference")
            if spec is not None and spec.get("mode") != "edm":
                raise ValueError(f"Checkpoint inference mode mismatch for {model}: {spec}")
            if spec is None and artifact.get("flow_map"):
                raise ValueError("Weights without inference metadata must be ordinary diffusion weights")
        del artifact

        os.environ["CEREFOLD_CHECKPOINT_PATH"] = str(checkpoint)
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        from .native_layer_norm import install as install_ln

        install_ln(self.package)

        if model == "mol-1-rsi":
            os.environ["MOL_ROOT_DIR"] = asset["root"]
            os.environ["MOL_RSI_WEIGHTS"] = str(checkpoint)
            for key in list(os.environ):
                if key.startswith("MOL_ACCEL"):
                    os.environ.pop(key, None)
            if self.preset.get("acceleration", "accelerated") == "accelerated" and not sampling_controls_enabled(self.preset):
                os.environ.update(MOL1_ACCELERATION_ENV)
            else:
                os.environ["MOL_ACCEL"] = "off"
            os.environ["MOL_ACCEL_VENDOR"] = str(
                Path(os.environ["CEREFOLD_ROOT"]) / "third_party/mol-1-rsi/accel_vendor"
            )
            os.environ["MOL_ACCEL_REPORT"] = str(work / "acceleration.json")
            from runtime.mol_feature_runtime import install as install_mol_features
            from runtime.msa_species import apply as apply_mol_species
            import mol.runner.inference as inference

            install_mol_features()
            apply_mol_species("ncbi_taxid")
        else:
            ptx_dir = str(Path(os.environ["CEREFOLD_ROOT"]) / "third_party/protenix-v2-rsi")
            if ptx_dir not in sys.path:
                sys.path.insert(0, ptx_dir)
            os.environ["PROTENIX_ROOT_DIR"] = asset["root"]
            os.environ["RSI_WEIGHTS"] = str(checkpoint)
            if self.preset.get("acceleration", "accelerated") == "accelerated" and not sampling_controls_enabled(self.preset):
                os.environ["PROTENIX_ACCEL"] = "accelerated"
            else:
                os.environ["PROTENIX_ACCEL"] = "off"
            from msa_species import apply as apply_protenix_species
            import runner.inference as inference

            apply_protenix_species("ncbi_taxid")

        self.inference = inference

        def local_assets(config):
            for path in (config.data.ccd_components_file, config.data.ccd_components_rdkit_mol_file):
                if not Path(path).is_file():
                    raise FileNotFoundError(f"Missing offline CCD asset: {path}")
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing model checkpoint: {checkpoint}")

        if hasattr(inference, "download_inference_cache"):
            inference.download_inference_cache = local_assets

        captured = []
        original_main = inference.main
        original_argv = sys.argv
        try:
            inference.main = lambda cfg: captured.append(cfg)
            sys.argv = ["inference", *native_arguments(model, settings, work, dump)]
            inference.run()
        finally:
            inference.main = original_main
            sys.argv = original_argv

        self.config = captured[0]
        mmcif = work / "mmcif"
        mmcif.mkdir(exist_ok=True)
        self.config.data.template.prot_template_mmcif_dir = str(mmcif)
        self.config.data.template.prot_template_cache_dir = str(work / "template_cache")
        if hasattr(self.config.data.template, "fetch_remote"):
            self.config.data.template.fetch_remote = False

        self.runner = inference.InferenceRunner(self.config)
        self.runner.error_dir = str(work / "errors")
        Path(self.runner.error_dir).mkdir(exist_ok=True)

    def assemble(self, cid: str, seed: int) -> dict:
        bundle = Path(self.settings["bundle"])
        af3 = json.loads((bundle / "input_json" / f"{cid}.json").read_text())
        item = build_model_input(
            af3,
            cache_dir=bundle / "features",
            use_msa=True,
            use_template=self.preset["use_template"],
            seeds=[seed],
            template_out_dir=self.work / "features" / cid,
            msa_source="cache",
            template_source="cache",
        )[0]
        write_json(self.work / "batch.json", [item])
        return item

    def run(self, cid: str, seed: int) -> list[dict]:
        import torch
        from .native_layer_norm import MAX_ELEMENTS, snapshot

        norm_before = snapshot()
        item = self.assemble(cid, seed)
        config = copy.deepcopy(self.config)
        config.seeds = [seed]
        self.inference.seed_everything(seed=seed, deterministic=getattr(config, "deterministic", True))
        Path(self.runner.error_dir).mkdir(parents=True, exist_ok=True)
        for path in Path(self.runner.error_dir).glob("*.txt"):
            path.unlink()

        dataset_mod = importlib.import_module(self.package + ".data.inference.infer_dataloader")
        original_process = dataset_mod.InferenceDataset.process_one
        audit = {}
        failure = []

        def observe(dataset, single_sample_dict):
            try:
                data, atoms, timing = original_process(dataset, single_sample_dict)
            except BaseException as exc:
                failure.append(exc)
                raise
            audit["dimensions"] = {k: int(data[k]) for k in ("N_token", "N_atom", "N_msa", "N_asym")}
            audit["features"] = {}
            for key, value in data["input_feature_dict"].items():
                if torch.is_tensor(value):
                    value = value.detach().cpu().contiguous()
                    audit["features"][key] = {
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "sha256": hashlib.sha256(
                            value.reshape(-1).view(torch.uint8).numpy().tobytes()
                        ).hexdigest(),
                    }
            return data, atoms, timing

        dataset_mod.InferenceDataset.process_one = observe
        original_predict = self.runner.predict

        def predict(data):
            report = {"completed": False, "module_calls": {}}
            report["rng_before"] = {
                "torch_cpu": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                "torch_cuda": hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
            }
            handles = []
            wanted = ["msa_module"] + (["template_embedder"] if self.preset["use_template"] else [])
            for name in wanted:
                module = getattr(self.runner.model, name)

                def hook(module, args, output, label=name):
                    report["module_calls"][label] = report["module_calls"].get(label, 0) + 1

                handles.append(module.register_forward_hook(hook))
            try:
                output = original_predict(data)
                missing = set(wanted) - set(report["module_calls"])
                if missing:
                    raise RuntimeError(f"Model did not consume requested feature modules: {sorted(missing)}")
                report["completed"] = True
                return output
            except BaseException as exc:
                failure.append(exc)
                raise
            finally:
                for handle in handles:
                    handle.remove()
                audit["model_call"] = report

        self.runner.predict = predict
        try:
            self.inference.infer_predict(self.runner, config)
        except BaseException:
            if failure:
                raise failure[0]
            raise
        finally:
            self.runner.predict = original_predict
            dataset_mod.InferenceDataset.process_one = original_process

        if failure:
            raise failure[0]
        errors = "\n".join(p.read_text() for p in Path(self.runner.error_dir).glob("*.txt"))
        if errors:
            raise RuntimeError(errors)

        norm_after = snapshot()
        audit["layer_norm_chunking"] = {
            "max_elements_per_call": MAX_ELEMENTS,
            "guarded_calls": norm_after["calls"] - norm_before["calls"],
            "chunks": norm_after["chunks"] - norm_before["chunks"],
        }
        output = candidates(self.dump, cid, seed, self.settings["n_sample"])
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        for row in output:
            raw = MMCIF2Dict(row["prediction_path"])
            if not raw.get("_atom_site.id") or any(
                not math.isfinite(float(x)) for axis in "xyz" for x in raw["_atom_site.Cartn_" + axis]
            ):
                raise RuntimeError("Prediction contains missing or nonfinite atom coordinates")

        receipt = {
            "model": self.model,
            "complex_id": cid,
            "seed": seed,
            "preset": self.preset,
            "run_fingerprint": self.settings["fingerprint"],
            "audit": audit,
            "feature_provenance": item["featureProvenance"],
            "candidates": output,
        }
        write_json(self.dump / cid / f"seed_{seed}" / "receipt.json", receipt)
        return output


def main():
    settings = json.loads(Path(sys.argv[1]).read_text())
    model, worker_id = sys.argv[2:4]
    run_dir = Path(sys.argv[1]).parent
    work = run_dir / "work" / model / worker_id
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "batch.json", [])
    native = Native(model, settings, work, run_dir / "predictions" / model)
    print("CEREFOLD_RESULT=" + json.dumps({"state": "ready"}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        cid, seed = request["complex_id"], int(request["seed"])
        try:
            rows = native.run(cid, seed)
            result = {"state": "done", "candidates": len(rows)}
        except Exception as exc:
            result = {
                "state": "oom" if is_cuda_oom(exc) else "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            import torch

            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        print("CEREFOLD_RESULT=" + json.dumps(result), flush=True)
    if hasattr(native.runner, "close"):
        native.runner.close()


if __name__ == "__main__":
    main()
