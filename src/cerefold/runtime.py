"""Single-machine orchestration with isolated resident GPU workers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading

from .cli import MODELS, isolated_env, release_root
from .common import digest, file_hash, now, write_json
from .config import (
    BACKEND_DIR,
    BACKEND_ENV,
    MODEL_CHECKPOINT_SHA256,
    default_seeds,
    load_config,
    preset,
    resolve_sampling,
    sampling_controls_enabled,
)
from .dataset import read_manifest, verify_bundle
from .predictions import candidates
from .queue import Queue


BOOTSTRAP = (
    "import importlib,sys;sys.path.insert(0,sys.argv.pop(1));"
    "importlib.import_module(sys.argv.pop(1)).main()"
)


def source_identity(root: Path) -> str:
    records = {}
    for folder in ("src", "third_party"):
        base = root / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or any(
                part in ("__pycache__", ".git", ".pytest_cache") or part.endswith(".egg-info")
                for part in path.parts
            ):
                continue
            if path.suffix in (".pyc", ".pyo"):
                continue
            records[path.relative_to(root).as_posix()] = file_hash(path)
    return digest(records)


def model_assets(local: dict, model: str) -> dict:
    entry = local["assets"][model]
    required = [Path(entry["checkpoint"])]
    common = Path(entry["root"]) / "common"
    required += [
        common / name
        for name in (
            "components.cif",
            "components.cif.rdkit_mol.pkl",
            "release_date_cache.json",
            "obsolete_to_successor.json",
        )
    ]
    records = {}
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {model} offline asset: {path}")
        records[path.name] = {"sha256": file_hash(path), "bytes": path.stat().st_size}
    allowed_digests = MODEL_CHECKPOINT_SHA256.get(model)
    if allowed_digests is not None and records[Path(entry["checkpoint"]).name]["sha256"] not in allowed_digests:
        raise ValueError(f"{model}: checkpoint SHA256 differs from the released protocol")
    return records


def scoring_assets(local: dict, dataset: str) -> dict:
    records = {}
    if dataset == "cofold_arena":
        for name in ("ccd.lmdb", "taxonomy.lmdb"):
            path = Path(local["tinyprot_cache"]) / name / "data.mdb"
            if not path.is_file():
                raise FileNotFoundError(f"Missing offline tinyprot resource: {path}")
            records[name] = {"sha256": file_hash(path), "bytes": path.stat().st_size}
    return records


def environment_identity(local: dict, env_name: str) -> dict:
    prefix, env = child_environment(local, env_name)
    code = (
        'import importlib.metadata as m,json,sys,pathlib;'
        'packages=sorted((d.metadata["Name"].lower(),d.version) for d in m.distributions());'
        'conda=[json.loads(p.read_text()) for p in sorted((pathlib.Path(sys.prefix)/"conda-meta").glob("*.json"))];'
        'print(json.dumps({"python":sys.version,"packages":packages,"conda":'
        '[(r["name"],r["version"],r["build"]) for r in conda]}))'
    )
    result = subprocess.run(
        [str(prefix / "bin/python"), "-c", code],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout)


def child_environment(local: dict, env_name: str, device: str | None = None):
    root = release_root()
    prefix = Path(local["envs_root"]) / env_name
    env = isolated_env(prefix, root)
    for key in list(env):
        if key.startswith(
            (
                "PTX_",
                "FPF_",
                "PF_",
                "CUEQ_",
                "DIT_",
                "TRIATTN_",
                "TRIMUL_",
                "MOL_ACCEL",
                "CEREFOLD_ACCEL_",
                "OPT_CORE_",
                "TMN_",
            )
        ) or key == "SAVE_TRAJ":
            env.pop(key, None)
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env.update(
        PYTHONHASHSEED="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS=str(local["threads_per_gpu"]),
        MKL_NUM_THREADS=str(local["threads_per_gpu"]),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CEREFOLD_DATA_ROOT=local["data_root"],
        TINYPROT_CACHE=local["tinyprot_cache"],
    )
    cache = Path(local["cache_root"])
    for path in (cache, cache / "torch_extensions" / env_name, cache / "triton" / env_name):
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".writable-{os.getpid()}-{threading.get_ident()}"
        probe.write_text("")
        probe.unlink()
    env.update(
        XDG_CACHE_HOME=str(cache),
        TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions" / env_name),
        TRITON_CACHE_DIR=str(cache / "triton" / env_name),
    )
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = device
    return prefix, env


def visible_devices(local: dict, model: str) -> list[dict]:
    prefix, env = child_environment(local, BACKEND_ENV[model])
    result = subprocess.run(
        [
            str(prefix / "bin/python"),
            "-c",
            'import torch,json;print("CEREFOLD_GPUS="+json.dumps([{"name":torch.cuda.get_device_name(i),'
            '"capability":torch.cuda.get_device_capability(i)} for i in range(torch.cuda.device_count())]))',
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    payload = next(
        line.split("=", 1)[1] for line in result.stdout.splitlines() if line.startswith("CEREFOLD_GPUS=")
    )
    devices = json.loads(payload)
    if not devices:
        raise RuntimeError("No CUDA GPUs are visible; export CUDA_VISIBLE_DEVICES before running")
    selected = env.get("CUDA_VISIBLE_DEVICES")
    tokens = [s.strip() for s in selected.split(",")] if selected is not None else list(map(str, range(len(devices))))
    if len(tokens) != len(devices) or len(set(tokens)) != len(tokens) or any(not t for t in tokens):
        raise ValueError("CUDA_VISIBLE_DEVICES does not map uniquely to the discovered devices")
    return [dict(info, token=token) for token, info in zip(tokens, devices)]


class Worker:
    def __init__(self, settings_path: Path, local: dict, model: str, device: str, index: int):
        self.log = (settings_path.parent / "logs" / f"{model}-gpu-{index}.log").open("a")
        prefix, env = child_environment(local, BACKEND_ENV[model], device)
        root = release_root()
        command = [
            str(prefix / "bin/python"),
            "-u",
            "-c",
            BOOTSTRAP,
            str(root / "src"),
            "cerefold.worker",
            str(settings_path),
            model,
            f"gpu_{index}",
        ]
        self.process = subprocess.Popen(
            command,
            env=env,
            cwd=root / "third_party" / BACKEND_DIR[model],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

    def ready(self):
        try:
            ready = self.response()
            if ready.get("state") != "ready":
                raise RuntimeError(f"Worker initialization failed: {ready}")
        except BaseException:
            self.close()
            raise

    def interrupt(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def response(self) -> dict:
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"Model worker exited ({self.process.poll()}); see {self.log.name}")
            self.log.write(line)
            self.log.flush()
            if line.startswith("CEREFOLD_RESULT="):
                return json.loads(line.partition("=")[2])

    def run(self, task: dict) -> dict:
        self.process.stdin.write(json.dumps(task) + "\n")
        self.process.stdin.flush()
        return self.response()

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.log.close()


def predict(settings_path: Path, settings: dict, queue: Queue):
    local = settings["local"]
    for model in settings["models"]:
        dump = settings_path.parent / "predictions" / model
        for row in queue.rows(model):
            if row["state"] == "done":
                try:
                    actual = candidates(dump, row["complex_id"], row["seed"], settings["n_sample"])
                    receipt = json.loads(
                        (dump / row["complex_id"] / f"seed_{row['seed']}" / "receipt.json").read_text()
                    )
                    if receipt["run_fingerprint"] != settings["fingerprint"] or actual != receipt["candidates"]:
                        raise ValueError("Prediction receipt does not match actual outputs")
                except (ValueError, KeyError, OSError, RuntimeError):
                    queue.reset(row)
        if not any(row["state"] == "pending" for row in queue.rows(model)):
            continue
        pending = sum(row["state"] == "pending" for row in queue.rows(model))
        devices = visible_devices(local, model)[:pending]
        stamp = now().replace(":", "")
        write_json(settings_path.parent / "provenance" / f"{model}-devices-{stamp}.json", devices)
        stop = threading.Event()
        active = set()
        active_lock = threading.Lock()

        def execute(pair):
            index, info = pair
            worker = None
            task = None
            try:
                worker = Worker(settings_path, local, model, info["token"], index)
                with active_lock:
                    active.add(worker)
                worker.ready()
                while not stop.is_set():
                    task = queue.claim(model, info["token"])
                    if task is None:
                        break
                    result = worker.run(task)
                    queue.finish(task, result["state"], result.get("error"))
                    cid, seed = task["complex_id"], task["seed"]
                    write_json(
                        settings_path.parent / "state" / model / cid / f"{seed}.json",
                        {**result, "updated": now(), "device": info["token"]},
                    )
                    if result["state"] == "oom":
                        write_json(
                            dump / cid / "oom_skip.json",
                            {
                                "reason": "CUDA OOM",
                                "seed": seed,
                                "scope": "whole_complex_all_seeds_and_samples",
                                "error": result.get("error"),
                                "at": now(),
                            },
                        )
                        worker.close()
                        with active_lock:
                            active.discard(worker)
                        worker = None
                        if not stop.is_set() and any(r["state"] == "pending" for r in queue.rows(model)):
                            worker = Worker(settings_path, local, model, info["token"], index)
                            with active_lock:
                                active.add(worker)
                            worker.ready()
                    print(f"[{model} GPU {info['token']}] {cid} seed={seed}: {result['state']}", flush=True)
                    if result["state"] == "failed":
                        stop.set()
                    if worker is None:
                        break
            except BaseException as exc:
                stop.set()
                if task is not None:
                    queue.finish(task, "failed", str(exc))
                raise
            finally:
                if worker is not None:
                    worker.close()
                    with active_lock:
                        active.discard(worker)

        pool = ThreadPoolExecutor(max_workers=len(devices))
        try:
            for future in as_completed([pool.submit(execute, pair) for pair in enumerate(devices)]):
                future.result()
        except BaseException:
            stop.set()
            with active_lock:
                for worker in active:
                    worker.interrupt()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        if stop.is_set():
            raise RuntimeError(f"{model}: inference incomplete; inspect logs and state files")


def prepare(args, local: dict, run_dir: Path) -> dict:
    bundle = Path(local["data_root"]) / args.dataset
    evidence = verify_bundle(bundle)
    manifest = read_manifest(bundle)
    catalog = release_root() / "datasets" / args.dataset / "manifest.json"
    if manifest["id"] != args.dataset or not catalog.is_file() or file_hash(catalog) != evidence["manifest_sha256"]:
        raise ValueError("Dataset differs from the frozen release manifest; obtain the matching bundle")
    ids = manifest["complex_ids"]
    if args.complex_ids:
        selected = args.complex_ids.split(",")
        if len(set(selected)) != len(selected) or set(selected) - set(ids):
            raise ValueError("Requested complex IDs are duplicated or outside this dataset")
        ids = sorted(selected)
    if args.limit:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        ids = ids[: args.limit]
    exclusions = manifest.get("evaluation_exclusions", [])
    excluded = {entry["complex_id"] for entry in exclusions}
    ids = [cid for cid in ids if cid not in excluded]
    full_eligible = len(set(manifest["complex_ids"]) - excluded)
    if not ids:
        raise ValueError("No eligible complexes remain after evaluation exclusions")
    models = list(MODELS) if args.model == "all" else [args.model]
    defaults = default_seeds(args.dataset, models)
    seeds = defaults
    if args.seeds is not None:
        seeds = [int(s) for s in args.seeds.split(",")]
        if len(seeds) != len(set(seeds)) or any(not 0 <= s < 2**32 for s in seeds):
            raise ValueError("Seeds must be unique uint32 values")
    if args.samples < 1:
        raise ValueError("Samples must be positive")
    mol_accel = getattr(args, "mol_acceleration", "accelerated")
    sampling = resolve_sampling(
        sampler_mode=getattr(args, "sampler", "edm"),
        fks=getattr(args, "fks", False),
        fks_strength=getattr(args, "fks_strength", 4.0),
        fks_ess_threshold=getattr(args, "fks_ess_threshold", 0.6),
        fks_reward_steps=getattr(args, "fks_reward_steps", None),
        fks_rejuvenation_scale=getattr(args, "fks_rejuvenation_scale", 0.0),
        perturb_mode=getattr(args, "perturb_mode", "both"),
        perturb_scale=getattr(args, "perturb_scale", 0.1),
        perturb_single_scale=getattr(args, "perturb_single_scale", 1.0),
        perturb_pair_scale=getattr(args, "perturb_pair_scale", 1.0),
        perturb_t_min=getattr(args, "perturb_t_min", 0.2),
        perturb_t_max=getattr(args, "perturb_t_max", 0.8),
        n_sample=args.samples,
    )
    if sampling_controls_enabled(sampling) and mol_accel == "accelerated":
        print("Sampling controls enabled: acceleration and conditioning caches are disabled", flush=True)
    identities = {m: model_assets(local, m) for m in models}
    env_names = sorted({BACKEND_ENV[m] for m in models} | {"cerefold-eval"})
    environments = {e: environment_identity(local, e) for e in env_names}
    science = {
        "schema_version": 1,
        "dataset": args.dataset,
        "manifest_sha256": evidence["manifest_sha256"],
        "complex_ids": ids,
        "seeds": seeds,
        "n_sample": args.samples,
        "models": models,
        "presets": {
            m: preset(
                m,
                mol_acceleration=mol_accel,
                sampling=sampling,
                n_sample=args.samples,
            )
            for m in models
        },
        "assets": identities,
        "scoring_assets": scoring_assets(local, args.dataset),
        "environments": environments,
        "source_sha256": source_identity(release_root()),
        "python_hash_seed": 0,
        "scoring_version": 1,
        "oom_policy": "whole_complex",
        "protocol_exclusions": exclusions,
    }
    fingerprint = digest(science)
    path = run_dir / "run.json"
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError("Run fingerprint changed (code/data/weights/protocol); choose a new output directory")
        created = previous["created_at"]
    else:
        created = now()
    settings = {
        **science,
        "local": local,
        "bundle": str(bundle),
        "fingerprint": fingerprint,
        "created_at": created,
        "subset": len(ids) != full_eligible,
        "full_eligible_complexes": full_eligible,
        "full_dataset_complexes": len(manifest["complex_ids"]),
        "standard_sampling": (
            seeds == defaults
            and args.samples == 5
            and not sampling_controls_enabled(sampling)
        ),
    }
    write_json(path, settings)
    write_json(run_dir / "provenance" / "dataset-validation.json", evidence)
    write_json(
        run_dir / "provenance" / "invocations" / (now().replace(":", "") + ".json"),
        {
            "at": now(),
            "local": local,
            "stage": args.stage,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "fingerprint": fingerprint,
        },
    )
    return settings


def run(args) -> int:
    run_dir = args.output.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("logs", "state", "provenance"):
        (run_dir / name).mkdir(exist_ok=True)
    lock = (run_dir / ".controller.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another controller is using this output directory") from None
    local = load_config(args.config)
    queue = Queue(run_dir / "tasks.json")
    settings = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")

    original_signal = signal.signal(signal.SIGTERM, interrupted)
    try:
        settings = prepare(args, local, run_dir)
        queue.initialize(settings["models"], settings["complex_ids"], settings["seeds"])
        if args.stage in ("all", "predict"):
            predict(run_dir / "run.json", settings, queue)
        if args.stage in ("all", "evaluate"):
            from .evaluation import evaluate

            evaluate(run_dir, settings, queue)
        from .report import summarize

        summary = summarize(run_dir, settings, queue, requested_stage=args.stage)
        if summary["status"] in ("complete", "predictions_complete"):
            (run_dir / "error.json").unlink(missing_ok=True)
        return 0 if summary["status"] in ("complete", "predictions_complete") else 1
    except BaseException as exc:
        failure = {"error": str(exc), "at": now()}
        write_json(run_dir / "error.json", failure)
        write_json(run_dir / "provenance/errors" / (failure["at"].replace(":", "") + ".json"), failure)
        if settings is not None:
            from .report import summarize

            summarize(run_dir, settings, queue, error=str(exc), requested_stage=args.stage)
        raise
    finally:
        signal.signal(signal.SIGTERM, original_signal)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
