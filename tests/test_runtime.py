"""Regression tests for scheduling, presets, feature validation, and evaluation rules."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("CEREFOLD_ROOT", str(Path(__file__).resolve().parents[1]))
from cerefold.cli import MODELS
from cerefold.common import file_hash
from cerefold.config import CHECKPOINT_SHA256, PRESETS, default_seeds, preset, resolve_sampling
from cerefold.dataset import verify_entry
from cerefold.queue import Queue
from cerefold.report import metrics, select_candidates, validated_scores
from cerefold.runtime import predict, source_identity
from cerefold.worker import native_arguments


class PresetTests(unittest.TestCase):
    def test_models_and_default_seeds(self):
        self.assertEqual(MODELS, ("mol-1-rsi", "protenix-v2-rsi"))
        self.assertEqual(set(PRESETS), set(MODELS))
        self.assertEqual(set(CHECKPOINT_SHA256), {"mol-1-rsi-v1", "mol-1-rsi-v2"})
        mol = [42, 2021, 333, 69, 1221]
        original = [42, 66, 101, 2024, 8888]
        for dataset in ("foldbench_abag", "foldbench_protein", "foldbench_ligand"):
            self.assertEqual(default_seeds(dataset, ["mol-1-rsi"]), mol)
            self.assertEqual(default_seeds(dataset, ["protenix-v2-rsi"]), original)
        for dataset in ("af3_ab", "pxmeter_ab"):
            self.assertEqual(default_seeds(dataset, list(MODELS)), original)
        self.assertEqual(default_seeds("cofold_arena", list(MODELS)), [42])

    def test_native_arguments_for_mol1_and_protenix(self):
        settings = {
            "n_sample": 5,
            "presets": {m: preset(m) for m in MODELS},
            "local": {
                "assets": {
                    m: {"root": f"/tmp/{m}", "checkpoint": f"/tmp/{m}.pt"} for m in MODELS
                }
            },
        }
        mol_args = native_arguments("mol-1-rsi", settings, Path("/tmp/w"), Path("/tmp/d"))
        self.assertIn("mol-1-rsi", mol_args)
        self.assertIn("fp32", mol_args)
        self.assertIn("--enable_tf32", mol_args)
        self.assertIn("--sample_diffusion.sampler_mode", mol_args)
        self.assertEqual(mol_args[mol_args.index("--sample_diffusion.sampler_mode") + 1], "edm")
        self.assertEqual(mol_args[mol_args.index("--sample_diffusion.sampler.fks_enable") + 1], "false")

        ptx_args = native_arguments("protenix-v2-rsi", settings, Path("/tmp/w"), Path("/tmp/d"))
        self.assertIn("protenix-v2", ptx_args)
        self.assertIn("bf16", ptx_args)
        self.assertEqual(ptx_args[ptx_args.index("--enable_tf32") + 1], "true")
        self.assertEqual(ptx_args[ptx_args.index("--sample_diffusion.sampler_mode") + 1], "edm")
        self.assertEqual(ptx_args[ptx_args.index("--sample_diffusion.sampler.fks_enable") + 1], "false")

    def test_sampling_controls_disable_acceleration_and_forward_arguments(self):
        sampling = resolve_sampling(
            sampler_mode="boltz_perturb",
            fks=True,
            fks_strength=3.5,
            fks_reward_steps="120,160,190",
            perturb_mode="pair",
            perturb_scale=0.15,
            n_sample=5,
        )
        spec = preset("mol-1-rsi", mol_acceleration="accelerated", sampling=sampling, n_sample=5)
        self.assertEqual(spec["acceleration"], "off")
        self.assertEqual(spec["sampler_mode"], "boltz_perturb")
        self.assertTrue(spec["sampler"]["fks_enable"])
        self.assertEqual(spec["sampler"]["fks_reward_steps"], [120, 160, 190])
        settings = {
            "n_sample": 5,
            "presets": {"mol-1-rsi": spec},
            "local": {"assets": {"mol-1-rsi": {"root": "/tmp/mol-1-rsi", "checkpoint": "/tmp/mol-1-rsi.pt"}}},
        }
        mol_args = native_arguments("mol-1-rsi", settings, Path("/tmp/w"), Path("/tmp/d"))
        self.assertEqual(mol_args[mol_args.index("--sample_diffusion.sampler_mode") + 1], "boltz_perturb")
        self.assertEqual(mol_args[mol_args.index("--sample_diffusion.sampler.fks_enable") + 1], "true")
        self.assertEqual(mol_args[mol_args.index("--sample_diffusion.sampler.fks_reward_steps") + 1], "120,160,190")
        self.assertEqual(mol_args[mol_args.index("--sample_diffusion.sampler.perturb_mode") + 1], "pair")
        self.assertEqual(mol_args[mol_args.index("--sample_diffusion.sampler.perturb_scale") + 1], "0.15")

        ptx_spec = preset("protenix-v2-rsi", mol_acceleration="accelerated", sampling=sampling, n_sample=5)
        self.assertEqual(ptx_spec["acceleration"], "off")
        self.assertEqual(ptx_spec["sampler_mode"], "boltz_perturb")
        self.assertTrue(ptx_spec["sampler"]["fks_enable"])

    def test_invalid_sampling_options_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least two samples"):
            resolve_sampling(fks=True, n_sample=1)
        with self.assertRaisesRegex(ValueError, "ESS threshold"):
            resolve_sampling(fks=True, fks_ess_threshold=0.0, n_sample=5)
        with self.assertRaisesRegex(ValueError, "distinct 1-based"):
            resolve_sampling(fks=True, fks_reward_steps="150,150", n_sample=5)
        with self.assertRaisesRegex(ValueError, "distinct 1-based"):
            resolve_sampling(fks=True, fks_reward_steps="201", n_step=200, n_sample=5)
        with self.assertRaisesRegex(ValueError, "Perturbation window"):
            resolve_sampling(sampler_mode="boltz_perturb", perturb_t_min=0.8, perturb_t_max=0.2)
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            resolve_sampling(sampler_mode="boltz_perturb", perturb_scale=-0.1)


class QueueTests(unittest.TestCase):
    def test_mixed_foldbench_seeds_survive_resume_and_validate_per_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seeds = default_seeds("foldbench_abag", list(MODELS))
            queue = Queue(root / "tasks.json")
            queue.initialize(MODELS, ["a"], seeds)
            queue = Queue(root / "tasks.json")
            settings = dict(dataset="foldbench_abag", seeds=seeds, n_sample=1, complex_ids=["a"], fingerprint="x")
            targets = [dict(pdb_id="a", interface_chain_id_1="A", interface_chain_id_2="B")]
            for model, expected in [
                ("mol-1-rsi", [42, 2021, 333, 69, 1221]),
                ("protenix-v2-rsi", [42, 66, 101, 2024, 8888]),
            ]:
                rows = []
                while task := queue.claim(model, "0"):
                    rows.append(dict(complex_id="a", chain1="A", chain2="B", seed=task["seed"], sample=0))
                    queue.finish(task, "done")
                self.assertEqual([row["seed"] for row in rows], expected)
                folder = root / "evaluation" / model
                folder.mkdir(parents=True)
                (folder / "scores.json").write_text(json.dumps(dict(fingerprint="x", rows=rows)))
                self.assertEqual(validated_scores(root, settings, model, set(), targets), rows)

    def test_concurrent_claims_are_unique_and_oom_excludes_whole_complex(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = Queue(Path(directory) / "tasks.json")
            queue.initialize(["m"], ["a", "b"], [42, 66, 101, 2024, 8888])

            def work(device):
                result = []
                while task := queue.claim("m", str(device)):
                    result.append((task["complex_id"], task["seed"]))
                    queue.finish(task, "done")
                return result

            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                claimed = sum(list(pool.map(work, range(5))), [])
            self.assertEqual(len(claimed), 10)
            self.assertEqual(len(set(claimed)), 10)
            queue.finish({"model": "m", "complex_id": "a", "seed": 42}, "oom", "real CUDA OOM")
            queue.finish({"model": "m", "complex_id": "a", "seed": 66}, "done")
            states = queue.rows()
            self.assertEqual(sum(r["state"] == "oom" for r in states), 5)
            self.assertEqual(sum(r["state"] == "done" for r in states), 5)

    def test_interrupted_and_failed_tasks_resume_but_completed_tasks_stay(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = Queue(Path(directory) / "tasks.json")
            queue.initialize(["m"], ["a"], [42, 66])
            done = queue.claim("m", "GPU-uuid")
            queue.finish(done, "done")
            queue.claim("m", "3")
            queue.initialize(["m"], ["a"], [42, 66])
            self.assertEqual([r["state"] for r in queue.rows()], ["done", "pending"])


class MetricTests(unittest.TestCase):
    def row(self, **extra):
        return dict(
            complex_id="a", chain1="A", chain2="B", seed=42, sample=0,
            ranking_score=0.8, ptm=0.8, iptm=0.8, **extra,
        )

    def test_ligand_best_selects_minimum_rmsd_before_joint_success(self):
        rows = [
            self.row(lrmsd=1.0, lddt_pli=0.1),
            dict(self.row(lrmsd=1.5, lddt_pli=0.9), sample=1, ranking_score=0.7),
        ]
        m, chosen = metrics(rows, "foldbench_ligand")
        self.assertEqual(chosen[0]["best"]["sample"], 0)
        self.assertEqual(m["best_successes"], 0)

    def test_ligand_strict_boundaries_and_unassigned_failure(self):
        for rmsd, lddt in [(2.0, 0.9), (1.0, 0.8), (None, 0.0)]:
            self.assertEqual(metrics([self.row(lrmsd=rmsd, lddt_pli=lddt)], "foldbench_ligand")[0]["rank_successes"], 0)

    def test_arena_top1_uses_ptm_iptm_not_native_ranking(self):
        rows = [
            dict(self.row(dockq=0.9), ranking_score=1.0, ptm=0.1, iptm=0.1),
            dict(self.row(dockq=0.1), sample=1, ranking_score=0.1, ptm=0.9, iptm=0.9),
        ]
        chosen = select_candidates(rows, arena=True)[0]
        self.assertEqual(chosen["rank"]["sample"], 1)
        self.assertEqual(chosen["best"]["sample"], 0)

    def test_missing_or_duplicate_candidate_score_is_not_a_valid_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "evaluation/m"
            folder.mkdir(parents=True)
            path = folder / "scores.json"
            settings = {"fingerprint": "x", "complex_ids": ["a"], "seeds": [42], "n_sample": 2, "dataset": "foldbench_protein"}
            targets = [dict(pdb_id="a", interface_chain_id_1="A", interface_chain_id_2="B")]
            for rows in [[self.row(dockq=0.9)], [self.row(dockq=0.9)] * 2]:
                path.write_text(json.dumps({"fingerprint": "x", "rows": rows}))
                with self.assertRaises(ValueError):
                    validated_scores(Path(directory), settings, "m", set(), targets)


class FeatureTests(unittest.TestCase):
    def test_mismatched_template_cutoff_is_rejected(self):
        sequence = "ACDEFG"
        sha = hashlib.sha256(sequence.encode()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory)
            (entry / "metadata.json").write_text(
                json.dumps(
                    {
                        "sequence": sequence,
                        "sequence_sha256": sha,
                        "template_max_date": "2023-01-01",
                        "templates": [],
                        "template_state": "empty",
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "Template date policy mismatch"):
                verify_entry(entry, sha, sequence, "2021-09-30")

    def test_feature_entry_verifies_msa_and_template_integrity(self):
        sequence = "ACDEFG"
        sha = hashlib.sha256(sequence.encode()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory)
            for kind in ("paired", "unpaired"):
                (entry / (kind + ".a3m")).write_text(">query\n" + sequence + "\n")
            meta = {
                "sequence": sequence,
                "sequence_sha256": sha,
                "template_max_date": "2021-09-30",
                "templates": [],
                "template_state": "empty",
                "msa": {k: {"sha256": file_hash(entry / (k + ".a3m"))} for k in ("paired", "unpaired")},
            }
            (entry / "metadata.json").write_text(json.dumps(meta))
            verify_entry(entry, sha, sequence, "2021-09-30")
            (entry / "unpaired.a3m").write_text(">query\nAAAAAA\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_entry(entry, sha, sequence, "2021-09-30")


class ControllerTests(unittest.TestCase):
    def test_eight_workers_preserve_device_tokens_and_claim_each_task_once(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            queue = Queue(folder / "tasks.json")
            queue.initialize(["m"], ["a", "b", "c", "d"], [42, 66])
            settings = {"local": {}, "models": ["m"], "n_sample": 5, "fingerprint": "x"}
            tokens = ["0", "2", "3", "5", "7", "9", "11", "13"]
            barrier = threading.Barrier(8, timeout=15)
            workers, claimed = [], []

            class NativeWorker:
                def __init__(self, path, local, model, device, index):
                    self.device = device
                    self.closed = False
                    workers.append(self)

                def ready(self):
                    barrier.wait()

                def run(self, task):
                    claimed.append((task["complex_id"], task["seed"]))
                    barrier.wait()
                    return {"state": "done"}

                def close(self):
                    self.closed = True

            with patch("cerefold.runtime.Worker", NativeWorker), patch(
                "cerefold.runtime.visible_devices", return_value=[{"token": v} for v in tokens]
            ):
                predict(folder / "run.json", settings, queue)
            self.assertEqual(len(claimed), 8)
            self.assertEqual(len(set(claimed)), 8)
            self.assertEqual({w.device for w in workers}, set(tokens))
            self.assertTrue(all(w.closed for w in workers))
            self.assertTrue(all(r["state"] == "done" for r in queue.rows()))

    def exercise(self, outcome):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            queue = Queue(folder / "tasks.json")
            queue.initialize(["m"], ["a", "b"], [42, 66])
            settings = {"local": {}, "models": ["m"], "n_sample": 5, "fingerprint": "x"}
            workers = []

            class NativeWorker:
                def __init__(self, *args):
                    self.tasks = []
                    self.closed = False
                    workers.append(self)

                def ready(self):
                    pass

                def run(self, task):
                    self.tasks.append(task["complex_id"])
                    return {"state": outcome if task["complex_id"] == "a" else "done"}

                def close(self):
                    self.closed = True

            with patch("cerefold.runtime.Worker", NativeWorker), patch(
                "cerefold.runtime.visible_devices", return_value=[{"token": "GPU-uuid"}]
            ):
                if outcome == "failed":
                    with self.assertRaisesRegex(RuntimeError, "inference incomplete"):
                        predict(folder / "run.json", settings, queue)
                else:
                    predict(folder / "run.json", settings, queue)
            self.assertTrue(all(w.closed for w in workers))
            return queue.rows(), [w.tasks for w in workers]

    def test_oom_restarts_worker_and_preserves_other_complex_coverage(self):
        rows, workers = self.exercise("oom")
        self.assertEqual([r["state"] for r in rows], ["oom", "oom", "done", "done"])
        self.assertEqual(workers, [["a"], ["b", "b"]])

    def test_non_oom_failure_stops_claiming_and_remains_incomplete(self):
        rows, workers = self.exercise("failed")
        self.assertEqual([r["state"] for r in rows], ["failed", "pending", "pending", "pending"])
        self.assertEqual(workers, [["a"]])

    def test_shipped_native_binary_changes_invalidate_run_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "third_party/m/kernels/build/kernel.so"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"original")
            before = source_identity(root)
            binary.write_bytes(b"changed")
            self.assertNotEqual(source_identity(root), before)


if __name__ == "__main__":
    unittest.main()
