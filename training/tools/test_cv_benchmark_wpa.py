#!/usr/bin/env python3
"""Synthetic checks for the REC-S-018 extension of the grouped-cv-benchmark skill.

Runs the real skill script (`.kiro/skills/grouped-cv-benchmark/scripts/cv_benchmark.py`) as a
subprocess on generated data and checks the new outputs (WPA, within-problem permutation p,
random-label-per-problem control) plus backward compatibility of the old results.json keys:

  planted        a within-problem signal (feature = label + noise)  -> WPA high, p low
  shuffled       the same features, labels shuffled across rows      -> WPA ~ 0.5, p high
  between_only   feature constant within a problem (problem mean)    -> WPA = 0.5 (ties), p high
  floor_small    the real RUN-S-008 floor file, if present           -> WPA not estimable, pb-acc 0.632

Outputs go to a temp dir (not experiments/, so the scoreboard ignores them). With
`--summary-dir DIR` the per-case numbers are also written to DIR/synthetic_wpa_test.json.

Run from the repo root:
  .venv\\Scripts\\python SIDDHANT_WORK/tools/test_cv_benchmark_wpa.py --summary-dir SIDDHANT_WORK/experiments/RUN-S-009
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
REPO = WORK.parent
SKILL = REPO / ".kiro" / "skills" / "grouped-cv-benchmark" / "scripts" / "cv_benchmark.py"
FLOOR_SMALL = WORK / "features" / "floor_small.csv"
MODELS = ["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
          "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"]
SUMMARY: dict[str, dict] = {}

# The old results.json keys that scoreboard.py, session_brief.py and the notes rely on.
OLD_TOP_KEYS = {
    "schema_version", "exp_id", "created", "agent", "description", "tags", "features_file",
    "features_sha256", "feature_columns", "n_features", "n_rows", "n_problems",
    "n_dropped_unlabeled", "label_positive_rate", "cv", "model", "metrics", "ci", "controls",
    "best_control", "permutation_p", "n_permutations", "per_config", "gate", "git_commit",
    "runtime_seconds",
}
OLD_GATE_KEYS = {"passed", "min", "margin", "max_p", "reasons"}
OLD_CONTROLS = {"always_true", "always_false", "config_prior", "problem_text"}


def synthetic(case: str, seed: int = 0, n_problems: int = 28) -> pd.DataFrame:
    """28 problems x 4 small models. Labels depend on a per-problem difficulty plus per-row
    noise, so most problems are mixed (unlike the real small train, which has 0 mixed)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_problems):
        difficulty = rng.normal()
        text = f"problem {i} " + " ".join(f"tok{i}_{j}" for j in range(6))
        for model in MODELS:
            y = int(difficulty + rng.normal() > -0.6)
            rows.append({"problem": text, "model_id": model, "reasoning_effort": "default", "is_robust": y})
    frame = pd.DataFrame(rows)
    y = frame["is_robust"].to_numpy()
    if case in {"planted", "shuffled"}:
        frame["f_signal"] = 1.5 * (y - 0.5) + rng.normal(size=len(frame))
        frame["f_noise"] = rng.normal(size=len(frame))
        if case == "shuffled":
            frame["is_robust"] = rng.permutation(y)
    elif case == "between_only":
        means = frame.groupby("problem")["is_robust"].transform("mean").to_numpy()
        per_problem = {p: rng.normal(scale=0.1) for p in frame["problem"].unique()}
        frame["f_signal"] = means + frame["problem"].map(per_problem).to_numpy()
    else:
        raise ValueError(case)
    return frame


def run_skill(features: Path, out_dir: Path, exp_id: str, extra: list[str] | None = None) -> tuple[dict, float]:
    cmd = [sys.executable, str(SKILL), "--features", str(features), "--exp-id", exp_id,
           "--description", f"REC-S-018 synthetic check: {exp_id}", "--out-dir", str(out_dir),
           "--permutations", "50", "--bootstrap", "200", "--rlpp-draws", "20",
           "--wp-permutations", "10000", *(extra or [])]
    started = time.time()
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8")
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise AssertionError(f"cv_benchmark failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout)
    return json.loads((out_dir / "results.json").read_text(encoding="utf-8")), elapsed


def summarize(name: str, result: dict, elapsed: float) -> None:
    rlpp = result.get("random_label_per_problem") or {}
    SUMMARY[name] = {
        "wpa": result["wpa"]["wpa"],
        "n_pairs": result["wpa"]["n_pairs"],
        "n_pairs_cross_model": result["wpa"]["n_pairs_cross_model"],
        "n_mixed_problems": result["wpa"]["n_mixed_problems"],
        "wp_permutation_p": result["wpa"]["permutation_p"],
        "pb_acc": result["metrics"]["problem_balanced_accuracy"],
        "row_permutation_p": result["permutation_p"],
        "rlpp_pb_acc_mean": rlpp.get("problem_balanced_accuracy_mean"),
        "selectivity": rlpp.get("selectivity"),
        "gate_passed": result["gate"]["passed"],
        "gate_wpa_passed": result["gate"]["wpa_passed"],
        "seconds": round(elapsed, 1),
    }


class CvBenchmarkWpaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="cvb_wpa_")
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run_case(self, case: str) -> dict:
        path = self.root / f"{case}.csv"
        synthetic(case).to_csv(path, index=False)
        result, elapsed = run_skill(path, self.root / case, f"synthetic-{case}")
        summarize(case, result, elapsed)
        return result

    def _assert_backward_compatible(self, result: dict) -> None:
        self.assertTrue(OLD_TOP_KEYS <= set(result), OLD_TOP_KEYS - set(result))
        self.assertTrue(OLD_GATE_KEYS <= set(result["gate"]))
        self.assertTrue(OLD_CONTROLS <= set(result["controls"]))
        # the new control must not enter `controls`, or best_control / the gate margin would change
        self.assertEqual(set(result["controls"]), OLD_CONTROLS)
        sys.path.insert(0, str(REPO / ".kiro" / "hooks" / "scripts"))
        import scoreboard  # noqa: PLC0415
        self.assertEqual(scoreboard.best_control(result)[0], result["best_control"]["name"])

    def test_midranks_and_u_match_pair_count(self):
        """The vectorized permutation relies on hits = U = sum(pos midranks) - k(k+1)/2."""
        import importlib.util  # noqa: PLC0415
        from scipy.stats import rankdata  # noqa: PLC0415
        spec = importlib.util.spec_from_file_location("cvb_under_test", SKILL)
        cvb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cvb)
        rng = np.random.default_rng(1)
        for _ in range(300):
            n = int(rng.integers(2, 9))
            score = rng.integers(0, 4, n).astype(float)  # many ties on purpose
            y = rng.integers(0, 2, n)
            self.assertTrue(np.allclose(cvb._midranks(score), rankdata(score)))
            summary, blocks = cvb.within_problem_pairs(
                score, y, np.zeros(n, int), np.arange(n).astype(str), np.full(n, "default"))
            if blocks:
                ranks, k = blocks[0]
                self.assertAlmostEqual(ranks[y == 1].sum() - k * (k + 1) / 2, summary["concordant"])

    def test_planted_within_problem_signal(self):
        result = self._run_case("planted")
        self._assert_backward_compatible(result)
        wpa = result["wpa"]
        self.assertGreater(wpa["n_pairs"], 40)
        self.assertEqual(wpa["n_pairs"], wpa["n_pairs_cross_model"])  # one row per model per problem
        self.assertGreaterEqual(wpa["wpa"], 0.75)
        self.assertLess(wpa["permutation_p"], 0.01)
        self.assertTrue(result["gate"]["wpa_passed"])
        self.assertGreater(result["random_label_per_problem"]["selectivity"], 0.10)

    def test_shuffled_labels(self):
        result = self._run_case("shuffled")
        self._assert_backward_compatible(result)
        wpa = result["wpa"]
        self.assertTrue(0.35 <= wpa["wpa"] <= 0.65, wpa["wpa"])
        self.assertGreater(wpa["permutation_p"], 0.10)
        self.assertFalse(result["gate"]["wpa_passed"])

    def test_between_problem_only_signal(self):
        result = self._run_case("between_only")
        wpa = result["wpa"]
        self.assertAlmostEqual(wpa["wpa"], 0.5, places=6)  # constant within problem -> all ties
        self.assertGreater(wpa["permutation_p"], 0.5)
        self.assertFalse(result["gate"]["wpa_passed"])

    @unittest.skipUnless(FLOOR_SMALL.exists(), "floor_small.csv not built (REC-S-004)")
    def test_real_floor_small_not_estimable(self):
        result, elapsed = run_skill(FLOOR_SMALL, self.root / "floor_small", "floor-small-recheck",
                                    ["--group-col", "family_text", "--permutations", "200"])
        summarize("floor_small", result, elapsed)
        self._assert_backward_compatible(result)
        self.assertIsNone(result["wpa"]["wpa"])
        self.assertEqual(result["wpa"]["n_pairs"], 0)
        self.assertIsNone(result["wpa"]["permutation_p"])
        self.assertIsNone(result["gate"]["wpa_passed"])
        # unchanged pb-acc numbers vs RUN-S-008 (same file, same seed)
        self.assertAlmostEqual(result["metrics"]["problem_balanced_accuracy"], 0.6316, places=3)
        self.assertEqual(result["best_control"]["name"], "always_true")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-dir", type=Path, default=None)
    args, rest = parser.parse_known_args()
    program = unittest.main(argv=[sys.argv[0], "-v", *rest], exit=False)
    ok = program.result.wasSuccessful()
    print(json.dumps(SUMMARY, indent=2))
    if args.summary_dir is not None:
        out = args.summary_dir if args.summary_dir.is_absolute() else REPO / args.summary_dir
        out.mkdir(parents=True, exist_ok=True)
        (out / "synthetic_wpa_test.json").write_text(
            json.dumps({"tests_passed": ok, "cases": SUMMARY}, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
