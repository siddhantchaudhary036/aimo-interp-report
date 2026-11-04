"""Print the per-arm markdown table from PREREG-EVAL summary.json (Siddhant's agent).

  uv run python SIDDHANT_WORK/tools/prereg_table.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
s = json.loads((ROOT / "SIDDHANT_WORK/experiments/PREREG-EVAL-2026-10-10/summary.json").read_text(encoding="utf-8"))


def f(x, d=3):
    return "n/a" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


print("| Arm | Run | Sign | pb-acc [95% CI] | cb pb-acc | acc | AUROC [95% CI] | perm p | Holm p | rand-label/problem (sel.) "
      "| best control | problem-mean | within-model bal-acc Qwen/DeepSeek/Olmo | Spearman vs max_drop | tau_full | A1 gate |")
print("|" + "---|" * 16)
for n, a in s["arms"].items():
    ci, ac = a["pb_acc_ci"], a["auroc_ci"]
    wm = a["within_model"]
    wm_txt = " / ".join(f(wm.get(k)) for k in ("Qwen3.5-4B", "DeepSeek-R1-0528-Qwen3-8B", "Olmo-3-7B-Think"))
    gate = "PASS" if a["gate_passed"] else "FAIL"
    if a.get("soft") is not None:
        gate += f" (soft {'yes' if a['soft']['passed'] else 'no'})"
    print(f"| {n} | {a['run']} | {a['sign']:+d} | {f(a['pb_acc'])} [{ci[0]:.2f}, {ci[1]:.2f}] | {f(a['class_balanced_pb_acc'])} "
          f"| {f(a['accuracy'])} | {f(a['auroc'])} [{ac[0]:.2f}, {ac[1]:.2f}] | {f(a['perm_p'], 4)} | {f(a['perm_p_holm'], 3)} "
          f"| {f(a['rlpp_mean'])} ({a['selectivity']:+.3f}) | {a['best_control']['name']} {f(a['best_control']['problem_balanced_accuracy'])} "
          f"| {f(a['problem_mean_control'])} | {wm_txt} | {f(a['spearman_max_drop'])} | {f(a['tau_full'], 4)} | {gate} |")
c8 = s["arms"].get("C8", {}).get("bundle_tau_other_K") or {}
print("\nC8 bundle tau for other K:", {k: v["tau_full"] for k, v in c8.items()})
print("controls:", {k: round(v["problem_balanced_accuracy"], 3) for k, v in s["controls"].items()})
