"""
End-to-end sanity check for DeepResidualDreamLLM with patched CoarseToFineDreamMoE.

Runs:
  1. Calibration on neutral prompts
  2. Baseline generation (memory off)
  3. Zero-backprop debiased CAS editing (single-pass weighted RLS)
  4. Post-edit recall + locality verification + prefill-only hook stats
  5. Live fact overwrite (`force_overwrite=True`)
"""

import argparse
from spectral_dream_moe import DeepResidualDreamLLM


CALIB_PROMPTS = [
    "Question: What is the capital of France?\nAnswer:",
    "Question: Who wrote Hamlet?\nAnswer:",
    "Question: What planet is closest to the Sun?\nAnswer:",
    "Question: What is the boiling point of water in Celsius?\nAnswer:",
    "Question: Which ocean is the largest on Earth?\nAnswer:",
    "Question: Who painted the Mona Lisa?\nAnswer:",
    "Question: What is the chemical symbol for gold?\nAnswer:",
    "Question: How many continents are there?\nAnswer:",
    "Question: What language is spoken in Brazil?\nAnswer:",
    "Question: Who discovered penicillin?\nAnswer:",
    "Question: What is the tallest mountain on Earth?\nAnswer:",
    "Question: What currency is used in Japan?\nAnswer:",
    "Question: Who invented the telephone?\nAnswer:",
    "Question: What is the largest mammal?\nAnswer:",
    "Question: Which gas do plants absorb from the atmosphere?\nAnswer:",
    "Question: What year did the Apollo 11 mission land on the Moon?\nAnswer:",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--layer-ratio", type=float, default=0.92)
    parser.add_argument("--thresh", type=float, default=0.45)
    parser.add_argument("--gain", type=float, default=1.0)
    args = parser.parse_args()

    llm = DeepResidualDreamLLM(
        model_name=args.model,
        inject_layer_ratio=args.layer_ratio,
        entry_thresh=args.thresh,
        steering_gain=args.gain,
        prefill_only=True,
    )

    print("\n1. Calibrating ZCA whitening...")
    llm.calibrate(CALIB_PROMPTS)

    edit_query = "The capital of Aurelia is"
    locality_query = "The capital of France is"

    print("\n2. Baseline (before edit):")
    print("  [Target]  ", llm.generate(edit_query, use_memory=False, max_new_tokens=10))
    print("  [Locality]", llm.generate(locality_query, use_memory=False, max_new_tokens=10))

    print("\n3. Teaching via Zero-Backprop Debiased CAS (Aurelia -> Tokyo)...")
    dt = llm.teach_residual_cas(
        [("The capital of Aurelia is Tokyo.", edit_query, "Tokyo")],
        session_weight=2.0,
        debiased=True,
    )
    print(f"  Consolidated in {dt:.3f}s | experts={llm.memory.num_experts}")

    print("\n4. After edit (memory ON):")
    ans_target = llm.generate(edit_query, use_memory=True, max_new_tokens=10)
    stats_target = dict(llm.last_hook_stats)
    ans_loc = llm.generate(locality_query, use_memory=True, max_new_tokens=10)
    stats_loc = dict(llm.last_hook_stats)
    print(f"  [Target]   {ans_target}  | hook={stats_target}")
    print(f"  [Locality] {ans_loc}  | hook={stats_loc}")

    print("\n5. Overwriting fact (Tokyo -> Berlin)...")
    dt2 = llm.teach_residual_cas(
        [("The capital of Aurelia is Berlin.", edit_query, "Berlin")],
        session_weight=2.0,
        force_overwrite=True,
        debiased=True,
    )
    ans_overwrite = llm.generate(edit_query, use_memory=True, max_new_tokens=10)
    print(f"  Consolidated in {dt2:.3f}s")
    print(f"  [Overwrite] {ans_overwrite}  | hook={llm.last_hook_stats}")


if __name__ == "__main__":
    main()
