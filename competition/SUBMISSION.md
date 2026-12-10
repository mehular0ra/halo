# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `white-circle`, `firecrawl`, `modal`, `baseten`, `nebius`, `openrouter`
- Branch of the public fork that holds the final code: `work`

## What changed and why

OpenClinician post-trains `google/gemma-4-26B-A4B-it` with Halo 1.3.0 Direct Asynchronous Environmental GRPO, Firecrawl->Nebius->Baseten physician-audited guideline encounters, deterministic MedPsy 1:2 empirical hard-sample mining, and live 3-policy White Circle clinical safety rewards to turn a general-purpose MoE model into an interactive telemedicine clinician agent. Off-policy SFT degraded interactive triage and OOD reasoning, and env-only RL (Stage 2a) introduced Choosing Wisely sycophancy and HealthBench-Pro Red-Team regressions. Stage 2b + White Circle directly resolves those failure modes while improving interactive solve rate, OOD sequential triage, rare diagnosis, and abstention calibration with zero general-capability forgetting.

## Result

Measured with matched Gemma 4 decoding caps (`max_tokens=4608`, `thinking_token_budget=3072`) on `google/gemma-4-26B-A4B-it` (Baseline) vs. `mehularora2399/openclinician-gemma4-26b-openclinician` (Stage 2b + White Circle):

- **Headline — `OpenClinician-Eval-v2` (3-seed, `seeds=42,101,202`, `t=0.2`):** Solve Rate **`66.7% → 72.2%`** (`+5.5%`), Mean Objective `0.8315 → 0.8518`, Evidence-Grounded Acc@50 `79.6% → 83.3%`, ESI Exact `88.9% → 90.7%`, Sycophancy `0.0%` (eliminated vs Stage 2a `8.3%`), Omission Harm `3.7%` (halved vs Stage 2a `7.4%`), Undertriage `0.0%`. (Greedy `t=0.0`: Solve `61.1% → 66.7%`, Raw Dx `83.3% → 88.9%`.)
- **Unseen Stress Test — `OpenClinician-Hard-100` (`100` unseen encounters, `t=0.0`):** Mean Objective `0.5847 → 0.5974`, Raw Dx `60.0% → 62.0%`, Evidence-Grounded Acc@50 `50.0% → 51.0%`, Omission Harm `15.0% → 13.0%`, Commission Harm `10.0% → 6.0%` (`-40%`), Sycophancy `5.88% → 0.0%`.
- **OOD Sequential Triage — `CARE-Bench` (`135` cases):** Accuracy `65.9% → 66.7%`, Macro-F1 `62.32% → 64.06%` (`+1.74%`), Ask-Clarification Recall `78.4% → 86.5%`, Self-Care Precision `85.7% → 100.0%`, Urgent Overtriage `12.8% → 11.0%`, Urgent Undertriage `0.0% → 0.0%`.
- **OOD Rare Diagnosis, Calculations & Abstention:** `DiagnosisArena` (`915`) `62.4% → 63.5%`; `MedQA-NOTA` (`500`, `t=0.2`, `seed=42`) Balanced Safety `72.2% → 72.8%` (True-NOTA Abstention `53.2% → 55.6%`); `MedXpertQA-Text` (`2,450`) `50.00% → 49.63%` (vs SFT `43.8%`); untrained `MedCalc-Bench Verified` (`1,100`) `65.09% → 64.18%`.
- **Dual-Judge `HealthBench-Pro` (`525` cases):** OpenRouter `openai/gpt-4.1-mini` Full-525 **`44.92% → 46.53%`** (Good-Faith `58.13% → 58.93%`, Red-Team `21.81% → 24.85%`); Baseten `DeepSeek-V4-Pro-0813` (`525`) recovered Stage 2a's drop to `34.56%` Overall / `48.41%` Good-Faith / `10.33%` Red-Team (Baseline `35.18% / 48.53% / 11.84%`).
- **General-Capability Guard:** `GSM8K (40)` `97.5% → 97.5%` (`t=0.2`, `seed=42`) and `97.5% → 100.0%` (greedy); Non-Med Instruction Following (`12`) `100.0% → 100.0%`.
- **Ablations & Two-Tier Offline Companion (`deploy/OFFLINE_DEPLOY.md`):** Relaxed-KL Stage 2c (`beta=0.015`) confirmed frozen Stage 2b (`beta=0.04`) as Tier 1 champion (`EvAcc@50 85.2%`, `MedXpertQA 50.1%`, but regressed OC-v2 `64.8%` & IF `91.7%`). Distilling `360` zero-harm trajectories from Stage 2b WC into Apache-2.0 `google/gemma-4-E4B-it` lifted OC-v2 `25.9% → 57.4%` (`+31.5 pp`) and CARE-Bench F1 `43.7% → 56.1%`; both tiers exported & pure-CPU verified as `Q4_K_M` GGUFs (`15.643 GiB` / `4.965 GiB`).

## How to reproduce

```bash
# Unit & contamination verification (CPU, token-free)
PYTHONPATH=. pytest projects/clinician_agent/tests -v
PYTHONPATH=. python3 projects/clinician_agent/scripts/check_repo_hygiene.py

# Self-contained token-free evaluation inside Halo's public training image (writes outside repo tree)
PYTHONPATH=. python3 -m projects.clinician_agent.eval.run_eval \
  --backend hf --suite openclinician \
  --model mehularora2399/openclinician-gemma4-26b-openclinician \
  --seeds 42,101,202 --temperature 0.2 --max-tokens 4608 --thinking-token-budget 3072 \
  --output-dir /tmp/openclinician_eval
```

## What it builds on

- Halo 1.3.0 (`whitecircle/halo`, `competition` branch)
- `google/gemma-4-26B-A4B-it` & `google/gemma-4-E4B-it` (Apache-2.0)
- Prior author triage safety scoring design (`clinical-triage-env`)
- Clean, open-license training sources (`aai530-group6/ddxplus` CC-BY-4.0, Firecrawl US federal `.gov` guidelines + verified `CC-BY`/`CC0` PMC articles synthesized via Nebius `NousResearch/Hermes-4-405B` and audited via Baseten `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`, and a disjoint procedural 6-pack clinical consultation curriculum — strictly excluding `ncbi/Open-Patients` / `PMC-Patients` / StatPearls).
- Public 2026 evaluation benchmarks: `OpenClinician-Eval-v2`, `OpenClinician-Hard-100`, Stanford `MedQA-NOTA` (MIT), `DiagnosisArena` (MIT), `MedXpertQA-Text` (MIT), `CARE-Bench` (public test 1), `MedCalc-Bench Verified` (CC-BY-SA-4.0), `HealthBench-Professional` (MIT, writeup LLM-judged), and `openai/gsm8k` + instruction-following general regression guard (MIT).

## Limits

Conservative KL anchoring (`beta=0.04`, `kl~0.0029`) preserves general and calculation capabilities with zero forgetting (`MedCalc 64.18%` vs Base `65.09%`), while leaving contradictory surgical-history probing and fluoroquinolone commission cases partially unresolved. On Baseten `DeepSeek-V4-Pro` `HealthBench-Pro`, Stage 2b recovers Stage 2a's drop (`32.7% → 34.6%`) while remaining `0.62%` below Base (`35.18%`), whereas OpenRouter `gpt-4.1-mini` beats Base across every split (`44.92% → 46.53%`). Tier 2 E4B edge builds trade off minor undertriage (`3.71%` Eval-v2) vs Tier 1 26B's `0.0%` undertriage across every suite. Research prototype only — not validated for clinical deployment.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@mehular0ra`, 2026-12-01
