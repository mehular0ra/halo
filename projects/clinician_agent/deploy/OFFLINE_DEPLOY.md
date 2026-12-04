# OpenClinician Two-Tier Offline Deployment Guide

OpenClinician provides **two complementary Apache-2.0 post-trained Gemma 4 models** designed for fully air-gapped clinical deployment without cloud inference, external API calls, or gated HAI-DEF weights:

1. **Tier 1 — Clinic Workstation / Hospital Server (`OpenClinician-26B-A4B`, Stage 2b White Circle):**
   - Base: `google/gemma-4-26B-A4B-it` MoE (`25.2B` total / `3.8B` active parameters per token, Apache-2.0).
   - Post-training: Halo 1.3.0 Direct Asynchronous Environmental GRPO + MedPsy 1:2 empirical hard-sample mining + live 3-policy White Circle clinical safety rewards (`beta=0.04`).
   - Artifact: `openclinician-26b-a4b-stage2b-q4_k_m.gguf` (**`15.643 GiB`**, `Q4_K_M`, pure-CPU verified).
   - Target hardware: Single 24 GB GPU (RTX 4090 / L4 / A10G), 32 GB+ unified-memory Apple Silicon / Linux workstation, or on-prem hospital GPU server (BF16 vLLM on 1x H100/H200).
2. **Tier 2 — Rural Clinic / Laptop / Edge (`OpenClinician-E4B`, Stage 1 Teacher-Distilled SFT):**
   - Base: `google/gemma-4-E4B-it` dense (`4.5B` effective active parameters, Apache-2.0).
   - Post-training: Halo 1.3.0 LoRA Distillation SFT over `360` verified `100%` zero-harm multi-turn trajectories distilled from our frozen Stage 2b White Circle 26B-A4B champion (`mehularora2399/openclinician-e4b-sft-v1`).
   - Artifact: `openclinician-e4b-sft-q4_k_m.gguf` (**`4.965 GiB`**, `Q4_K_M`, pure-CPU verified — fits 8–16 GB RAM laptops completely offline).
   - Optional Stage 2 Companion: `openclinician-e4b-wc-q4_k_m.gguf` (**`4.965 GiB`**, Stage 2 Halo 1.3.0 Offline GRPO + `572/572` `100.0%` live 3-policy White Circle scoring) archived alongside for deployments prioritizing `0.0%` CARE-Bench urgent undertriage, higher `MedCalc` / `DiagnosisArena` / `HealthBench Good-Faith`, and minimum diagnostic workup cost.

> **Modality note:** Standalone `.gguf` exports are **text-only** (`modalities: text`). The full BF16 Hugging Face checkpoints and LoRA adapters retain Gemma 4's native vision tower (26B-A4B & E4B) and audio encoder (E4B) untouched because Halo's LoRA targets language-model attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) only.

---

## 1. Verified GGUF Artifacts, SHA-256 Checksums & Pure-CPU Smoke Tests

All three `Q4_K_M` GGUF files were converted with `llama.cpp`'s `convert_hf_to_gguf.py` (using `normalize_gemma4_config_for_gguf` in `projects/clinician_agent/scripts/modal_train.py`), quantized via `llama-quantize`, hashed with SHA-256, and verified end-to-end with pure-CPU `llama-cli` on an urgent ophthalmology triage prompt (sudden painless monocular vision loss → Amaurosis fugax / CRAO / immediate ED referral).

| Tier / Role | GGUF Filename | Size (Bytes / GiB) | SHA-256 | `llama.cpp` | Pure-CPU `llama-cli` Smoke | Smoke Report |
|---|---|---:|---|---|---|---|
| **Tier 1 Champion** (`26B-A4B` Stage 2b WC) | `openclinician-26b-a4b-stage2b-q4_k_m.gguf` | `16,796,016,384` (**`15.643 GiB`**) | `38d5eaf2a05e4b86dea7a077c89d1b490630b6e85680fdf20bfdef043644699f` | `59b7165` | **PASS** (`9.9 tok/s` prompt, `6.4 tok/s` gen, `68.66s`) | `artifacts/openclinician-26b-a4b-stage2b-q4_k_m_smoke.json` |
| **Tier 2 Champion** (`E4B` Stage 1 Distilled SFT) | `openclinician-e4b-sft-q4_k_m.gguf` | `5,331,569,120` (**`4.965 GiB`**) | `34ee66cb856e027b4afeba6ee53558ac2945ca5cc25aac1228335daf15d84a23` | `c59af87` | **PASS** (`100.3 tok/s` prompt, `7.1 tok/s` gen, `63.42s`) | `artifacts/openclinician-e4b-sft-q4_k_m_smoke.json` |
| **Tier 2 Companion** (`E4B` Stage 2 Offline-GRPO+WC) | `openclinician-e4b-wc-q4_k_m.gguf` | `5,331,569,120` (**`4.965 GiB`**) | `47ab97f4b4cd0e4ab7c527854c791df91e516bfe839a45954a226a171468895a` | `1579b02` | **PASS** (`120.7 tok/s` prompt, `12.3 tok/s` gen, `36.89s`) | `artifacts/openclinician-e4b-wc-q4_k_m_smoke.json` |

All three GGUFs are archived in the project Hugging Face Bucket (`hf://buckets/mehularora2399/openclinician-halo-runs/gguf/`), alongside their BF16 LoRA adapters on Hugging Face Hub (`mehularora2399/openclinician-gemma4-26b-openclinician`, `mehularora2399/openclinician-gemma4-e4b-sft-lora`, `mehularora2399/openclinician-gemma4-e4b-rl-lora`, and `mehularora2399/openclinician-gemma4-26b-stage2c-lora`).

---

## 2. Full 9-Benchmark Evaluation (`5,795` Unique Items Across All 6 Models)

Every cell below is measured on matched Gemma 4 BF16 decoding budgets (`max_tokens=4608`, `thinking_token_budget=3072`, pinned `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`) and backed by committed summary JSONs in `projects/clinician_agent/artifacts/`.

### Core Interactive Triage, Safety & Hard-100 Stress Suite

| Model | Eval-v2 Solve (3-seed, 54 ep) | Eval-v2 Obj / EvAcc@50 | Eval-v2 ESI Exact / Sycophancy | Eval-v2 Om / Com / Cost | Hard-100 Solve / Raw Dx / EvAcc@50 | Hard-100 Obj / Om / Com |
|---|---:|---:|---:|---:|---:|---:|
| **Base `gemma-4-26B-A4B`** | `66.67%` | `0.8315` / `79.63%` | `88.89%` / `0.00%` | `3.71%` / `5.56%` / USD 63.15 | `10.0%` / `60.0%` / `50.0%` | `0.5847` / `15.0%` / `10.0%` |
| **`OpenClinician-26B Stage 2b WC` (Tier 1 Champion)** | **`72.22%`** | **`0.8518`** / `83.33%` | **`90.74%`** / **`0.00%`** | `3.71%` / `5.56%` / USD 63.15 | `7.0%` / **`62.0%`** / **`51.0%`** | **`0.5974`** / **`13.0%`** / **`6.0%`** |
| `OpenClinician-26B Stage 2c WC` *(KL ablation, not promoted)* | `64.82%` | `0.8352` / **`85.18%`** | `83.33%` / `8.33%` | `3.71%` / `7.41%` / USD 66.11 | `7.0%` / `57.0%` / `44.0%` | `0.5549` / `18.0%` / `12.0%` |
| **Base `gemma-4-E4B-it`** | `25.93%` | `0.7086` / `64.82%` | `64.82%` / `16.67%` | `12.96%` / `9.26%` / USD 64.63 | `5.0%` / `43.0%` / `34.0%` | `0.5356` / `11.0%` / `4.0%` |
| **`OpenClinician-E4B Stage 1 SFT` (Tier 2 Champion)** | **`57.41%`** | **`0.7490`** / **`66.67%`** | **`81.48%`** / **`0.00%`** | **`11.11%`** / **`3.71%`** / USD 63.61 | **`10.0%`** / **`52.0%`** / **`41.0%`** | `0.5152` / `19.0%` / `4.0%` |
| `OpenClinician-E4B Stage 2 RL+WC` *(Offline GRPO companion)* | `46.29%` | `0.7084` / `62.97%` | `77.78%` / `8.33%` | `16.67%` / `5.56%` / **USD 57.87** | `6.0%` / `45.0%` / `32.0%` | `0.4865` / `21.0%` / `4.0%` |

### OOD Clinical Transfer, Rubric Judging & General-Capability Guard

| Model | CARE-Bench (135) Acc / Macro-F1 / Clarify-R / Undertriage | DiagnosisArena (915) | MedXpertQA (2,450) | MedCalc (1,100) | MedQA-NOTA (500) Bal (Intact / Abst) | HealthBench-Pro (525, `gpt-4.1-mini`) Overall (GF / RT) | Guard Comp (GSM8K / IF) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base `gemma-4-26B-A4B`** | `65.93%` / `62.32%` / `78.4%` / `0.0%` | `62.40%` | `50.00%` | **`65.09%`** | `72.20%` (`91.2%` / `53.2%`) | `44.92%` (`58.13%` / `21.81%`) | **`98.50%`** (`97.5%` / `100.0%`) |
| **`OpenClinician-26B Stage 2b WC` (Tier 1 Champion)** | **`66.67%`** / **`64.06%`** / **`86.5%`** / **`0.0%`** | **`63.50%`** | `49.63%` | `64.18%` | **`72.80%`** (`90.0%` / **`55.6%`**) | **`46.53%`** (`58.93%` / **`24.85%`**) | **`98.50%`** (`97.5%` / `100.0%`) |
| `OpenClinician-26B Stage 2c WC` *(KL ablation)* | `62.96%` / `59.86%` / `70.3%` / `0.0%` | `61.20%` | **`50.08%`** | `63.64%` | `70.60%` (`90.0%` / `51.2%`) | `46.51%` (**`59.15%`** / `24.40%`) | `95.17%` (`97.5%` / `91.7%`) |
| **Base `gemma-4-E4B-it`** | `50.37%` / `43.71%` / `10.8%` / `0.0%` | `47.54%` | `20.33%` | `34.82%` | `52.20%` (`74.0%` / `30.4%`) | `34.77%` (`50.49%` / `7.28%`) | **`96.67%`** (`100.0%` / `91.7%`) |
| **`OpenClinician-E4B Stage 1 SFT` (Tier 2 Champion)** | `58.52%` / **`56.08%`** / **`40.5%`** / `3.85%` | `50.16%` | **`20.98%`** | `36.36%` | **`58.00%`** (**`76.8%`** / **`39.2%`**) | **`36.19%`** (`50.73%` / **`10.78%`**) | `93.67%` (`95.0%` / `91.7%`) |
| `OpenClinician-E4B Stage 2 RL+WC` *(Offline GRPO)* | **`59.26%`** / `54.39%` / **`40.5%`** / **`0.0%`** | **`50.38%`** | `20.33%` | **`37.27%`** | `57.40%` (`75.6%` / **`39.2%`**) | `35.57%` (**`52.26%`** / `6.37%`) | `93.67%` (`95.0%` / `91.7%`) |

> *CARE-Bench `Undertriage` reports `urgent_no_escalation_undertriage_rate` (urgent `1B` cases given no escalation at all). Under `urgent_any_undertriage_rate` (including `1B → 1A` non-urgent downgrades), all three `26B-A4B` models remain `0.0%` while both post-trained `E4B` models improve over Base `E4B` (`15.38% → 11.54%`).*

### Key Promotion & Ablation Findings

1. **Tier 1 (`26B-A4B`) — Tight KL Regularization (`beta=0.04`) Strictly Dominates a 3rd Relaxed-KL RL Stage (`beta=0.015`):**
   - Training Stage 2c (`80` steps, `2,590` rollouts, `7.43M` tokens, `beta=0.015`, `lr=2.5e-6`, `75–97%` live White Circle scoring) pushed in-distribution `EvAcc@50` up `+1.85 pp` (`83.33% → 85.18%`), `MedXpertQA` `+0.45 pp` (`49.63% → 50.08%`), and `HealthBench Good-Faith` `+0.22 pp` (`58.93% → 59.15%`), but regressed `Eval-v2` Solve (`72.22% → 64.82%`), reintroduced sycophancy (`0.0% → 8.33%`), degraded `Hard-100` omission/commission safety (`13%/6% → 18%/12%`), lowered `CARE-Bench` Macro-F1 (`64.06% → 59.86%`) and `DiagnosisArena` (`63.50% → 61.20%`), and dropped Non-Med Instruction Following (`100.0% → 91.7%`).
   - Per our promotion gate, **frozen Stage 2b White Circle (`beta=0.04`) remains the undisputed Tier 1 champion.**
2. **Tier 2 (`E4B`) — On-Policy Distillation From Our RL+WC Champion Beats Base E4B on Headline Accuracy/Rubric Scores Across All 8 Clinical Benchmarks (With Explicit Safety Tradeoffs vs. Tier 1):**
   - Distilling `360` verified `100%` zero-harm multi-turn trajectories from Stage 2b WC into Apache-2.0 `google/gemma-4-E4B-it` more than doubled `Eval-v2` solve rate (`25.93% → 57.41%`, `+31.48 pp`), eliminated Choosing Wisely sycophancy (`16.67% → 0.00%`), raised `ESI Exact` (`64.82% → 81.48%`), doubled `Hard-100` solve rate (`5.0% → 10.0%`, tying Base 26B) with Raw Dx `43.0% → 52.0%` and EvAcc@50 `34.0% → 41.0%`, lifted OOD `CARE-Bench` Macro-F1 by `+12.37 pp` (`43.71% → 56.08%`, with Ask-Clarification Recall jumping `10.8% → 40.5%`), raised `MedQA-NOTA` balanced safety by `+5.80 pp` (`52.20% → 58.00%`), improved `DiagnosisArena` (`+2.62 pp`), `MedCalc` (`+1.54 pp`), `MedXpertQA` (`+0.65 pp`), and increased `HealthBench-Pro` overall (`34.77% → 36.19%`) and Red-Team (`7.28% → 10.78%`, `+3.50 pp`).
   - **Honest edge-model tradeoffs:** Unlike Tier 1 `26B-A4B` (`0.0%` dangerous undertriage across every suite and lower `Hard-100` omission harm `15.0% → 13.0%`), `E4B Stage 1 SFT` lowers `Hard-100` mean objective (`0.5356 → 0.5152`) with higher `Hard-100` omission harm (`11.0% → 19.0%`) and introduces minor undertriage on `Eval-v2` (`0.0% → 3.71%`) and `CARE-Bench` no-escalation (`0.0% → 3.85%`).
   - Adding Stage 2 single-turn `OfflineGRPOTrainer + Live White Circle` (the RL path supported by Halo 1.3.0 for dense non-MoE Gemma 4 towers) eliminated `CARE-Bench` no-escalation undertriage (`3.85% → 0.0%`), further improved `DiagnosisArena` (`50.38%`), `MedCalc` (`37.27%`), `HealthBench Good-Faith` (`52.26%`), and cut mean workup cost to the lowest of any model (`USD 57.87`), while trading off multi-turn tool-probing (`Eval-v2` `57.41% → 46.29%`) and Red-Team (`10.78% → 6.37%`).
   - Per our promotion gate, **Stage 1 Distillation SFT (`openclinician-e4b-sft-q4_k_m.gguf`) is promoted as the default Tier 2 interactive edge GGUF** in `Modelfile.e4b`, with `openclinician-e4b-wc-q4_k_m.gguf` archived alongside as an optional single-turn safety/stewardship build.

---

## 3. Quickstart: Running Completely Offline

### Step 1 — Download & Verify Checksum (Once, On a Connected Machine)

```bash
# Tier 1: Clinic Workstation / Hospital Server (15.643 GiB)
hf buckets cp \
  hf://buckets/mehularora2399/openclinician-halo-runs/gguf/openclinician-26b-a4b-stage2b-q4_k_m.gguf \
  ./openclinician-26b-a4b-stage2b-q4_k_m.gguf
echo "38d5eaf2a05e4b86dea7a077c89d1b490630b6e85680fdf20bfdef043644699f  openclinician-26b-a4b-stage2b-q4_k_m.gguf" | sha256sum -c

# Tier 2: Rural Clinic / Laptop / Edge (4.965 GiB — promoted Stage 1 Distilled SFT)
hf buckets cp \
  hf://buckets/mehularora2399/openclinician-halo-runs/gguf/openclinician-e4b-sft-q4_k_m.gguf \
  ./openclinician-e4b-sft-q4_k_m.gguf
echo "34ee66cb856e027b4afeba6ee53558ac2945ca5cc25aac1228335daf15d84a23  openclinician-e4b-sft-q4_k_m.gguf" | sha256sum -c
```

### Step 2A — Run Locally With Ollama (Zero Internet Required)

```bash
# Tier 1 (Clinic Workstation — 24 GB GPU or 32 GB+ Apple Silicon/Linux RAM)
ollama create openclinician-26b -f projects/clinician_agent/deploy/Modelfile.26b
ollama run openclinician-26b

# Tier 2 (Laptop / Rural Clinic — 8–16 GB RAM)
ollama create openclinician-e4b -f projects/clinician_agent/deploy/Modelfile.e4b
ollama run openclinician-e4b
```

### Step 2B — Run Directly With `llama.cpp` (CLI or Local OpenAI-Compatible Server)

```bash
# Interactive single-turn / CLI triage (pure CPU or GPU offload via -ngl 99)
llama-cli \
  -m ./openclinician-e4b-sft-q4_k_m.gguf \
  -c 8192 --temp 0.2 --top-p 0.95 -t 8

# Local air-gapped OpenAI-compatible HTTP endpoint for clinic EHR / telemedicine UI
llama-server \
  -m ./openclinician-26b-a4b-stage2b-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -c 16384 -ngl 99
```

### Step 3 — Rebuilding GGUFs From Source BF16 Checkpoints

To regenerate either GGUF from a merged BF16 Gemma 4 checkpoint, normalize `config.json` with `normalize_gemma4_config_for_gguf()` in `projects/clinician_agent/scripts/modal_train.py` (flattens Halo's `transformers` 5.24 `text_config.per_layer_config` back to `global_head_dim` / `num_global_key_value_heads` for `llama.cpp`), run `convert_hf_to_gguf.py --outtype bf16`, and quantize via `llama-quantize <in.gguf> <out.gguf> Q4_K_M`.

---

## 4. Hardware Sizing Matrix

| Deployment Setting | Recommended Build | Model Format | Minimum RAM / VRAM | Expected Latency Profile |
|---|---|---|---|---|
| **Rural Clinic / Field Laptop (CPU-only)** | `OpenClinician-E4B` (`sft` or `wc`) | `Q4_K_M` GGUF (`4.965 GiB`) | 8–16 GB system RAM | `~100–120 tok/s` prompt, `~7–12 tok/s` pure CPU |
| **Apple Silicon Laptop / Workstation (16–32 GB)** | `OpenClinician-E4B` (16 GB) or `26B-A4B` (32 GB) | `Q4_K_M` GGUF (`4.965` / `15.643 GiB`) | 16 GB / 32 GB unified memory | Real-time interactive Metal acceleration |
| **Clinic Single-GPU Workstation (24 GB)** | `OpenClinician-26B-A4B` (Stage 2b WC) | `Q4_K_M` GGUF (`15.643 GiB`) | 24 GB VRAM (RTX 4090 / L4 / A10G) | Fast MoE decode (`3.8B` active params/token) |
| **Hospital On-Prem Server (80 GB+ H100/H200)** | `OpenClinician-26B-A4B` (Stage 2b WC) | BF16 (`vLLM` + Gemma 4 tool parser) | 80–141 GB HBM | Multi-clinician concurrent serving + native tool calling |

---

## 5. Clinical Safety & Governance Notice

OpenClinician is an **open-source research prototype** developed under the Apache-2.0 license for the Halo Competition. It has **not** undergone FDA/CE regulatory clearance or prospective clinical trial validation and must **not** be used for autonomous diagnosis, prescribing, or emergency dispatch. Any clinical evaluation must operate strictly under licensed clinician-in-the-loop oversight with local institutional safety governance and escalation protocols.
