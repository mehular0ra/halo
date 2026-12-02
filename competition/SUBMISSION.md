# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `white-circle`, `firecrawl`, `modal`, `baseten`, `nebius`, `openrouter`, `lovable`
- Team lead: `@mehular0ra`
- Branch of the public fork that holds the final code: `work`

## What changed and why

OpenClinician post-trains `google/gemma-4-26B-A4B-it` with Halo 1.3.0 (Stage 1 LoRA SFT followed by Stage 2 Async Environmental GRPO with White Circle full-trajectory clinical safety policies) to turn a general-purpose MoE model into an interactive telemedicine clinician agent. Rather than answering static multiple-choice questions, the agent actively gathers missing patient history, orders targeted labs/exams, inspects structured multimodal imaging reports, screens life-threatening red flags, and outputs calibrated ESI 1–5 triage and management plans.

## Result

_Pending measured 3-seed baseline and post-trained evaluation runs._

## How to reproduce

```bash
# Pending finalized one-command eval and training launch lines once datasets and runs complete.
PYTHONPATH=. pytest projects/clinician_agent/tests -v
```

## What it builds on

- Halo 1.3.0 (`whitecircle/halo`, `competition` branch)
- `google/gemma-4-26B-A4B-it` (Apache-2.0)
- Prior author triage safety scoring design (`clinical-triage-env`)
- Open-license medical data sources (`ncbi/Open-Patients`, `FreedomIntelligence/PubMedVision`, `TsinghuaC3I/MedXpertQA`, `openai/healthbench`, `SamuelSchmidgall/AgentClinic`) — exact versions and splits will be pinned upon dataset publication.

## Limits

_Pending post-training evaluation and general-capability regression audit._

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: `@mehular0ra`, 2026-12-01 (teammates' handles and dates to be added upon onboarding)
