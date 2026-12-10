# Manta S23: Git checkout → mixed GPU workload → run summary

This repository contains a 150-second GAIFA demo workload, not an overnight benchmark. No private server addresses, credentials, logs, or checkpoints are included.

## Set up the run
1. Publish these files in a public repository. In a **private copy** of `pipeline.yaml`, replace the placeholder repository URL. Use `main` (or pin a reviewed commit after validating checkout). Upload the workflow YAML to the Manta project's Workspace; use it to create a DAG Pipeline. The first action checks out the public repo to `/mlsteam/workspace/s23-source`.
2. In the Manta project's Workspace, copy the contents of `s23-config.example.json` to **`s23-config.json`**. Set `chat_url` to the approved full `/v1/chat/completions` endpoint and `model` to its served model name. Confirm the WebApp is ready before starting the pipeline. Do **not** commit the edited config. If your approved endpoint needs a key, inject `NEMOTRON_API_KEY` through the platform's secret mechanism; a credentialed request requires HTTPS or a local tunnel. 
3. Make sure `medium` provides exactly one CUDA GPU and `micro` has no GPU. Prepare the PyTorch image; the Kubernetes runner needs access to the public Git repository and image registry. Run on the Kubernetes backend. 
4. Give each execution a new `run_id` and do not edit the project config while the pipeline is running. Run serially in the same project, or use separate projects for concurrent runs. The shared project Workspace carries artifacts across actions, independently of which node runs each action.

## What the three actions show
- **git-checkout**: clone the versioned demo workload and sample dataset.
- **mixed-gpu-training-and-inference**: train a tiny CNN on 1 GPU while a CPU process sends at most one request at a time to the existing model WebApp, once per 5 seconds by default.
- **publish-run-summary**: write and print `summary.json` under `s23-runs/<run_id>/`; the report checks actual request success, training/inference overlap and checkpoint presence. The report step does not upload or publish data externally.

The project run folder contains training and inference JSONL, GPU samples when available, checkpoint, stage stdout and a JSON summary. Nothing in the run folder belongs in the public repo.

Fashion-MNIST: first 2,048 entries of Zalando Research's training split. The original license and download checksums are in `data/`.

Validation boundary: the original single-action mixed workload ran on GAIFA. This three-action version must be dry-run on Manta after the public repository exists; do not treat the local report tests as an end-to-end GAIFA result.

