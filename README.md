# UDC: Underspecified Decision Completion

UDC contains the implementation and experiment launchers for studying Underspecified Decision Completion (UDC) with Grounded Code Generation (GCG). The framework identifies underspecified decisions in a data-analysis request, resolves them with model-assisted evidence, and generates Pandas code grounded in the supplied schema.

## Overview

The directory provides two execution paths:

- **Three-phase GCG protocol (`GCGv3.py`)**: Phase 1 (question raising) identifies unresolved execution decisions and turns them into clarification questions, Phase 2 (evidence grounding) answers them using CSV evidence or reference-code reasoning, and Phase 3 (program synthesis) generates Pandas code from the input, the questions, and the evidence.
- **BASE protocol (`GCG_BASE.py`)**: Generates Pandas code directly from the schema, question, and optional knowledge, without the gap analysis stages.

Both entry points maintain resumable manifests and write prediction and full-log JSON outputs.

## Directory Structure

```text
UDC/
├── Action/              # Phase 2 classification and evidence actions
├── core/                # Interrupt handling, atomic persistence, and manifests
├── exp_scripts/         # Model-specific experiment launchers
├── phases/              # Schema, prompt, and response parsing modules
├── utils/               # LLM clients, logging, and dataset loading
├── excel_database/      # BIRD-Pandas CSV database (Verified_Bird_Pandas.json from BIRD-Pandas)
├── final_bird_pandas.json  # BIRD-Pandas evaluation input (questions, db_id, knowledge)
├── GCGv3.py             # Three-phase entry point
├── GCG_BASE.py          # Direct-generation baseline entry point
└── README.md
```

- `final_bird_pandas.json` is the BIRD-Pandas evaluation set; it holds each question, its `db_id`, and optional knowledge/reference-code fields.
- `excel_database/` stores the CSV tables grouped by database ID, matching the `db_id` of each record in `final_bird_pandas.json`.

## Requirements

Install the Python packages used by the selected provider and data workflow. The implementation uses the OpenAI-compatible client, pandas, and httpx for providers that require a custom HTTP client.

Run commands from the project directory containing the evaluation JSON and `excel_database/`, or provide paths with the command-line options.

## Configuration

Provide credentials through the applicable command-line options or model-specific launcher in `exp_scripts/`. Keep credentials private and avoid committing real API keys.

The launchers under `exp_scripts/<model>/` do not embed real keys. They read each credential from an environment variable and fall back to a placeholder such as `your_qwen_api_key`, so you must supply your own key before running them:

| Environment variable | Used for |
| --- | --- |
| `ORACLE_API_KEY` | Phase 2 oracle model (for example `qwen3-max`) |
| `QWEN_API_KEY` | Qwen models served through the Qwen MaaS endpoint |
| `DEEPSEEK_API_KEY` | DeepSeek models |
| `GPT_API_KEY` | GPT models served through the GPT aggregator |
| `GEMINI_API_KEY` | Gemini models served through the Gemini aggregator |

For example, on PowerShell:

```powershell
$env:QWEN_API_KEY = "<your-key>"
$env:ORACLE_API_KEY = "<your-key>"
python UDC/exp_scripts/qwen3.5-27b/run_gcg.py
```

On a POSIX shell, use `export QWEN_API_KEY=<your-key>` instead. `GCG_ORACLE_ENGINE` optionally selects the Phase 2 oracle engine for the Qwen launcher.

The main scripts accept options for the target model, provider credentials and endpoint, thinking mode, dataset path, CSV database root, knowledge usage, and question limit. `GCGv3.py` also accepts Oracle and filtering options. Use `--help` to display the available arguments.

## Running

Run the three-phase protocol:

```bash
python UDC/GCGv3.py --engine <model> --api_key <key> --eval_path ./final_bird_pandas.json --db_root ./excel_database/
```

Run the direct-generation baseline:

```bash
python UDC/GCG_BASE.py --engine <model> --api_key <key> --eval_path ./final_bird_pandas.json --db_root ./excel_database/
```

Model-specific launcher scripts are available under `UDC/exp_scripts/<model>/`.

## Inputs and Outputs

- **Evaluation input**: JSON records containing questions, identifiers, database IDs, and optional knowledge/reference code fields.
- **Database input**: CSV files grouped by database under `excel_database/`.
- **Predictions**: `exp_result/<run-name>/predict_dev.json`.
- **Detailed logs**: `exp_result/<run-name>/full_log_dev.json`.
- **Resume state**: `logs/<run-name>/manifest.json`.

Exact output directory names depend on the selected model and protocol. Interrupted runs can resume from the manifest.
