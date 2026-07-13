# 🤖 Auto Research Guide

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](http://makeapullrequest.com)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

An iterative, LLM-guided model development playground for tabular classification tasks (e.g., the Titanic dataset). 

This repository implements a self-improving training loop. An automated LLM agent iteratively proposes, runs, and evaluates feature engineering and modeling scripts to optimize key metrics (like F1-score and balanced accuracy).

---

## 🚀 Key Features

*   **Iterative LLM Agent:** Proposes modifications to the training pipeline, runs evaluations, and keeps the best performing iterations.
*   **Robust Evaluation:** Computes balanced accuracy, precision, recall, F1, and ROC-AUC under cross-validation.
*   **Threshold Tuning:** Searches for optimal decision thresholds to maximize classification performance.
*   **Automated Backups:** Saves the best performing script as `train_best.py` and serialized pipelines to `model.joblib`.

---

## 📦 Requirements

- Python 3.10 or higher is recommended.
- Python packages listed in `requirements.txt` (including `pandas`, `numpy`, `scikit-learn`, `openai`, `python-dotenv`, `lightgbm`, `xgboost`).

---

## 🛠️ Quickstart

### 1. Installation

Clone the repository and set up a virtual environment:

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Setup

By default, the project searches for a dataset named `Titanic-Dataset.csv`, `train.csv`, or `data/train.csv` in the root directory. You can also specify a custom CSV file with a binary target column by setting the `DATA_PATH` environment variable.

### 3. Running a Single Training Run

Execute the baseline training script manually to train and evaluate candidate models:

```bash
python train.py
```

### 4. Running the Automated LLM Agent

Orchestrate the LLM-guided improvement loop to let the agent optimize the models:

```bash
export OPENAI_API_KEY="your-api-key-here"
python agent.py
```

---

## ⚙️ Configuration & Environment Variables

| Variable | Description | Default / Required |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | API key used to query the OpenAI LLM. | Required for `agent.py` |
| `OPENAI_MODEL` | Override the default OpenAI model name. | Optional |
| `DATA_PATH` | Path to the custom CSV dataset. | Optional |
| `AGENT_FORCE_BAD_BASELINE` | Force `train.py` to produce a weak Dummy classifier baseline on the first run. | Optional |

---

## 📁 Repository Structure

*   [`train.py`](file:///Users/subhajithait/Documents/testing/auto-research-guide/train.py): Main entry point for feature engineering, training, cross-validation, threshold search, and evaluation.
*   [`agent.py`](file:///Users/subhajithait/Documents/testing/auto-research-guide/agent.py): Orchestrator that queries the LLM for candidate training codes and tracks progress.
*   [`llm.py`](file:///Users/subhajithait/Documents/testing/auto-research-guide/llm.py): Abstraction layer for interacting with the OpenAI API.
*   [`evaluate.py`](file:///Users/subhajithait/Documents/testing/auto-research-guide/evaluate.py): Helper script containing metric calculation and logging logic.
*   [`results.json`](file:///Users/subhajithait/Documents/testing/auto-research-guide/results.json): Contains current metrics of the selected model (accuracy, F1, decision threshold, etc.).
*   [`model.joblib`](file:///Users/subhajithait/Documents/testing/auto-research-guide/model.joblib): The serialized scikit-learn model/pipeline.
*   [`train_best.py`](file:///Users/subhajithait/Documents/testing/auto-research-guide/train_best.py): Copy of the best-performing `train.py` version discovered by the agent.

---

## 🎓 Credits & Attribution

This project is inspired by public, community-driven techniques for iterative model development and automated programming agents. 

Special thanks and attribution go to **Andrej Karpathy** for his outstanding educational contributions to deep learning and simple, readable codebases that inspire practitioners worldwide.
- **Personal Site:** [karpathy.ai](https://karpathy.ai/)
- **GitHub:** [@karpathy](https://github.com/karpathy) (notable education codebases include `micrograd`, `nanoGPT`, `llm.c`, and the "Zero to Hero" series).

---

## 📄 License

This project is licensed under the terms of the MIT License. See the [LICENSE](file:///Users/subhajithait/Documents/testing/auto-research-guide/LICENSE) file for details.
