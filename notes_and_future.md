# Notes & Future Direction — Auto-Research-Guide

---

## 1. What This Project Is

This is an **LLM-guided, fully automated machine learning research loop** built around a tabular classification problem. The system treats a human-written experiment specification as a goal, hands code-editing authority to a large language model, and lets the system run hundreds of iterations to search for better models — with no human in the loop after the first run.

The high-level idea: _the LLM is the researcher, not just the assistant._

---

## 2. Inputs

| Input              | Detail                                                                                                                                                                                                                   |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Dataset**        | `Titanic-Dataset.csv` — 891 rows, 12 raw columns (PassengerId, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked, Survived)                                                                            |
| **Target**         | Binary — `Survived` (0 = did not survive, 1 = survived)                                                                                                                                                                  |
| **Goal spec**      | `program.md` — a short plaintext file describing optimization objectives: improve balanced F1, precision, recall, and balanced accuracy; do not sacrifice recall for accuracy; always print and save the full metric set |
| **LLM**            | OpenAI API (configurable via `OPENAI_MODEL` env var)                                                                                                                                                                     |
| **Starting point** | A weak DummyClassifier baseline (intentionally seeded as the initial `train.py` to force improvement from zero)                                                                                                          |

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        agent.py                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Read state  │───▶│  Build LLM   │───▶│   Call LLM   │  │
│  │  (results,   │    │   prompt     │    │  (llm.py)    │  │
│  │  history,    │    │  (program.md │    └──────┬───────┘  │
│  │  program.md) │    │  + history   │           │          │
│  └──────────────┘    │  + feedback) │           │          │
│                      └──────────────┘           │          │
│  ┌─────────────────────────────────────────────▼────────┐  │
│  │              LLM returns new train.py code            │  │
│  └──────────────────────────────┬────────────────────────┘  │
│                                 │                            │
│  ┌──────────────────────────────▼────────────────────────┐  │
│  │  Write candidate to train.py → python train.py        │  │
│  └──────────────────────────────┬────────────────────────┘  │
│                                 │                            │
│  ┌──────────────────────────────▼────────────────────────┐  │
│  │  Read results.json → compute score (F1 priority)      │  │
│  └──────────────────────────────┬────────────────────────┘  │
│                                 │                            │
│  ┌──────────────────────────────▼────────────────────────┐  │
│  │  score > best_score?                                   │  │
│  │  YES → save to train_best.py, update best_score        │  │
│  │  NO  → revert train.py to train_prev.py               │  │
│  └──────────────────────────────┬────────────────────────┘  │
│                                 │                            │
│  ┌──────────────────────────────▼────────────────────────┐  │
│  │  Append gist entry to history_gist.txt                │  │
│  │  If history > 3000 chars → LLM summarizes it          │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  Repeat for up to 500 iterations                            │
└─────────────────────────────────────────────────────────────┘
```

### Component Roles

| File                | Role                                                                                        |
| ------------------- | ------------------------------------------------------------------------------------------- |
| `agent.py`          | Orchestration loop — manages iterations, prompts, scoring, rollback                         |
| `train.py`          | The mutable artifact — rewritten by the LLM each iteration                                  |
| `train_best.py`     | Snapshot of the highest-scoring `train.py` ever produced                                    |
| `train_prev.py`     | Rollback buffer — last accepted `train.py` before current attempt                           |
| `llm.py`            | Thin abstraction over OpenAI API calls with timeout protection                              |
| `evaluate.py`       | Saves metrics to `results.json` and `model_metadata.json`                                   |
| `program.md`        | Immutable goal specification provided in every prompt                                       |
| `history_gist.txt`  | Rolling iteration log, auto-summarized by LLM when it grows too large                       |
| `results.json`      | Output of each `train.py` run — accuracy, F1, recall, precision, balanced_accuracy, ROC-AUC |
| `model.joblib`      | Serialized sklearn pipeline from the last `train.py` run                                    |
| `best_model.joblib` | Serialized pipeline from the best-ever run                                                  |
| `candidates_final/` | Archive of every LLM-generated `train.py` candidate (490 files)                             |
| `runs_final/`       | Per-iteration logs and JSON results snapshots                                               |

---

## 4. What the train.py Does (the Mutable Core)

Each iteration, the LLM rewrites `train.py` end-to-end. In its best form it does:

1. **Data loading** — reads CSV, auto-detects the target column by name heuristics
2. **Feature engineering** — 70+ engineered features derived from raw Titanic columns:
   - Name parsing: title extraction, surname grouping, name length, parentheses presence
   - Ticket analysis: prefix, length, digit count, group sharing
   - Family: FamilySize, IsAlone, FamilySizeBin
   - Fare: per-person fare, log-fare, fare bins, interaction with Pclass
   - Age: binning, IsChild flag, missing indicator, AgeSquared
   - Cabin: deck extraction, count, presence flag
   - Cross-feature interactions: SexPclass, TitleAgeBin, SexTitlePclass, AgeFamilyInteraction, CabinDeckPclass, etc.
3. **Pipeline construction** — ColumnTransformer with separate numeric (impute + scale) and categorical (impute + one-hot) branches
4. **Multi-candidate models** — builds 4–8 variants per run (Random Forest, ExtraTrees, GradientBoosting, HistGradientBoosting, LogisticRegression, VotingEnsemble, etc.) with different hyperparameter profiles
5. **Cross-validated evaluation** — StratifiedKFold with threshold sweep to optimize the selection score
6. **Selection score** — weighted composite: `0.4 × F1 + 0.3 × balanced_accuracy + 0.2 × recall + 0.1 × precision` — i.e. penalizes imbalance-blind accuracy
7. **Final refit** — best model retrained on full dataset, threshold applied, saved to `model.joblib`
8. **Results persistence** — writes `results.json` and `model_metadata.json`

---

## 5. How the Score Improved Over 500 Iterations

### Milestone Trajectory

| Phase                   | Iterations | Best Model Name                         | F1     | Balanced Acc | Notes                               |
| ----------------------- | ---------- | --------------------------------------- | ------ | ------------ | ----------------------------------- |
| Baseline                | 1          | DummyClassifier                         | ~0.00  | ~0.50        | Forced weak start                   |
| Early exploration       | 2–30       | LogisticRegression / RF                 | ~0.70  | ~0.75        | LLM adds basic features             |
| Mid improvement         | 30–150     | RandomForest / ExtraTrees               | ~0.76  | ~0.79        | Hyperparameter tuning begins        |
| Gradient boosting entry | 150–300    | GradientBoosting variants               | ~0.78  | ~0.81        | LLM discovers GBM is better         |
| Peak probing            | 300–450    | `gradient_boosting_peak_probe_alt`      | ~0.797 | ~0.835       | Systematic threshold + depth tuning |
| Plateau                 | 450–500    | `gradient_boosting_peak_probe_edge_alt` | 0.783  | 0.824        | No accepted changes; LLM plateaued  |

### What the LLM Learned Over Time

The LLM's proposals evolved noticeably as it accumulated context via `history_gist.txt`:

1. **It stopped proposing simple models** — early iterations tried LinearSVC, naive Bayes; after 50 runs those never appeared again
2. **It learned the scoring function weights** — later candidates always discuss "F1 priority" and explicitly tune recall to not bottleneck the composite score
3. **It invented cross-feature interactions** — `SexTitlePclass`, `AgeFamilyInteraction`, `CabinDeckPclass` emerged mid-run and stayed permanently in the feature set
4. **It discovered threshold tuning** — the best models all use `decision_threshold=0.4` (lower than default 0.5), which the LLM found improves recall without collapsing precision
5. **It attempted ensemble stacking** — later iterations tried VotingClassifier and soft-vote ensembles of 3–4 best individual models
6. **History compression kept it on-track** — when `history_gist.txt` exceeded 3000 characters, the agent itself called the LLM again to compress the history into a 2–4 sentence summary. This meant the LLM always had a token-efficient context window summarizing what had already been tried and what worked

### Final Best Score (CV on training data)

```
Model:             gradient_boosting_peak_probe_alt
Decision threshold: 0.40

Cross-validation metrics:
  Accuracy         0.843
  Precision        0.791
  Recall           0.802
  F1               0.796
  Balanced Acc     0.835
  ROC-AUC          0.896

Hold-out / reported metrics (results.json):
  Accuracy         0.827
  Precision        0.757
  Recall           0.812
  F1               0.783
  Balanced Acc     0.824
  ROC-AUC          0.862
```

This is strong for the Titanic dataset with no external data — public leaderboard competition-grade.

---

## 6. The History Gist — How Memory Was Compacted

One of the subtle but critical mechanisms is **rolling memory compression**.

The agent maintains `history_gist.txt` as an append-only log of what happened each iteration: which model was tried, what metrics it scored, whether it was accepted. This file grew quickly.

To keep LLM prompts within token budget, the agent measured the character length of the history file before each prompt construction. If it exceeded **3,000 characters**, it issued a second LLM call with a summarization prompt:

> _"Summarize the following history of iterations into a 2–4 sentence paragraph that preserves key changes, best model names, and metric trends."_

The result replaced the full log. The file ended up looking like:

```
Iterations 494–500 continued the plateau with no accepted improvements,
and gradient_boosting_peak_probe_alt remained the best overall incumbent.
gradient_boosting_f1_focus again matched the standing peak in iterations
495, 497, and 498 at 0.8380 accuracy, 0.7703 precision, 0.8261 recall,
0.7972 F1, and 0.8358 balanced accuracy, but still did not exceed it.
Other variants were weaker overall...

[Summarized history retained above. Full prior details truncated.]
```

This gave the LLM a compact, semantically rich memory of the entire experiment — without blowing up the prompt.

**This is a form of lossy episodic memory with LLM-driven compression.** It is simple, but it worked.

---

## 7. Outputs and Artifacts

After 500 iterations:

- **490 candidate `train.py` files** archived in `candidates_final/`
- **Per-run result snapshots** in `runs_final/` (JSON + stdout/stderr logs)
- **`train_best.py`** — the highest-scoring candidate, restored to be a working `train.py`
- **`best_model.joblib`** — the serialized sklearn pipeline ready for inference
- **`model_metadata.json`** — includes CV metrics, feature list (70+ columns), selected model name, threshold
- **`history_gist.txt`** — compressed chronicle of the full 500-iteration journey

---

## 8. Future Direction — The Self-Training Code Tree

What was built here is a _proof of concept_. The architecture hints at something much larger. The following describes the vision for what this should evolve into.

---

### 8.1 The Core Insight

This system achieved improvement by letting an LLM propose code rewrites, then using execution results as a feedback signal. But it had one critical limitation: **the LLM rewrote whole files end-to-end**.

That is like asking a researcher to throw away their entire lab notebook and rewrite it from scratch every day with one small change. The search space is enormous, exploration is random, and improvements are slow to compound.

The next evolution is **surgical code editing in a tree structure**.

---

### 8.2 Line-Level Code Mutation Tree

Instead of rewriting entire files, the system should treat code as a tree of independently mutable units:

```
train.py
├── feature_engineering()
│   ├── line 42: FamilySize = SibSp + Parch + 1         ← mutable node
│   ├── line 48: FarePerPerson = Fare / FamilySize       ← mutable node
│   └── [+] propose new feature lines                   ← grow node
├── build_model()
│   ├── GradientBoostingClassifier(n_estimators=200)     ← mutable node
│   ├── max_depth=4                                      ← mutable node
│   └── learning_rate=0.05                               ← mutable node
├── scoring_function()
│   ├── threshold=0.40                                   ← mutable node
│   └── composite_weight_f1=0.4                         ← mutable node
└── post_processing()
    └── [grow this node]
```

Each node in this tree is a minimal, independently editable line or block. The LLM is called with a single node's context — "this is the current line, here is what surrounds it, here is the current evaluation score" — and proposes a **diff**, not a full rewrite.

This produces an **exponentially larger search space** explored efficiently because:

- Changes are small and reversible
- Unrelated parts of the code are never touched
- Good subtrees can be combined with good subtrees from other branches
- The tree structure naturally enables parallelism

---

### 8.3 Evaluation as a First-Class Infrastructure Layer

The current system evaluates each candidate in serial: run `train.py`, read `results.json`, compare score. This is a bottleneck.

At scale, evaluation should be:

1. **Parallel** — spin up N workers, each running a different tree branch simultaneously
2. **Multi-fidelity** — fast (low-CV) evaluation first; only promising branches get full CV
3. **Cached** — identical subtrees reuse prior evaluation results
4. **Hierarchical** — evaluate sub-node changes with a cheap metric; promote to expensive metric only if cheap metric approves
5. **Adversarial** — include OOD (out-of-distribution) test sets to prevent overfitting to the CV fold structure

The evaluation layer becomes the _fitness function_ of a genetic algorithm, but driven by LLM mutation operators rather than random bit-flipping.

---

### 8.4 Architecture of the Self-Training System

```
┌──────────────────────────────────────────────────────────────────┐
│                    SELF-TRAINING SYSTEM                          │
│                                                                  │
│   ┌─────────────────┐       ┌──────────────────────────────┐   │
│   │  Code Tree       │       │  Evaluation Cluster          │   │
│   │  (AST + diffs)   │──────▶│  - N parallel workers        │   │
│   │                 │       │  - Multi-fidelity scoring     │   │
│   │  Branch A       │       │  - Result cache               │   │
│   │  Branch B       │◀──────│  - Anomaly detection          │   │
│   │  Branch C ...   │       └──────────────────────────────┘   │
│   └────────┬────────┘                                           │
│            │ best branches promoted                              │
│            ▼                                                     │
│   ┌─────────────────┐       ┌──────────────────────────────┐   │
│   │  LLM Mutation   │       │  Memory & Context System     │   │
│   │  Engine         │       │  - Per-node edit history     │   │
│   │                 │◀──────│  - Cross-branch learnings    │   │
│   │  - Line edits   │       │  - LLM-compressed summaries  │   │
│   │  - Block swaps  │       │  - Top-k branch fingerprints │   │
│   │  - Grow/prune   │       └──────────────────────────────┘   │
│   └─────────────────┘                                           │
│                                                                  │
│   ┌──────────────────────────────────────────────────────────┐  │
│   │  Meta-Learning Layer                                      │  │
│   │  - Learns which mutation types work for which code nodes  │  │
│   │  - Learns which evaluation signals are most predictive    │  │
│   │  - Adjusts mutation temperature per node over time        │  │
│   └──────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

### 8.5 Why This Looks Like an LLM But Is More

A standard large language model predicts tokens. It learns by gradient descent on a fixed dataset. Once trained, it is frozen.

This system is different in a fundamental way:

| Property         | Standard LLM          | This System                     |
| ---------------- | --------------------- | ------------------------------- |
| Learning signal  | Next-token prediction | Real-world execution results    |
| Training loop    | Offline, one-time     | Continuous, online              |
| Knowledge update | Retrain (expensive)   | History gist update (cheap)     |
| Output           | Text                  | Runnable, evaluated code        |
| Exploration      | Temperature sampling  | Structured tree traversal       |
| Memory           | Context window        | Compressed episodic gist        |
| Self-improvement | No                    | Yes — each run informs the next |

The system **closes the loop between generation and evaluation**. The LLM is not just generating — it is experimenting. The results of experiments feed back into the next generation. This is closer to **reinforcement learning with LLM as the policy** than it is to standard language modeling.

At sufficient scale — with a large enough code tree, parallel evaluation, and enough iterations — this becomes a system that can **autonomously discover machine learning pipelines** better than any individual human researcher could construct by hand in the same time.

---

### 8.6 The Broader Vision — Mass Production of Self-Training Systems

The generalization of this idea:

> Any domain where "try something, measure the result, update the strategy" is possible becomes a domain where this system can operate.

Examples:

- **ML pipelines** (what we built) — search over features, models, hyperparameters
- **Software optimization** — rewrite hot paths, measure benchmarks, keep improvements
- **Scientific hypothesis generation** — propose experiments, simulate or run them, update priors
- **Prompt engineering** — mutate LLM prompts, evaluate downstream task quality, keep best prompts
- **Architecture search** — mutate neural network layer configurations, train for 1 epoch, promote best

The key insight is that the LLM does not need to be trained on domain knowledge upfront. It learns the domain **through the history gist** — an ever-updating, compressed summary of what worked and what did not. The history gist is a learned curriculum that is written by the system itself.

This is not a chatbot. This is not a co-pilot. **This is an agent that trains itself.**

---

### 8.7 What Needs to Be Built Next

| Component                   | Description                                                                 | Priority |
| --------------------------- | --------------------------------------------------------------------------- | -------- |
| AST-level code tree         | Parse `train.py` into a tree of mutable nodes using Python's `ast` module   | High     |
| Diff-based LLM mutation     | Prompt LLM with single node context, receive unified diff, apply atomically | High     |
| Parallel evaluation workers | Subprocess pool running N branches simultaneously                           | High     |
| Multi-fidelity scoring      | 3-fold fast eval → 10-fold full eval for promoted branches                  | Medium   |
| Branch fingerprinting       | Hash subtrees, cache evaluation results, avoid re-running seen branches     | Medium   |
| Meta-learning signal        | Track mutation success rate per node type, bias future proposals            | Medium   |
| Cross-experiment memory     | Persist learnings across different datasets / problem types                 | Low      |
| Distributed execution       | Run eval workers on separate machines / containers                          | Low      |

---

_This document was written after 500 iterations of autonomous LLM-guided model search on the Titanic dataset, April 2026._
