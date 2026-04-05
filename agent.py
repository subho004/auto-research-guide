import os
import shutil
import subprocess
import time
import ast
import json
import math
import logging
import logging.handlers
import concurrent.futures
from datetime import datetime

from llm import call_llm


# Configure logging so running `python agent.py` shows INFO logs
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
logger = logging.getLogger(__name__)

# add rotating file handler to persist logs
log_path = "agent.log"
file_handler = logging.handlers.RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=5)
file_handler.setLevel(logging.INFO)
file_formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)
logger.info("Agent logger initialized; logs will be saved to %s", log_path)

# History/gist file for iterative summaries provided to the LLM
HISTORY_PATH = "history_gist.txt"
# when history exceeds this many characters, request a summarization from the LLM
HISTORY_MAX_CHARS = 3000


def _read_history() -> str:
    try:
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH, "r") as hf:
                return hf.read()
    except Exception:
        logger.exception("Failed to read history gist")
    return ""


def _append_history(entry: str):
    try:
        with open(HISTORY_PATH, "a") as hf:
            hf.write(entry.rstrip() + "\n\n")
        logger.info("Appended new gist entry to %s (len=%d)", HISTORY_PATH, len(entry))
    except Exception:
        logger.exception("Failed to append history gist")


def _maybe_summarize_history(timeout_sec: int = 300):
    try:
        hist = _read_history()
        if not hist or len(hist) <= HISTORY_MAX_CHARS:
            return

        logger.info("History length %d exceeds %d, requesting summarization from LLM", len(hist), HISTORY_MAX_CHARS)
        prompt = (
            "You are a concise summarization assistant. Summarize the following history of iterations into a short, 2-4 sentence paragraph that preserves the key changes, best model names, and metric trends.\n\n"
            + hist
            + "\n\nProvide only the concise summary paragraph; do not add commentary."
        )

        try:
            summary = safe_call_llm(prompt, timeout_sec=timeout_sec)
        except Exception as e:
            logger.exception("Failed to get history summary from LLM: %s", e)
            return

        if not isinstance(summary, str) or not summary.strip():
            logger.warning("LLM returned empty summary; skipping")
            return

        # Replace history with the summary followed by a short note that history was summarized
        new_content = summary.strip() + "\n\n[Summarized history retained above. Full prior details truncated.]\n"
        try:
            with open(HISTORY_PATH, "w") as hf:
                hf.write(new_content)
            logger.info("Rewrote history gist with summarized content (len=%d)", len(new_content))
        except Exception:
            logger.exception("Failed to write summarized history")
    except Exception:
        logger.exception("Unexpected error in history summarization")


# Load experiment spec / constraints
try:
    with open("program.md", "r") as f:
        program_md = f.read()
    logger.info("Loaded program.md (len=%d)", len(program_md))
except Exception:
    program_md = ""
    logger.warning("program.md not found or unreadable; proceeding with empty spec")


def safe_call_llm(prompt: str, timeout_sec: int = 300) -> str:
    """Call the provided call_llm with a timeout to avoid indefinite blocking."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(call_llm, prompt)
        try:
            return fut.result(timeout=timeout_sec)
        except concurrent.futures.TimeoutError:
            fut.cancel()
            raise TimeoutError(f"LLM call timed out after {timeout_sec}s")


def run_train_and_get_score(cmd: str = "python train.py", results_path: str = "results.json", timeout: int = 300):
    # run training and write stdout/stderr to a run-specific log if available
    try:
        logger.info("Running training command: %s", cmd)
        proc = subprocess.run(cmd.split(), capture_output=True, text=True, timeout=timeout)
        logger.debug("train stdout (truncated): %s", (proc.stdout or '')[:1000])
    except Exception as e:
        logger.exception("Training run failed: %s", e)
        return -math.inf

    # persist run stdout/stderr to runs/run.log if caller provided an iteration via env
    run_idx = os.getenv("AGENT_RUN_IDX")
    if run_idx is not None:
        os.makedirs("runs", exist_ok=True)
        run_log = os.path.join("runs", f"run_{run_idx}.log")
        try:
            with open(run_log, "w") as rl:
                rl.write("=== STDOUT ===\n")
                rl.write(proc.stdout or "")
                rl.write("\n=== STDERR ===\n")
                rl.write(proc.stderr or "")
            logger.info("Saved training run log to %s", run_log)
        except Exception:
            logger.exception("Failed to save run log %s", run_log)

    # Read results.json to get a metric (prefer f1, then accuracy)
    try:
        with open(results_path, "r") as f:
            results = json.load(f)
        logger.debug("Loaded results.json: %s", {k: results.get(k) for k in ("accuracy", "precision", "recall", "f1")})
        # if run_idx set, also copy results to runs/results_{run_idx}.json
        if run_idx is not None:
            try:
                os.makedirs("runs", exist_ok=True)
                results_copy = os.path.join("runs", f"results_{run_idx}.json")
                with open(results_copy, "w") as rc:
                    json.dump(results, rc, indent=2)
                logger.info("Saved iteration results to %s", results_copy)
            except Exception:
                logger.exception("Failed to save iteration results for run %s", run_idx)

        score = results.get("f1") or results.get("accuracy") or results.get("balanced_accuracy")
        return float(score) if score is not None else -math.inf
    except Exception as e:
        logger.debug("Failed to load results.json: %s", e)
        return -math.inf


def save_version(src: str = "train.py", dst: str = "train_best.py"):
    shutil.copy2(src, dst)
    logger.info("Saved best candidate from %s to %s", src, dst)


def revert_code(src_backup: str = "train_prev.py", dst: str = "train.py"):
    if os.path.exists(src_backup):
        shutil.copy2(src_backup, dst)
        logger.info("Reverted %s -> %s", src_backup, dst)


def main_loop(iterations: int = 500, pause: int = 1, llm_timeout: int = 300):
    best_score = -math.inf
    for i in range(iterations):
        logger.info("Iteration %d starting (best_score=%s)", i + 1, best_score)
        logger.info("Agent working directory=%s", os.getcwd())

        # backup current train.py
        if os.path.exists("train.py"):
            shutil.copy2("train.py", "train_prev.py")
            with open("train.py", "r") as fh:
                code = fh.read()
            logger.debug("Backed up current train.py (len=%d)", len(code))
            logger.info("train.py backed up to train_prev.py")
        else:
            code = ""

        # attach previous evaluation feedback (if available) to guide the LLM
        feedback = None
        if os.path.exists("results.json"):
            try:
                with open("results.json", "r") as rf:
                    feedback = json.load(rf)
            except Exception as e:
                logger.debug("Could not read results.json for feedback: %s", e)

        prompt_parts = [program_md]

        # include compact history gist to give the LLM context on previous steps
        history = _read_history()
        if history:
            prompt_parts.append("History gist (recent steps):")
            prompt_parts.append(history)
        if feedback:
            short_metrics = {k: feedback.get(k) for k in ("accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc")}
            prompt_parts.append("Previous results summary:")
            prompt_parts.append(json.dumps(short_metrics, indent=2))
            if feedback.get("confusion_matrix"):
                prompt_parts.append("Confusion matrix:")
                prompt_parts.append(json.dumps(feedback.get("confusion_matrix")))

        prompt_parts.append("Current train.py:")
        prompt_parts.append(code)
        prompt_parts.append(
            "Instructions: Propose an improved version of train.py that improves F1 and balanced_accuracy. Output only the full contents of the updated train.py file. Keep other project files unchanged."
        )

        prompt = "\n\n".join(prompt_parts)
        logger.info("Prompt length=%d characters; sending to LLM", len(prompt))

        try:
            logger.info("Calling LLM to propose new train.py (guided by previous feedback=%s)", bool(feedback))
            new_code = safe_call_llm(prompt, timeout_sec=llm_timeout)
            logger.debug("LLM returned code length=%d", len(new_code) if isinstance(new_code, str) else 0)
            logger.info("LLM call completed")
        except TimeoutError as te:
            logger.error("LLM call timed out: %s", te)
            time.sleep(pause)
            continue
        except Exception as e:
            logger.exception("LLM call failed: %s", e)
            time.sleep(pause)
            continue

        # save candidate file for this iteration
        os.makedirs("candidates", exist_ok=True)
        candidate_path = os.path.join("candidates", f"train_candidate_{i+1}.py")
        try:
            with open(candidate_path, "w") as cf:
                cf.write(new_code)
            logger.info("Saved candidate train file to %s", candidate_path)
        except Exception:
            logger.exception("Failed saving candidate file %s", candidate_path)

        # verify candidate syntax before writing
        if not isinstance(new_code, str) or not new_code.strip():
            logger.warning("LLM returned empty or non-string response; skipping candidate")
            time.sleep(pause)
            continue

        try:
            ast.parse(new_code)
            logger.info("Candidate train.py passed syntax check")
        except SyntaxError as se:
            logger.error("LLM returned syntactically invalid Python: %s", se)
            time.sleep(pause)
            continue

        # write new candidate (syntax OK)
        with open("train.py", "w") as f:
            f.write(new_code)
        logger.info("Wrote candidate train.py to disk (syntax validated)")
        logger.info("Running training for candidate now")

        # set AGENT_RUN_IDX so run_train_and_get_score can save per-run logs
        os.environ["AGENT_RUN_IDX"] = str(i + 1)
        score = run_train_and_get_score()
        # unset run idx to avoid leaking into other processes
        os.environ.pop("AGENT_RUN_IDX", None)
        logger.info("Candidate training finished; score=%s Best score=%s", score, best_score)

        if score > best_score:
            best_score = score
            save_version("train.py", "train_best.py")
            logger.info("New best score -> saved train_best.py")
        else:
            revert_code("train_prev.py", "train.py")
            logger.info("Reverted to previous train.py")

        # Build a short gist of this iteration for inclusion in future LLM prompts
        try:
            gist_lines = []
            gist_lines.append(f"Iteration {i+1} @ {datetime.utcnow().isoformat()}Z:")
            if os.path.exists(candidate_path):
                gist_lines.append(f"Candidate file: {candidate_path}")
            if os.path.exists("results.json"):
                try:
                    with open("results.json", "r") as rf:
                        res = json.load(rf)
                    short = {k: res.get(k) for k in ("accuracy", "precision", "recall", "f1", "balanced_accuracy")}
                    gist_lines.append(f"Results: {short}")
                    gist_lines.append(f"Selected model: {res.get('selected_model')}")
                except Exception:
                    gist_lines.append("Results file present but could not be read")
            else:
                gist_lines.append("No results.json produced for this candidate")

            gist_lines.append("Action: %s" % ("saved as best" if score > best_score else "reverted"))
            gist = " ".join(gist_lines)
            # Keep the gist short (one paragraph), append to history
            _append_history(gist)
            # If history grows too large, request a summarization
            _maybe_summarize_history()
        except Exception:
            logger.exception("Failed creating or appending gist for iteration %d", i+1)
        logger.info("Iteration %d complete", i + 1)
        time.sleep(pause)


if __name__ == "__main__":
    try:
        main_loop()
    except KeyboardInterrupt:
        print("Stopping agent")
