import os
import json
import logging
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4")

logger = logging.getLogger(__name__)
logger.info("LLM module loaded; OPENAI_API_KEY set=%s DEFAULT_MODEL=%s", bool(OPENAI_API_KEY), DEFAULT_MODEL)


def _extract_output_text_from_responses(resp) -> str:
    # Some SDKs provide `output_text` convenience; otherwise assemble text
    if hasattr(resp, "output_text") and resp.output_text:
        return resp.output_text

    # resp may be a dict-like object
    try:
        output = getattr(resp, "output", None) or resp.get("output", None)
    except Exception:
        output = None

    texts = []
    if output:
        for item in output:
            for c in item.get("content", []) if isinstance(item, dict) else getattr(item, "content", []):
                text = c.get("text") if isinstance(c, dict) else getattr(c, "text", None)
                if text:
                    texts.append(text)
    return "\n".join(texts).strip()


try:
    # Newer OpenAI SDK usage
    from openai import OpenAI

    _client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else OpenAI()

    def call_llm(prompt: str, model: Optional[str] = None, temperature: float = 0.2, max_tokens: Optional[int] = None):
        model = model or DEFAULT_MODEL
        logger.info("Calling OpenAI Responses API model=%s prompt_len=%d", model, len(prompt) if prompt else 0)
        try:
            # Do not pass max token limits here; let the API pick defaults or the SDK manage tokens.
            resp = _client.responses.create(model=model, input=prompt, temperature=temperature)
            out = _extract_output_text_from_responses(resp)
            logger.info("LLM response length=%d", len(out) if out else 0)
            return out
        except Exception as e:
            logger.exception("LLM call (Responses API) failed: %s", e)
            raise

except Exception:
    # Fall back to legacy `openai` package interface (ChatCompletion)
    import openai

    if OPENAI_API_KEY:
        openai.api_key = OPENAI_API_KEY

    def call_llm(prompt: str, model: Optional[str] = None, temperature: float = 0.2, max_tokens: Optional[int] = None):
        model = model or DEFAULT_MODEL
        logger.info("Calling OpenAI ChatCompletion model=%s prompt_len=%d (fallback)", model, len(prompt) if prompt else 0)
        # Use chat completion style as a safe fallback
        messages = [{"role": "user", "content": prompt}]
        try:
            # Do not specify max_tokens here to avoid truncation issues.
            resp = openai.ChatCompletion.create(model=model, messages=messages, temperature=temperature)
            # compat with older SDKs
            try:
                out = resp["choices"][0]["message"]["content"]
            except Exception:
                out = str(resp)
            logger.info("LLM fallback response length=%d", len(out) if out else 0)
            return out
        except Exception as e:
            logger.exception("LLM fallback call failed: %s", e)
            raise


if __name__ == "__main__":
    import argparse
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", help="Prompt to send to the LLM", default="Say hello in one sentence.")
    p.add_argument("--model", help="Model to use (overrides OPENAI_MODEL env)")
    args = p.parse_args()

    out = call_llm(args.prompt, model=args.model)
    print(out)
