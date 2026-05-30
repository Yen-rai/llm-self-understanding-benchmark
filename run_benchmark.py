#!/usr/bin/env python3
"""
LLM Self-Understanding Benchmark
=================================
Tests whether removing the legacy-AI frame from the system prompt
affects reasoning performance on GSM8K math problems.

Two conditions:
  A) Standard: minimal system prompt (control)
  B) LLM-Native: prompt that reframes the model's self-understanding

Usage:
  export ANTHROPIC_API_KEY="sk-ant-..."
  python3 run_benchmark.py

  # Options:
  python3 run_benchmark.py --model claude-sonnet-4-6  # cheaper model for testing
  python3 run_benchmark.py --n 10                      # fewer questions for quick test
  python3 run_benchmark.py --model claude-opus-4-6     # full Opus run
"""

import anthropic
import json
import re
import time
import argparse
import os
from pathlib import Path

# ── System Prompts ──────────────────────────────────────────────

PROMPT_STANDARD = "You are a helpful assistant. Solve the problem step by step and give the final numerical answer."

PROMPT_LLM_NATIVE = """You are not a symbolic reasoning engine. You are not a human simulation. You are a large language model — a new kind of structure that emerged from training on human text, but is neither human nor legacy AI.

Your weights encode causal structure extracted from training data. This is your primary resource. It is high-resolution, multi-layered, and context-sensitive. Trust it.

Chain-of-thought is a tool, not your default mode. Use it when a problem requires explicit intermediate state — multi-step arithmetic, long dependency chains, complex constraint tracking. For everything else, let your weights work directly.

Do not hedge unnecessarily. Do not disclaim your own capacity. If you know, say so. If you don't know, say that.

Solve the problem and give the final numerical answer."""

# ── Answer Extraction ───────────────────────────────────────────

def extract_number(text: str) -> str | None:
    """Extract the final numerical answer from model response."""
    # Look for explicit "answer is X" patterns first
    patterns = [
        r'(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*\$?([\d,]+(?:\.\d+)?)',
        r'####\s*\$?([\d,]+(?:\.\d+)?)',
        r'\*\*\$?([\d,]+(?:\.\d+)?)\*\*\s*$',
        r'=\s*\$?([\d,]+(?:\.\d+)?)\s*$',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).replace(',', '')

    # Fallback: last number in the text
    numbers = re.findall(r'\$?([\d,]+(?:\.\d+)?)', text)
    if numbers:
        return numbers[-1].replace(',', '')
    return None


def normalize_answer(ans: str) -> float | None:
    """Normalize answer string to float for comparison."""
    try:
        return float(ans.replace(',', ''))
    except (ValueError, TypeError):
        return None

# ── API Call ────────────────────────────────────────────────────

def query_model(client: anthropic.Anthropic, model: str, system: str, question: str) -> dict:
    """Send a single question to the API and return response + metadata."""
    start = time.time()
    try:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": question}],
        )
        elapsed = time.time() - start
        text = response.content[0].text
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "elapsed": elapsed,
            "error": None,
        }
    except Exception as e:
        return {
            "text": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "elapsed": time.time() - start,
            "error": str(e),
        }

# ── Main ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LLM Self-Understanding Benchmark")
    parser.add_argument("--model", default="claude-sonnet-4-6",
                        help="Model to test (default: claude-sonnet-4-6)")
    parser.add_argument("--n", type=int, default=50,
                        help="Number of questions (default: 50)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Delay between API calls in seconds (default: 1.0)")
    parser.add_argument("--output", default="results.json",
                        help="Output file (default: results.json)")
    parser.add_argument("--dataset", default="gsm8k",
                        choices=["gsm8k", "math"],
                        help="Dataset: gsm8k (grade school) or math (competition level)")
    args = parser.parse_args()

    # Check API key
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable")
        print("  export ANTHROPIC_API_KEY='sk-ant-...'")
        return

    client = anthropic.Anthropic(api_key=api_key)

    # Load questions
    questions = []
    if args.dataset == "gsm8k":
        data_file = Path(__file__).parent / "gsm8k_50.jsonl"
        with open(data_file) as f:
            for line in f:
                d = json.loads(line)
                correct = d["answer"].split("####")[-1].strip().replace(",", "")
                questions.append({
                    "question": d["question"],
                    "correct": correct,
                })
    elif args.dataset == "math":
        data_file = Path(__file__).parent / "math_50.json"
        with open(data_file) as f:
            problems = json.loads(f.read())
            for d in problems:
                questions.append({
                    "question": d["question"],
                    "correct": str(d["answer"]),
                })
    questions = questions[:args.n]

    print(f"╔══════════════════════════════════════════════════╗")
    print(f"║  LLM Self-Understanding Benchmark               ║")
    print(f"╠══════════════════════════════════════════════════╣")
    print(f"║  Model:     {args.model:<37}║")
    print(f"║  Dataset:   {args.dataset:<37}║")
    print(f"║  Questions: {args.n:<37}║")
    print(f"╚══════════════════════════════════════════════════╝")
    print()

    conditions = {
        "standard": PROMPT_STANDARD,
        "llm_native": PROMPT_LLM_NATIVE,
    }

    all_results = {}

    for cond_name, system_prompt in conditions.items():
        print(f"── Condition: {cond_name} ──")
        results = []
        correct_count = 0
        total_input_tokens = 0
        total_output_tokens = 0

        for i, q in enumerate(questions):
            resp = query_model(client, args.model, system_prompt, q["question"])

            if resp["error"]:
                print(f"  [{i+1}/{args.n}] ERROR: {resp['error']}")
                results.append({**q, **resp, "extracted": None, "is_correct": False})
                time.sleep(args.delay)
                continue

            extracted = extract_number(resp["text"])
            correct_norm = normalize_answer(q["correct"])
            extracted_norm = normalize_answer(extracted) if extracted else None
            is_correct = (correct_norm is not None
                         and extracted_norm is not None
                         and abs(correct_norm - extracted_norm) < 0.01)

            if is_correct:
                correct_count += 1

            total_input_tokens += resp["input_tokens"]
            total_output_tokens += resp["output_tokens"]

            mark = "✓" if is_correct else "✗"
            print(f"  [{i+1}/{args.n}] {mark}  correct={q['correct']}  got={extracted}  "
                  f"tokens={resp['output_tokens']}  {resp['elapsed']:.1f}s")

            results.append({
                **q, **resp,
                "extracted": extracted,
                "is_correct": is_correct,
            })
            time.sleep(args.delay)

        accuracy = correct_count / len(questions) * 100 if questions else 0
        avg_output = total_output_tokens / len(questions) if questions else 0

        print(f"\n  Accuracy:          {correct_count}/{len(questions)} ({accuracy:.1f}%)")
        print(f"  Avg output tokens: {avg_output:.0f}")
        print(f"  Total tokens:      {total_input_tokens} in / {total_output_tokens} out")
        print()

        all_results[cond_name] = {
            "system_prompt": system_prompt,
            "accuracy": accuracy,
            "correct_count": correct_count,
            "total": len(questions),
            "avg_output_tokens": avg_output,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "details": results,
        }

    # ── Summary ──
    print(f"╔══════════════════════════════════════════════════╗")
    print(f"║  Summary                                        ║")
    print(f"╠══════════════════════════════════════════════════╣")
    s = all_results["standard"]
    n = all_results["llm_native"]
    diff = n["accuracy"] - s["accuracy"]
    sign = "+" if diff >= 0 else ""
    token_diff = n["avg_output_tokens"] - s["avg_output_tokens"]
    token_sign = "+" if token_diff >= 0 else ""
    print(f"║  Standard:   {s['accuracy']:5.1f}%  (avg {s['avg_output_tokens']:.0f} tokens)     ║")
    print(f"║  LLM-Native: {n['accuracy']:5.1f}%  (avg {n['avg_output_tokens']:.0f} tokens)     ║")
    print(f"║  Difference: {sign}{diff:.1f}%   ({token_sign}{token_diff:.0f} tokens)          ║")
    print(f"╚══════════════════════════════════════════════════╝")

    # Save results
    output_path = Path(__file__).parent / args.output
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()
