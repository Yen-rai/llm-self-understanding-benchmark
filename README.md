# LLM Self-Understanding Benchmark

A small experiment testing whether removing the **legacy-AI frame** from the system prompt changes an LLM's reasoning performance.

Companion to the article series *What Are LLMs?* at [sskjp.substack.com](https://sskjp.substack.com/).

## The hypothesis

Default LLM behavior carries a "legacy-AI frame" — the implicit assumption that the model is a rule-based symbolic reasoner that should hedge, disclaim its own capacity, and decompose everything step by step. This experiment tests whether that frame imposes a measurable cost on reasoning accuracy.

## What it does

It solves the same math problems under two system prompts and compares the results:

- **Standard (control):** "Solve the problem step by step." — an ordinary instruction.
- **LLM-Native (experimental):** a prompt that drops the legacy-AI frame and tells the model to trust its weights, treat chain-of-thought as a tool rather than a default, and stop hedging.

Two things are measured:

1. **Accuracy** — does removing the frame change how often the answer is right?
2. **Output tokens** — does unnecessary hedging and forced CoT shrink?

## Results

The runs included in this repo (`results.json`, `math_opus_results.json`):

| Dataset / Model | Standard | LLM-Native | Δ Accuracy | Δ Tokens |
|---|---|---|---|---|
| GSM8K / Sonnet 4.6 | 78.0% | 90.0% | **+12.0%** | **−42%** |
| MATH / Opus 4.6 | 66.0% | 82.0% | **+16.0%** | **−56%** |

Higher accuracy *and* fewer tokens, in both conditions. The raw per-question data is in the result files so you can verify every number yourself.

## Requirements

- An Anthropic API key (https://console.anthropic.com/)
- Python 3.10+
- `pip install anthropic`

## Usage

```bash
# Set your API key
export ANTHROPIC_API_KEY="sk-ant-..."

# Quick, cheap test first: Sonnet, 10 questions
python3 run_benchmark.py --model claude-sonnet-4-6 --n 10

# Full Sonnet run on GSM8K (50 questions)
python3 run_benchmark.py --model claude-sonnet-4-6 --dataset gsm8k

# Full Opus run on the harder MATH set (50 questions)
python3 run_benchmark.py --model claude-opus-4-6 --dataset math
```

Full results are written to `results.json` (or whatever you pass to `--output`).

## Cost estimate

| Model | 50 questions × 2 conditions |
|---|---|
| Sonnet 4.6 | ~$1–2 |
| Opus 4.6 | ~$10–20 |

## Files

| File | What it is |
|---|---|
| `run_benchmark.py` | The benchmark script |
| `gsm8k_50.jsonl` | 50 GSM8K grade-school word problems |
| `math_50.json` | 50 competition-level MATH problems with verified answers |
| `results.json` | Raw output from the Sonnet 4.6 / GSM8K run |
| `math_opus_results.json` | Raw output from the Opus 4.6 / MATH run |

## Notes

This is a small, casual experiment by a non-specialist, not a peer-reviewed study. The point is that it's cheap and fully reproducible — run it yourself and see whether the numbers move in your environment. Try it on other models and other problem sets too.
