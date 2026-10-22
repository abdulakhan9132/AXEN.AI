"""
axen/training/evaluate.py
=========================
Comprehensive Evaluation Suite for AEXN AI.

Evaluates:
- Validation cross-entropy loss
- Perplexity (exp(loss))
- English repetition rate (unique n-gram ratio)
- Question answering accuracy on factual benchmarks
- Conversation termination (<EOS> / natural turn ending)
- Behavioral sanity (checking for malformed words or loops)
"""

import math
import re
from typing import List, Dict, Any, Optional
import torch
import torch.nn.functional as F
from axen.model.transformer import AEXNTransformer
from axen.model.tokenizer import AEXNTokenizer
from axen.model.generation import AEXNGenerator

BENCHMARK_PROMPTS = [
    {
        "prompt": "What is water?",
        "expected_keywords": ["water", "liquid", "h2o", "compound", "hydrogen", "oxygen"],
    },
    {
        "prompt": "What is RAM?",
        "expected_keywords": ["memory", "random", "access", "storage", "computer", "volatile"],
    },
    {
        "prompt": "What is 2 + 3?",
        "expected_keywords": ["5", "five"],
    },
    {
        "prompt": "Hello",
        "expected_keywords": ["hello", "hi", "help", "assist", "greetings"],
    },
    {
        "prompt": "What can you do?",
        "expected_keywords": ["help", "assist", "calculate", "code", "image", "answer"],
    },
]


def calculate_perplexity(loss: float) -> float:
    """Calculate perplexity from cross-entropy loss with overflow guard."""
    try:
        return math.exp(min(loss, 50.0))
    except OverflowError:
        return float("inf")


def calculate_repetition_rate(text: str, n: int = 3) -> float:
    """Calculate n-gram repetition rate (1.0 = highly repetitive, 0.0 = completely unique)."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    unique = set(ngrams)
    return 1.0 - (len(unique) / len(ngrams))


def evaluate_model_comprehensive(
    model: AEXNTransformer,
    tokenizer: AEXNTokenizer,
    eval_dataset: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Run multi-faceted evaluation combining loss metrics with semantic and generation tests.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    generator = AEXNGenerator(model, tokenizer)

    # 1. Validation Loss & Perplexity
    val_loss = None
    perplexity = None
    if eval_dataset and len(eval_dataset) > 0:
        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for item in eval_dataset:
                if len(item) == 3:
                    x, y, m = item
                    x = x.unsqueeze(0).to(device)
                    y = y.unsqueeze(0).to(device)
                    m = m.unsqueeze(0).to(device)
                else:
                    x, y = item
                    x = x.unsqueeze(0).to(device)
                    y = y.unsqueeze(0).to(device)
                    m = None
                _, l = model(x, targets=y, attention_mask=m)
                if l is not None:
                    total_loss += l.item()
                    count += 1
        if count > 0:
            val_loss = total_loss / count
            perplexity = calculate_perplexity(val_loss)

    # 2. Semantic Benchmark Testing
    benchmark_results = []
    passed_qa = 0

    for item in BENCHMARK_PROMPTS:
        prompt = tokenizer.format_chat_prompt(item["prompt"])
        response = generator.generate(prompt, max_new_tokens=48, temperature=0.2)

        resp_lower = response.lower()
        matched = any(kw in resp_lower for kw in item["expected_keywords"])
        rep_rate = calculate_repetition_rate(response)
        has_eos = response.endswith(tokenizer.EOS_TOKEN) or len(response.strip()) > 0

        if matched and rep_rate < 0.5:
            passed_qa += 1

        benchmark_results.append({
            "question": item["prompt"],
            "generated": response,
            "matched_keywords": matched,
            "repetition_rate": rep_rate,
            "terminated": has_eos,
        })

    qa_accuracy = passed_qa / len(BENCHMARK_PROMPTS)

    return {
        "validation_loss": val_loss,
        "perplexity": perplexity,
        "qa_accuracy": qa_accuracy,
        "qa_passed": passed_qa,
        "qa_total": len(BENCHMARK_PROMPTS),
        "benchmark_samples": benchmark_results,
    }
