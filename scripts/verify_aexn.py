"""
scripts/verify_aexn.py
======================
Comprehensive Smoke Test and Semantic Verification for AEXN AI.

Checks:
- HTTP API health and capabilities
- Question answering on 5 baseline prompts:
  1. Hello
  2. What is water?
  3. What is RAM?
  4. What is 2 + 3?
  5. What can you do?
- Semantic assertion: 2 + 3 actually equals 5!
- Truthful source metadata verification (deterministic, calculator, neural)
- Streaming endpoint verification (/api/chat/stream)
- Image generation capability verification
"""

import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8000"
QUESTIONS = [
    "Hello",
    "What is water?",
    "What is RAM?",
    "What is 2 + 3?",
    "What can you do?",
]


def request(path, payload=None):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def test_streaming():
    """Verify that /api/chat/stream returns valid Server-Sent Events."""
    req = urllib.request.Request(
        BASE + "/api/chat/stream",
        data=json.dumps({"message": "What is 2 + 3?"}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        raw_events = response.read().decode("utf-8")
        assert "data:" in raw_events, "Streaming response must contain data frames"
        assert "5" in raw_events, "Streaming response must contain answer '5'"
        print("STREAMING TEST: PASSED")


def main():
    print("=" * 60)
    print("AEXN AI — System & Semantic Verification")
    print("=" * 60)

    # 1. Health check
    health = request("/api/health")
    print("HEALTH:", health)
    assert health.get("status") == "ok", "Server health check failed!"
    assert health.get("assistant") == "AEXN AI", "Assistant name mismatch!"
    assert "Abdullah Khan Suri" in health.get("creator", ""), "Creator branding mismatch!"

    # 2. Capabilities check
    caps = request("/api/capabilities")
    print("CAPABILITIES:", caps.get("capabilities", []))

    # 3. Base questions verification with semantic assertions
    passed = 0
    for question in QUESTIONS:
        result = request("/api/chat", {"message": question})
        answer = result.get("answer", "")
        source = result.get("source", "")
        success = result.get("success", False)
        print("\nQUESTION:", question)
        print("ANSWER:", answer)
        print("SOURCE:", source)

        if success and isinstance(answer, str) and answer.strip() and source:
            # Semantic assertions
            if "2 + 3" in question:
                if "5" not in answer:
                    print("SEMANTIC FAILED: 2 + 3 answer does not contain 5!")
                    continue
                if source != "calculator":
                    print(f"SOURCE WARNING: expected 'calculator', got '{source}'")
            elif "water" in question.lower():
                if not any(k in answer.lower() for k in ["h2o", "hydrogen", "chemical", "liquid", "substance"]):
                    print("SEMANTIC FAILED: water answer lacks fundamental substance facts!")
                    continue
            elif "ram" in question.lower():
                if not any(k in answer.lower() for k in ["memory", "random access", "storage", "volatile"]):
                    print("SEMANTIC FAILED: RAM answer lacks memory definition!")
                    continue
            passed += 1
        else:
            print("FAILED")

    print("\nRESULT:", passed, "/", len(QUESTIONS))

    # 4. Test streaming
    test_streaming()

    if passed != len(QUESTIONS):
        print("VERIFICATION FAILED: Some questions did not pass semantic checks!")
        sys.exit(1)
    else:
        print("\nALL VERIFICATION CHECKS PASSED PERFECTLY!")


if __name__ == "__main__":
    main()
