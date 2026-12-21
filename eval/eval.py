import time
import urllib.request
import json

API_URL = "http://127.0.0.1:8000/ask"

# Tailor these questions to match your uploaded PDF (e.g., resume_26.pdf)
TEST_CASES = [
    {
        "question": "What is this document about?",
        "expect_found": True,
        "expected_source": "resume_26.pdf",
        "expected_keywords": ["Barshojit", "Information Technology", "resume"],
    },
    {
        "question": "What programming languages or technical skills are listed?",
        "expect_found": True,
        "expected_source": "resume_26.pdf",
        "expected_keywords": ["Java", "SQL", "HTML"],
    },
    {
        "question": "What is the recipe for chocolate cake?",
        "expect_found": False,
        "expected_source": None,
        "expected_keywords": [],
    },
    {
        "question": "What is the current weather in Tokyo?",
        "expect_found": False,
        "expected_source": None,
        "expected_keywords": [],
    },
]


def ask_api(question: str, top_k: int = 4) -> tuple[dict, float]:
    payload = json.dumps({"question": question, "top_k": top_k}).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency = time.perf_counter() - start
    return data, latency


def run_eval() -> None:
    passed = 0
    total_latency = 0.0
    answerable_hits = 0
    answerable_total = 0
    fallback_hits = 0
    fallback_total = 0

    print(f"Running {len(TEST_CASES)} evaluation queries against {API_URL}...\n")

    for i, tc in enumerate(TEST_CASES, start=1):
        res, latency = ask_api(tc["question"])
        total_latency += latency

        found = res.get("found", False)
        answer = res.get("answer", "")
        citations = res.get("citations", [])
        sources = [c.get("source") for c in citations]

        ok = found == tc["expect_found"]
        if tc["expect_found"]:
            answerable_total += 1
            source_ok = tc["expected_source"] in sources if tc["expected_source"] else True
            kw_ok = any(k.lower() in answer.lower() for k in tc["expected_keywords"]) if tc["expected_keywords"] else True
            ok = ok and source_ok and kw_ok
            if ok:
                answerable_hits += 1
        else:
            fallback_total += 1
            if ok:
                fallback_hits += 1

        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] Q{i} ({latency:.2f}s): {tc['question']}")
        print(f"       found={found} (expected {tc['expect_found']}) | sources={sources}")
        if not ok:
            print(f"       answer={answer}")

    print("\n--- Evaluation Summary ---")
    print(f"Overall Pass Rate : {passed}/{len(TEST_CASES)} ({(passed/len(TEST_CASES))*100:.1f}%)")
    print(f"Retrieval Hit Rate: {answerable_hits}/{answerable_total}")
    print(f"Fallback Accuracy : {fallback_hits}/{fallback_total}")
    print(f"Average Latency   : {total_latency/len(TEST_CASES):.2f}s")


if __name__ == "__main__":
    run_eval()
