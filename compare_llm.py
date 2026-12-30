"""Score Gemini on the same test reviews.

Needs GEMINI_API_KEY. Run: python compare_llm.py --limit 50
"""
import argparse
import json
import os
import random
import time

import joblib

from train import RESULTS, SEED, split

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
PROMPT = "Is this movie review positive or negative overall? Reply with one word, positive or negative.\n\nReview:\n"


def parse(reply: str) -> int | None:
    word = (reply or "").strip().lower().strip(".*\"'")
    return {"positive": 1, "negative": 0}.get(word)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--pause", type=float, default=5, help="seconds between calls, for free-tier limits")
    args = parser.parse_args()
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    _, x_test, _, y_test = split()
    sample = random.Random(SEED).sample(list(zip(x_test, y_test)), args.limit)
    classic = joblib.load(RESULTS / "model.joblib").predict([text for text, _ in sample])
    llm = []
    for text, _ in sample:
        llm.append(parse(client.models.generate_content(model=MODEL, contents=PROMPT + text).text))
        time.sleep(args.pause)
    truth = [label for _, label in sample]
    score = lambda guesses: sum(int(g == t) for g, t in zip(guesses, truth)) / len(truth)
    report = {"reviews": len(truth), "classic_accuracy": score(classic), "llm": MODEL,
              "llm_accuracy": score(llm), "llm_unclear_replies": llm.count(None)}
    (RESULTS / "llm.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
