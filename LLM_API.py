# ============================================================
# Bonus: LLM API coding with DeepSeek
# Author: Xinyan Wang
# ============================================================

import os
import json
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from openai import OpenAI


# -----------------------------
# 1. Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "LLM_outputs"
OUT_DIR.mkdir(exist_ok=True)

TASK_DIR = BASE_DIR / "outputs"

INPUT_PATH = TASK_DIR / "ad_firm_matches_and_ai_scores.csv"

LLM_OUTPUT_PATH = OUT_DIR / "ad_firm_matches_ai_scores_with_llm.csv"
LLM_ANNUAL_PATH = OUT_DIR / "annual_ai_share_llm.csv"
VALIDATION_PATH = OUT_DIR / "manual_validation_sample_llm.csv"


# -----------------------------
# 2. API setup
# -----------------------------
api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError(
        "DEEPSEEK_API_KEY is not set. "
        "Please run: export DEEPSEEK_API_KEY='your_key'"
    )

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)


# -----------------------------
# 3. Helper functions
# -----------------------------
def first_non_missing(value: object) -> str:
    return "" if pd.isna(value) else str(value)


def parse_json_safely(text: str) -> dict:
    """
    Parse model output as JSON.
    If the model adds extra text, try to extract the JSON part.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def llm_code_ai_content(title: str, description: str, tags: str) -> dict[str, Optional[str]]:
    """
    Use DeepSeek API to code one recruitment ad.
    Return a 0-3 AI/digital technology intensity score.
    """

    prompt = f"""
You are coding Chinese recruitment advertisements for AI / digital technology content.

Please assign an AI/digital technology intensity score from 0 to 3.

Scoring rule:
0 = No clear AI, digital, data, or technical content.
1 = General digital/data-related skills, such as SQL, Python, BI, data analysis, information systems, ERP, CRM.
2 = Clear AI-related content, such as machine learning, deep learning, NLP, computer vision, algorithm, recommendation system.
3 = Core AI research/development role, where AI/ML/algorithm development is central to the job.

Important:
- Do not over-score a job only because it mentions office software or ordinary computer use.
- If the job mainly involves routine data analysis, reporting, BI, ERP, or digital operation, score 1.
- If AI/ML/algorithm development is central to the role, score 2 or 3.
- Return ONLY valid JSON.

Required JSON format:
{{
  "llm_ai_score": 0,
  "llm_ai_binary": 0,
  "llm_reason": "brief reason in Chinese"
}}

Job title:
{title}

Job description:
{description}

Job tags:
{tags}
"""

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a careful research assistant doing structured text annotation."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content
            result = parse_json_safely(content)

            score = int(result.get("llm_ai_score", 0))
            score = max(0, min(score, 3))

            return {
                "llm_ai_score": score,
                "llm_ai_binary": int(score >= 1),
                "llm_reason": result.get("llm_reason", "")
            }

        except Exception as e:
            if attempt < 2:
                time.sleep(2)
            else:
                return {
                    "llm_ai_score": None,
                    "llm_ai_binary": None,
                    "llm_reason": f"ERROR: {e}"
                }


# -----------------------------
# 4. Read previous output
# -----------------------------
ads = pd.read_csv(INPUT_PATH)

print("Input rows:", len(ads))
print("Input file:", INPUT_PATH)


# -----------------------------
# 5. Run LLM coding
# -----------------------------
llm_results = []

for row_num, row in enumerate(ads.itertuples(index=False), start=1):
    result = llm_code_ai_content(
        title=first_non_missing(getattr(row, "岗位")),
        description=first_non_missing(getattr(row, "岗位描述")),
        tags=first_non_missing(getattr(row, "岗位标签")),
    )

    llm_results.append(result)

    if row_num % 20 == 0:
        print(f"LLM coded {row_num} ads")

    time.sleep(0.2)


llm_results = pd.DataFrame(llm_results)

ads_llm = pd.concat(
    [ads.reset_index(drop=True), llm_results.reset_index(drop=True)],
    axis=1
)


# -----------------------------
# 6. Compare dictionary and LLM labels
# -----------------------------
ads_llm["dict_llm_agree"] = (
    ads_llm["ai_ad_binary"] == ads_llm["llm_ai_binary"]
).astype(int)

agreement_rate = ads_llm["dict_llm_agree"].mean()

print("LLM coding finished.")
print("Dictionary-LLM binary agreement rate:", round(agreement_rate, 3))


# -----------------------------
# 7. Annual AI share using LLM labels
# -----------------------------
ads_llm["year"] = ads_llm["发布时间"].astype(str).str.extract(r"(\d{4})")

annual_llm = (
    ads_llm.dropna(subset=["year"])
    .groupby("year", as_index=False)
    .agg(
        total_ads=("id", "count"),
        llm_ai_ads=("llm_ai_binary", "sum"),
    )
)

annual_llm["llm_ai_share"] = annual_llm["llm_ai_ads"] / annual_llm["total_ads"]
annual_llm = annual_llm.sort_values("year")

print("\nAnnual LLM AI share:")
print(annual_llm)


# -----------------------------
# 8. Manual validation sample
# -----------------------------
validation_sample = ads_llm.sample(
    n=min(30, len(ads_llm)),
    random_state=42
)[
    [
        "id", "公司名称", "岗位", "岗位描述", "岗位标签",
        "ai_score", "ai_ad_binary",
        "llm_ai_score", "llm_ai_binary", "llm_reason",
        "dict_llm_agree"
    ]
].copy()

validation_sample["manual_label"] = ""
validation_sample["manual_notes"] = ""


# -----------------------------
# 9. Export outputs
# -----------------------------
ads_llm.to_csv(LLM_OUTPUT_PATH, index=False, encoding="utf-8-sig")
annual_llm.to_csv(LLM_ANNUAL_PATH, index=False, encoding="utf-8-sig")
validation_sample.to_csv(VALIDATION_PATH, index=False, encoding="utf-8-sig")

print("\nSaved files:")
print(LLM_OUTPUT_PATH)
print(LLM_ANNUAL_PATH)
print(VALIDATION_PATH)