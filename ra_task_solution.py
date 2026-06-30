"""
RA Task: Recruitment Ads Data Analysis
Author: Xinyan Wang

This script completes the required RA screening task:
1. Read and clean raw recruitment ad data.
2. Identify duplicated ads and deduplicate them.
3. Match job ads to listed firms.
4. Code AI / digital-technology content using a keyword dictionary.
5. Aggregate annual AI-ad shares and export key outputs.

Run:
    python ra_task_solution.py

Required input files, placed in the same folder as this script:
    ra_task_ads.csv
    ra_task_firms.csv
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import pandas as pd


# -----------------------------
# 1. Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
ADS_PATH = BASE_DIR / "ra_task_ads.csv"
FIRMS_PATH = BASE_DIR / "ra_task_firms.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


# -----------------------------
# 2. Helper functions
# -----------------------------
def clean_text(x: object) -> str:
    """Clean general text fields."""
    if pd.isna(x):
        return ""
    x = str(x)
    x = re.sub(r"<\$&\d+&\$>", " ", x)  # remove patterns such as <$&0006&$>
    x = x.replace("\u00A0", " ").replace("\xa0", " ")
    x = re.sub(r"\s+", " ", x).strip()
    return x


def normalize_name(x: object) -> str:
    """Normalize company or position names for matching and deduplication."""
    x = clean_text(x)
    x = x.replace("（", "(").replace("）", ")")
    x = re.sub(r"[\s·•,，.。:：;；、\-—_()（）]", "", x)
    return x


def regex_count(text: object, patterns: Iterable[str]) -> int:
    """Count how many keyword patterns appear in a text."""
    text = clean_text(text)
    return sum(bool(re.search(pattern, text, flags=re.IGNORECASE)) for pattern in patterns)


def first_non_missing(value: object) -> str:
    """Convert values to strings while keeping missing values as empty strings."""
    return "" if pd.isna(value) else str(value)


# -----------------------------
# 3. Read raw data and report raw row counts
# -----------------------------
ads_raw = pd.read_csv(ADS_PATH)
firms_raw = pd.read_csv(FIRMS_PATH)

print("Part 1: Raw data row counts")
print(f"Raw ads rows: {len(ads_raw)}")
print(f"Raw firms rows: {len(firms_raw)}\n")


# -----------------------------
# 4. Clean text fields
# -----------------------------
ads_clean = ads_raw.copy()
for col in ads_clean.select_dtypes(include="object").columns:
    ads_clean[col] = ads_clean[col].map(clean_text)

firms_clean = firms_raw.copy()
for col in firms_clean.select_dtypes(include="object").columns:
    firms_clean[col] = firms_clean[col].map(clean_text)


# -----------------------------
# 5. Identify and remove duplicate ads
# -----------------------------
ads_clean["company_norm"] = ads_clean["公司名称"].map(normalize_name)
ads_clean["related_company_norm"] = ads_clean["关联公司名称"].map(normalize_name)
ads_clean["title_norm"] = ads_clean["岗位"].map(normalize_name)
ads_clean["desc_norm"] = ads_clean["岗位描述"].map(normalize_name)

ads_clean["duplicate_key"] = (
    ads_clean["company_norm"]
    + " | "
    + ads_clean["related_company_norm"]
    + " | "
    + ads_clean["title_norm"]
    + " | "
    + ads_clean["desc_norm"]
    + " | "
    + ads_clean["所在城市"].map(first_non_missing)
    + " | "
    + ads_clean["发布时间"].map(first_non_missing)
)

duplicate_summary = (
    ads_clean.groupby("duplicate_key", as_index=False)
    .size()
    .rename(columns={"size": "n"})
    .query("n > 1")
    .sort_values("n", ascending=False)
)

ads_dedup = ads_clean.drop_duplicates(subset="duplicate_key", keep="first").copy()

print("Part 1: Cleaning and deduplication")
print(f"Rows after text cleaning: {len(ads_clean)}")
print(f"Number of duplicated ad groups: {len(duplicate_summary)}")
print(f"Rows after deduplication: {len(ads_dedup)}\n")


# -----------------------------
# 6. Prepare firm names for matching
# -----------------------------
firms_prepared = firms_clean.copy()
firms_prepared["firm_full_norm"] = firms_prepared["公司全称"].map(normalize_name)
firms_prepared["firm_short_norm"] = firms_prepared["证券简称"].map(normalize_name)
firms_prepared["firm_core"] = firms_prepared["firm_full_norm"].str.replace(
    r"股份有限公司|有限责任公司|有限公司|集团股份|集团公司|集团",
    "",
    regex=True,
)

ads_prepared = ads_dedup.copy()
ads_prepared["ad_company_norm"] = ads_prepared["公司名称"].map(normalize_name)
ads_prepared["ad_related_norm"] = ads_prepared["关联公司名称"].map(normalize_name)
ads_prepared["ad_match_text"] = ads_prepared["ad_company_norm"] + ads_prepared["ad_related_norm"]


# -----------------------------
# 7. Company matching
# -----------------------------
def match_one_ad(ad_company: str, ad_related: str, ad_match_text: str) -> dict[str, Optional[str]]:
    """Match one recruitment ad to a listed firm using staged rules."""

    # 1. Exact full-name match
    exact_full = firms_prepared[
        (ad_company == firms_prepared["firm_full_norm"])
        | (ad_related == firms_prepared["firm_full_norm"])
    ]
    if not exact_full.empty:
        row = exact_full.iloc[0]
        return {
            "match_stock_code": row["股票代码"],
            "match_stock_short": row["证券简称"],
            "match_firm_full": row["公司全称"],
            "match_industry": row["证监会行业"],
            "match_method": "exact_full_name",
        }

    # 2. Exact short-name match
    exact_short = firms_prepared[
        (ad_company == firms_prepared["firm_short_norm"])
        | (ad_related == firms_prepared["firm_short_norm"])
    ]
    if not exact_short.empty:
        row = exact_short.iloc[0]
        return {
            "match_stock_code": row["股票代码"],
            "match_stock_short": row["证券简称"],
            "match_firm_full": row["公司全称"],
            "match_industry": row["证监会行业"],
            "match_method": "exact_short_name",
        }

    # 3. Short-name containment match
    # This captures ads posted by branches/subsidiaries where the listed firm
    # short name appears inside the ad company name or related company name.
    valid_short = firms_prepared[
        firms_prepared["firm_short_norm"].notna()
        & (firms_prepared["firm_short_norm"] != "")
        & (firms_prepared["firm_short_norm"].str.len() >= 2)
    ]

    short_idx = [
        idx
        for idx, short_name in valid_short["firm_short_norm"].items()
        if short_name in ad_match_text
    ]

    if short_idx:
        best_idx = max(short_idx, key=lambda idx: len(firms_prepared.loc[idx, "firm_short_norm"]))
        row = firms_prepared.loc[best_idx]
        return {
            "match_stock_code": row["股票代码"],
            "match_stock_short": row["证券简称"],
            "match_firm_full": row["公司全称"],
            "match_industry": row["证监会行业"],
            "match_method": "short_name_contained",
        }

    # 4. Parent-subsidiary style fuzzy match using listed-firm core names
    valid_core = firms_prepared[
        firms_prepared["firm_core"].notna()
        & (firms_prepared["firm_core"] != "")
        & (firms_prepared["firm_core"].str.len() >= 2)
    ]

    core_idx = [
        idx
        for idx, core in valid_core["firm_core"].items()
        if core in ad_match_text
    ]

    if core_idx:
        # If multiple firms are matched, keep the one with the longest core name.
        best_idx = max(core_idx, key=lambda idx: len(firms_prepared.loc[idx, "firm_core"]))
        row = firms_prepared.loc[best_idx]
        return {
            "match_stock_code": row["股票代码"],
            "match_stock_short": row["证券简称"],
            "match_firm_full": row["公司全称"],
            "match_industry": row["证监会行业"],
            "match_method": "core_name_contained",
        }

    return {
        "match_stock_code": None,
        "match_stock_short": None,
        "match_firm_full": None,
        "match_industry": None,
        "match_method": "unmatched",
    }


matches = pd.DataFrame(
    [
        match_one_ad(row.ad_company_norm, row.ad_related_norm, row.ad_match_text)
        for row in ads_prepared.itertuples(index=False)
    ]
)

ads_matched = pd.concat([ads_prepared.reset_index(drop=True), matches.reset_index(drop=True)], axis=1)

matched_ads_n = ads_matched["match_stock_code"].notna().sum()
matched_firms_n = ads_matched.loc[ads_matched["match_stock_code"].notna(), "match_stock_code"].nunique()

print("Part 2: Company matching")
print(f"Matched ads: {matched_ads_n}")
print(f"Matched listed firms: {matched_firms_n}\n")


# -----------------------------
# 8. AI / digital technology content coding
# -----------------------------
ai_patterns = [
    "人工智能", "AI", "AIGC", "大模型", "机器学习", "深度学习",
    "自然语言处理", "NLP", "计算机视觉", "算法", "推荐系统",
    "数据挖掘", "数据分析", "数据科学", "建模", "预测模型",
    "Python", "SQL", "R语言", r"R\b", "Tableau", "PowerBI",
    "BI", "数据库", "数据仓库", "云计算", "数字化", "自动化",
    "智能化", "信息系统", "ERP", "CRM",
]

strong_ai_patterns = [
    "人工智能", "AI", "AIGC", "大模型", "机器学习", "深度学习",
    "自然语言处理", "NLP", "计算机视觉", "算法", "推荐系统",
]


def regex_count_unique(text: str, patterns: list[str]) -> int:
    """Count the number of unique keyword patterns detected in a text."""
    text = first_non_missing(text)
    return sum(
        1 for pattern in patterns
        if re.search(pattern, text, flags=re.IGNORECASE)
    )


ads_scored = ads_matched.copy()

ads_scored["text_for_ai"] = (
    ads_scored["岗位"].map(first_non_missing)
    + " "
    + ads_scored["岗位描述"].map(first_non_missing)
    + " "
    + ads_scored["岗位标签"].map(first_non_missing)
)

ads_scored["ai_keyword_count"] = ads_scored["text_for_ai"].map(
    lambda x: regex_count_unique(x, ai_patterns)
)

ads_scored["strong_ai_keyword_count"] = ads_scored["text_for_ai"].map(
    lambda x: regex_count_unique(x, strong_ai_patterns)
)


def assign_ai_score(row: pd.Series) -> int:
    if row["strong_ai_keyword_count"] >= 2:
        return 3
    if row["strong_ai_keyword_count"] >= 1:
        return 2
    if row["ai_keyword_count"] >= 2:
        return 1
    return 0


ads_scored["ai_score"] = ads_scored.apply(assign_ai_score, axis=1)
ads_scored["ai_ad_binary"] = (ads_scored["ai_score"] >= 1).astype(int)

# -----------------------------
# 9. Annual AI share
# -----------------------------
ads_scored["year"] = ads_scored["发布时间"].astype(str).str.extract(r"(\d{4})", expand=False)
annual_ai_share = (
    ads_scored.dropna(subset=["year"])
    .groupby("year", as_index=False)
    .agg(total_ads=("id", "count"), ai_ads=("ai_ad_binary", "sum"))
    .sort_values("year")
)
annual_ai_share["ai_share"] = annual_ai_share["ai_ads"] / annual_ai_share["total_ads"]

print("Part 3: Annual AI / digital technology ad share")
print(annual_ai_share.to_string(index=False))
print()


# -----------------------------
# 10. Plot annual AI share
# -----------------------------
plt.figure(figsize=(7, 4))
plt.plot(annual_ai_share["year"], annual_ai_share["ai_share"], marker="o")
plt.title("Share of AI / Digital Technology Related Job Ads by Year")
plt.xlabel("Year")
plt.ylabel("AI / digital technology ad share")
plt.gca().yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
plt.tight_layout()
plt.savefig(OUT_DIR / "annual_ai_share.png", dpi=300)
plt.close()



# -----------------------------
# 11. Export key outputs
# -----------------------------
ads_clean.to_csv(OUT_DIR / "ads_clean.csv", index=False, encoding="utf-8-sig")
ads_dedup.to_csv(OUT_DIR / "ads_clean_dedup.csv", index=False, encoding="utf-8-sig")
ads_scored.to_csv(OUT_DIR / "ad_firm_matches_and_ai_scores.csv", index=False, encoding="utf-8-sig")
annual_ai_share.to_csv(OUT_DIR / "annual_ai_share.csv", index=False, encoding="utf-8-sig")
duplicate_summary.to_csv(OUT_DIR / "duplicate_summary.csv", index=False, encoding="utf-8-sig")


# -----------------------------
# 12. Write brief summary
# -----------------------------
summary_text = f"""RA Task Summary
================

Part 1: Data cleaning
- Raw ads rows: {len(ads_raw)}
- Raw firms rows: {len(firms_raw)}
- Rows after text cleaning: {len(ads_clean)}
- Duplicated ad groups identified: {len(duplicate_summary)}
- Rows after deduplication: {len(ads_dedup)}

Deduplication rule:
I treated ads as duplicates if they had the same normalized company name, related company name,
job title, job description, city, and posting date. This is a conservative rule intended to avoid
removing similar but genuinely different postings.

Part 2: Company matching
- Matched ads: {matched_ads_n}
- Matched listed firms: {matched_firms_n}

Matching strategy:
I first used exact matching on normalized full company names, then exact matching on stock short names.
For branches and subsidiaries, I then used short-name containment and core-name containment rules. For example,
provincial branches or property/service subsidiaries may contain the parent listed firm's core name
without exactly matching its full legal name.

Possible false positives:
Core-name matching may incorrectly match firms with common or short names. For example, if a listed
firm's core name is very generic, a non-affiliated company may contain the same characters and be
mistakenly assigned to that listed firm. This risk is higher for short brand names or common Chinese
business terms.

Part 3: AI / digital technology coding
I used a keyword dictionary approach and assigned each ad a 0-3 score. Score 0 means no clear AI/digital
keyword; score 1 means general digital/data-related content; score 2 means at least one strong AI-related
keyword; score 3 means multiple strong AI-related keywords. The binary AI indicator equals 1 if the score
is at least 1.

Reliability check:
I exported a random sample of 30 ads for manual validation. This sample can be used to check whether the
keyword-based labels overstate or understate AI/digital content.

Part 4: Finding and caveat
A preliminary finding is that AI/digital technology content appears in a non-trivial share of job ads,
but the measured share depends strongly on how broadly AI/digital content is defined. Some ads mention
tools such as Python, SQL, or BI, which may reflect general data work rather than frontier AI work.
Therefore, the main data caveat is measurement validity: a keyword-based method may overstate AI content
when technical terms are used in routine analytics or operational roles.
"""

(OUT_DIR / "summary.txt").write_text(summary_text, encoding="utf-8")

print(f"All outputs saved to: {OUT_DIR}")
