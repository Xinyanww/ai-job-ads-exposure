# ============================================================
# Bonus: Deduplication Robustness Check
# Author: Xinyan Wang
# ============================================================

import re
from pathlib import Path

import pandas as pd


# -----------------------------
# 1. Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"

ADS_CLEAN_PATH = OUT_DIR / "ads_clean.csv"

CANDIDATE_OUTPUT_PATH = OUT_DIR / "dedup_robustness_candidates.csv"
SUMMARY_OUTPUT_PATH = OUT_DIR / "dedup_robustness_summary.csv"


# -----------------------------
# 2. Helper functions
# -----------------------------
def first_non_missing(value: object) -> str:
    """Convert missing values to empty strings and other values to strings."""
    return "" if pd.isna(value) else str(value)


def normalize_name(value: object) -> str:
    """Normalize company/job text for matching and duplicate detection."""
    text = first_non_missing(value)
    text = text.replace("（", "(").replace("）", ")")
    text = re.sub(r"[\s·•,，.。:：;；、\-—_()（）]", "", text)
    return text


# -----------------------------
# 3. Read cleaned ads
# -----------------------------
ads = pd.read_csv(ADS_CLEAN_PATH)

print("Cleaned ads rows:", len(ads))
print("Input file:", ADS_CLEAN_PATH)


# -----------------------------
# 4. Build strict and loose duplicate keys
# -----------------------------
ads["company_norm"] = ads["公司名称"].map(normalize_name)
ads["related_company_norm"] = ads["关联公司名称"].map(normalize_name)
ads["title_norm"] = ads["岗位"].map(normalize_name)
ads["desc_norm"] = ads["岗位描述"].map(normalize_name)
ads["city_norm"] = ads["所在城市"].map(normalize_name)
ads["date_norm"] = ads["发布时间"].map(first_non_missing)

# Main conservative rule used in the primary analysis
ads["strict_key"] = (
    ads["company_norm"]
    + " | "
    + ads["related_company_norm"]
    + " | "
    + ads["title_norm"]
    + " | "
    + ads["desc_norm"]
    + " | "
    + ads["city_norm"]
    + " | "
    + ads["date_norm"]
)

# Alternative loose rule for robustness check
# It intentionally ignores job description and posting date.
ads["loose_key"] = (
    ads["company_norm"]
    + " | "
    + ads["related_company_norm"]
    + " | "
    + ads["title_norm"]
    + " | "
    + ads["city_norm"]
)


# -----------------------------
# 5. Compare strict vs loose duplicate definitions
# -----------------------------
strict_summary = (
    ads.groupby("strict_key", as_index=False)
    .size()
    .rename(columns={"size": "strict_group_size"})
)

loose_summary = (
    ads.groupby("loose_key", as_index=False)
    .agg(
        loose_group_size=("id", "size"),
        strict_keys_in_loose_group=("strict_key", "nunique"),
        unique_descriptions=("desc_norm", "nunique"),
        unique_dates=("date_norm", "nunique"),
    )
)

# Candidate near-duplicates:
# Same loose key, but multiple strict keys.
# These are cases the strict rule may fail to collapse.
candidate_loose_keys = loose_summary[
    (loose_summary["loose_group_size"] > 1)
    & (loose_summary["strict_keys_in_loose_group"] > 1)
].copy()

candidate_ads = ads.merge(
    candidate_loose_keys[
        [
            "loose_key",
            "loose_group_size",
            "strict_keys_in_loose_group",
            "unique_descriptions",
            "unique_dates",
        ]
    ],
    on="loose_key",
    how="inner",
)

candidate_ads = candidate_ads.sort_values(
    ["loose_key", "发布时间", "id"],
    ascending=True,
)

# Add blank fields for manual review
candidate_ads["manual_same_ad"] = ""
candidate_ads["manual_notes"] = ""


# -----------------------------
# 6. Summary table
# -----------------------------
strict_dedup_rows = ads.drop_duplicates(subset=["strict_key"]).shape[0]
loose_dedup_rows = ads.drop_duplicates(subset=["loose_key"]).shape[0]

summary = pd.DataFrame(
    [
        {
            "metric": "cleaned_ads_rows",
            "value": len(ads),
            "note": "Number of ads after text cleaning, read from outputs/ads_clean.csv.",
        },
        {
            "metric": "rows_after_strict_dedup",
            "value": strict_dedup_rows,
            "note": "Deduplication using company + related company + title + description + city + posting date.",
        },
        {
            "metric": "rows_after_loose_dedup",
            "value": loose_dedup_rows,
            "note": "Alternative deduplication using company + related company + title + city.",
        },
        {
            "metric": "loose_groups_with_multiple_strict_keys",
            "value": len(candidate_loose_keys),
            "note": "Potential near-duplicate groups missed by strict rule.",
        },
        {
            "metric": "candidate_ads_for_manual_review",
            "value": len(candidate_ads),
            "note": "Ads to manually inspect for possible near-duplicates.",
        },
    ]
)


# -----------------------------
# 7. Export outputs
# -----------------------------
candidate_ads[
    [
        "id",
        "公司名称",
        "关联公司名称",
        "岗位",
        "岗位描述",
        "岗位标签",
        "所在城市",
        "发布时间",
        "loose_group_size",
        "strict_keys_in_loose_group",
        "unique_descriptions",
        "unique_dates",
        "strict_key",
        "loose_key",
        "manual_same_ad",
        "manual_notes",
    ]
].to_csv(CANDIDATE_OUTPUT_PATH, index=False, encoding="utf-8-sig")

summary.to_csv(SUMMARY_OUTPUT_PATH, index=False, encoding="utf-8-sig")

print("Deduplication robustness check finished.")
print(summary)
print("\nSaved files:")
print(CANDIDATE_OUTPUT_PATH)
print(SUMMARY_OUTPUT_PATH)