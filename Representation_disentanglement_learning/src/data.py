"""
Dataset loader for News Headlines Dataset for Sarcasm Detection (NHDSD).

Supports three data sources (tried in order):
  1. Explicit path passed via --data flag
  2. Auto-detected files under  <project>/data/
  3. A 40-headline built-in sample (for quick sanity-check runs)
"""

from __future__ import annotations

import json
import os
import random

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

# ---- built-in demo data (20 sarcastic + 20 non-sarcastic) ----------------
SAMPLE_HEADLINES = [
    # sarcastic  (The Onion style)
    {"headline": "Area Man Passionate Defender Of What He Imagines Constitution To Be", "is_sarcastic": 1},
    {"headline": "Report: Every Potential 2040 President Already Unelectable Due To Facebook", "is_sarcastic": 1},
    {"headline": "Nation's Dog Owners Demand To Know Who's A Good Boy", "is_sarcastic": 1},
    {"headline": "Study: Dolphins Not So Intelligent On Land", "is_sarcastic": 1},
    {"headline": "Scientists Politely Remind World That Clean Energy Technology Ready To Go Whenever", "is_sarcastic": 1},
    {"headline": "Nation's Economists Admit They Just Kind Of Make It Up As They Go", "is_sarcastic": 1},
    {"headline": "Man Returns To Work After Vacation With Fresh Reenergized Hatred For Job", "is_sarcastic": 1},
    {"headline": "Study: Average Person Becomes Unhinged Psychopath When Behind Wheel Of Car", "is_sarcastic": 1},
    {"headline": "Local Man Not Sure Why He Thought That Would Work", "is_sarcastic": 1},
    {"headline": "Breaking: Area Dad Confident He Could Coach Professional Sports Team", "is_sarcastic": 1},
    {"headline": "New Study Finds Most Self-Improvement Books Written By People Who Could Use Some", "is_sarcastic": 1},
    {"headline": "Local Man's Life Improved By Addition Of Unnecessary Kitchen Gadget", "is_sarcastic": 1},
    {"headline": "Report: Stating Current Year Still Insufficient Argument", "is_sarcastic": 1},
    {"headline": "Americans Celebrate 4th Of July With Fireworks Barbecues And Denial", "is_sarcastic": 1},
    {"headline": "Nation's Parents Admit They Have Been Making Up Bedtime Stories For Years", "is_sarcastic": 1},
    {"headline": "New iPhone Able To Predict Exactly When User Will Drop And Shatter It", "is_sarcastic": 1},
    {"headline": "World Scientists Admit They Just Don't Like Mice", "is_sarcastic": 1},
    {"headline": "Study Reveals Babies Are Stupid", "is_sarcastic": 1},
    {"headline": "Man Who Thought He Lost All Hope Loses Last Additional Bit Of Hope", "is_sarcastic": 1},
    {"headline": "Teenage Girl Blossoming Into Beautiful Object", "is_sarcastic": 1},
    # non-sarcastic  (HuffPost style)
    {"headline": "Former Vice President Biden Announces 2020 Presidential Campaign", "is_sarcastic": 0},
    {"headline": "Democrats Unveil New Economic Plan To Address Rising Costs", "is_sarcastic": 0},
    {"headline": "Climate Change Summit Reaches Historic Agreement On Emissions", "is_sarcastic": 0},
    {"headline": "Supreme Court Rules On Landmark Immigration Case", "is_sarcastic": 0},
    {"headline": "New Study Links Exercise To Improved Mental Health", "is_sarcastic": 0},
    {"headline": "Tech Giants Face Congressional Hearing On Data Privacy", "is_sarcastic": 0},
    {"headline": "Hurricane Season Expected To Be More Active This Year", "is_sarcastic": 0},
    {"headline": "Federal Reserve Raises Interest Rates For Third Time This Year", "is_sarcastic": 0},
    {"headline": "NASA Announces Discovery Of Water On Mars Surface", "is_sarcastic": 0},
    {"headline": "United Nations Reports Record Number Of Displaced People Worldwide", "is_sarcastic": 0},
    {"headline": "Education Department Releases New Guidelines For Student Loans", "is_sarcastic": 0},
    {"headline": "Global Markets React To Trade Deal Between US And China", "is_sarcastic": 0},
    {"headline": "Health Officials Warn Of Rising Flu Cases This Winter", "is_sarcastic": 0},
    {"headline": "Scientists Develop New Treatment For Rare Genetic Disease", "is_sarcastic": 0},
    {"headline": "Senate Passes Infrastructure Bill After Months Of Debate", "is_sarcastic": 0},
    {"headline": "Researchers Find New Species In Deep Ocean Expedition", "is_sarcastic": 0},
    {"headline": "World Leaders Meet To Discuss Nuclear Nonproliferation Treaty", "is_sarcastic": 0},
    {"headline": "Major Airlines Report Record Profits In Third Quarter", "is_sarcastic": 0},
    {"headline": "Environmental Groups Push For Stricter Pollution Standards", "is_sarcastic": 0},
    {"headline": "University Study Finds Benefits Of Bilingual Education Programs", "is_sarcastic": 0},
]


# ---------------------------------------------------------------------------
def _load_jsonl(path: str) -> list[dict]:
    records: list[dict] = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line.strip())
            records.append(
                {"headline": obj["headline"], "is_sarcastic": int(obj["is_sarcastic"])}
            )
    print(f"[data] loaded {len(records)} headlines from {path}")
    return records


def _find_data(explicit_path: str | None) -> list[dict]:
    if explicit_path and os.path.isfile(explicit_path):
        return _load_jsonl(explicit_path)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in (
        "Sarcasm_Headlines_Dataset_v2.json",
        "Sarcasm_Headlines_Dataset.json",
    ):
        cand = os.path.join(project_root, "data", name)
        if os.path.isfile(cand):
            return _load_jsonl(cand)

    print("[data] ⚠  no dataset file found – using 40-headline demo sample")
    return list(SAMPLE_HEADLINES)


# ---------------------------------------------------------------------------
class SarcasmHeadlineDataset(Dataset):
    def __init__(
        self,
        data_path: str | None = None,
        tokenizer_name: str = "facebook/bart-base",
        max_length: int = 64,
        split: str = "train",
        train_ratio: float = 0.9,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        records = _find_data(data_path)
        random.Random(42).shuffle(records)
        cut = int(len(records) * train_ratio)
        records = records[:cut] if split == "train" else records[cut:]

        self.headlines = [r["headline"] for r in records]
        self.labels = [r["is_sarcastic"] for r in records]

    def __len__(self) -> int:
        return len(self.headlines)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.headlines[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "style_label": torch.tensor(self.labels[idx], dtype=torch.long),
        }
