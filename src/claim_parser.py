import os
import logging
import re
from typing import List, Optional
from datetime import date
import pandas as pd
from pydantic import BaseModel, Field, field_validator

# Configure logger
logger = logging.getLogger(__name__)

class ClaimRecord(BaseModel):
    claim_id: str = Field(..., min_length=1)
    user_id: str = Field(..., min_length=1)
    claim_amount: float = Field(..., ge=0.0)
    claim_type: str = Field(..., min_length=1)
    date: date
    images: List[str] = Field(default_factory=list)

    @field_validator("images", mode="before")
    @classmethod
    def parse_images(cls, v):
        if isinstance(v, str):
            if not v.strip():
                return []
            return [img.strip() for img in v.split(";") if img.strip()]
        if isinstance(v, list):
            return v
        return []

class UserHistory(BaseModel):
    user_id: str = Field(..., min_length=1)
    past_claim_count: int = Field(..., ge=0)
    accept_claim: int = Field(..., ge=0)
    manual_review_claim: int = Field(..., ge=0)
    rejected_claim: int = Field(..., ge=0)
    last_90_days_claim_count: int = Field(..., ge=0)
    history_flags: List[str] = Field(default_factory=list)
    history_summary: str = Field(default="")

    @field_validator("history_flags", mode="before")
    @classmethod
    def parse_flags(cls, v):
        if isinstance(v, str):
            if not v.strip():
                return []
            return [f.strip() for f in v.split(";") if f.strip()]
        if isinstance(v, list):
            return v
        return []

class EvidenceRequirement(BaseModel):
    claim_object: str = Field(..., min_length=1)
    issue_type: str = Field(..., min_length=1)
    minimum_image_evidence: int = Field(..., ge=0)


def load_csv_safely(file_path: str, required_columns: List[str]) -> pd.DataFrame:
    """Loads a CSV file using pandas, handles missing values, and checks schema."""
    logger.info(f"Loading CSV from {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSV file not found at: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        logger.error(f"Failed to read CSV file {file_path}: {e}")
        raise ValueError(f"Invalid CSV structure or corrupted file: {e}")

    # Check for missing columns
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV {file_path} is missing required columns: {missing_cols}")

    # Clean data (fill missing values appropriately or drop rows with critical missing items)
    # Fill nan with defaults depending on datatype
    for col in required_columns:
        if col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].fillna("")
            elif df[col].dtype in ['float64', 'int64']:
                df[col] = df[col].fillna(0.0)

    return df


def parse_claims(file_path: str) -> List[ClaimRecord]:
    """Parses and validates claims.csv into a list of ClaimRecord objects."""
    required = ["claim_id", "user_id", "claim_amount", "claim_type", "date", "images"]
    df = load_csv_safely(file_path, required)
    records = []
    for idx, row in df.iterrows():
        try:
            record = ClaimRecord(
                claim_id=str(row["claim_id"]),
                user_id=str(row["user_id"]),
                claim_amount=float(row["claim_amount"]),
                claim_type=str(row["claim_type"]),
                date=row["date"],  # Pydantic date validator handles string to date coercion
                images=row["images"]
            )
            records.append(record)
        except Exception as e:
            logger.warning(f"Row {idx} in {file_path} failed validation: {e}. Skipping.")
    logger.info(f"Successfully loaded {len(records)} ClaimRecords out of {len(df)} rows.")
    return records


def parse_user_history(file_path: str) -> List[UserHistory]:
    """Parses and validates user_history.csv into a list of UserHistory objects."""
    required = [
        "user_id", 
        "past_claim_count", 
        "accept_claim", 
        "manual_review_claim", 
        "rejected_claim", 
        "last_90_days_claim_count", 
        "history_flags", 
        "history_summary"
    ]
    df = load_csv_safely(file_path, required)
    records = []
    for idx, row in df.iterrows():
        try:
            record = UserHistory(
                user_id=str(row["user_id"]),
                past_claim_count=int(row["past_claim_count"]),
                accept_claim=int(row["accept_claim"]),
                manual_review_claim=int(row["manual_review_claim"]),
                rejected_claim=int(row["rejected_claim"]),
                last_90_days_claim_count=int(row["last_90_days_claim_count"]),
                history_flags=row["history_flags"],
                history_summary=str(row["history_summary"])
            )
            records.append(record)
        except Exception as e:
            logger.warning(f"Row {idx} in {file_path} failed validation: {e}. Skipping.")
    logger.info(f"Successfully loaded {len(records)} UserHistories out of {len(df)} rows.")
    return records


def parse_evidence_requirements(file_path: str) -> List[EvidenceRequirement]:
    """Parses and validates evidence_requirements.csv."""
    required = ["claim_object", "issue_type", "minimum_image_evidence"]
    df = load_csv_safely(file_path, required)
    records = []
    for idx, row in df.iterrows():
        try:
            record = EvidenceRequirement(
                claim_object=str(row["claim_object"]),
                issue_type=str(row["issue_type"]),
                minimum_image_evidence=int(row["minimum_image_evidence"])
            )
            records.append(record)
        except Exception as e:
            logger.warning(f"Row {idx} in {file_path} failed validation: {e}. Skipping.")
    logger.info(f"Successfully loaded {len(records)} EvidenceRequirements out of {len(df)} rows.")
    return records


def extract_claim_info(text: str) -> dict:
    """
    Extracts issue_type and object_part from user conversation/description text using rule-based keyword matching.
    """
    if not isinstance(text, str):
        return {"issue_type": "unknown", "object_part": "unknown"}
    
    text_lower = text.lower()

    # Define keyword mappings for issue types
    issue_keywords = {
        "dent": ["dent", "dented", "ding", "indentation"],
        "scratch": ["scratch", "scratched", "scrape", "scuffed", "abrasion"],
        "crack": ["crack", "cracked", "fracture", "split"],
        "glass_shatter": ["shatter", "shattered", "broken glass", "shattered glass", "spiderweb"],
        "broken_part": ["broken", "broke", "snapped", "smashed", "damaged", "shattered"],
        "missing_part": ["missing", "lost", "gone", "stolen", "fell off", "detached"],
        "torn_packaging": ["torn", "rip", "ripped", "teared", "slit"],
        "crushed_packaging": ["crushed", "dented box", "squashed", "bent box", "crumpled", "collapsed"],
        "water_damage": ["water", "wet", "liquid", "soaked", "drenched", "spill", "spilled", "moisture", "leak"],
        "stain": ["stain", "stained", "dirty", "mark", "marked", "smudge"],
        "none": ["no damage", "fine", "perfect", "good condition", "pristine", "intact"]
    }

    # Define keyword mappings for object types
    object_keywords = {
        "car": ["car", "vehicle", "automobile", "auto", "truck", "suv"],
        "laptop": ["laptop", "computer", "notebook", "pc", "macbook", "chromebook"],
        "package": ["package", "box", "parcel", "delivery", "shipment", "carton"]
    }

    # Define keyword mappings for parts (structured by object to resolve ambiguity)
    part_keywords = {
        "car": {
            "front_bumper": ["front bumper", "bumper"], 
            "rear_bumper": ["rear bumper", "back bumper"],
            "door": ["door", "side panel"],
            "hood": ["hood", "bonnet"],
            "windshield": ["windshield", "windscreen", "front glass"],
            "side_mirror": ["side mirror", "wing mirror", "mirror"],
            "headlight": ["headlight", "headlamp", "front light"],
            "taillight": ["taillight", "tail lamp", "rear light", "brake light"],
            "fender": ["fender"],
            "quarter_panel": ["quarter panel"],
            "body": ["body", "frame", "paint"]
        },
        "laptop": {
            "screen": ["screen", "display", "monitor", "lcd", "panel"],
            "keyboard": ["keyboard", "keys", "key"],
            "trackpad": ["trackpad", "touchpad", "mousepad"],
            "hinge": ["hinge", "hinges"],
            "lid": ["lid", "top cover", "back cover"],
            "corner": ["corner", "edge"],
            "port": ["port", "usb", "hdmi", "charging port", "jack"],
            "base": ["base", "bottom", "underside"],
            "body": ["body", "chassis", "casing"]
        },
        "package": {
            "box": ["box", "carton"],
            "package_corner": ["corner"],
            "package_side": ["side", "flap"],
            "seal": ["seal", "tape", "glue"],
            "label": ["label", "sticker", "barcode", "address"],
            "contents": ["contents", "inside", "items inside"],
            "item": ["item", "product", "goods"]
        }
    }

    # Detect issue type
    detected_issue = None
    for issue, keywords in issue_keywords.items():
        for kw in keywords:
            pattern = r'\b' + re.escape(kw) + r'\b'
            if re.search(pattern, text_lower):
                if issue in ["crack", "broken_part"] and ("glass" in text_lower or "windshield" in text_lower or "screen" in text_lower) and "shatter" in text_lower:
                    detected_issue = "glass_shatter"
                else:
                    detected_issue = issue
                break
        if detected_issue:
            break

    if not detected_issue:
        detected_issue = "unknown"

    # Detect object type first to narrow down the parts search
    detected_object = None
    for obj, keywords in object_keywords.items():
        for kw in keywords:
            pattern = r'\b' + re.escape(kw) + r'\b'
            if re.search(pattern, text_lower):
                detected_object = obj
                break
        if detected_object:
            break

    detected_part = None
    inferred_object = None

    if detected_object:
        for part, keywords in part_keywords[detected_object].items():
            for kw in keywords:
                if part == "front_bumper" and "rear bumper" in text_lower:
                    continue
                pattern = r'\b' + re.escape(kw) + r'\b'
                if re.search(pattern, text_lower):
                    detected_part = part
                    break
            if detected_part:
                break
    else:
        for obj, parts in part_keywords.items():
            for part, keywords in parts.items():
                for kw in keywords:
                    if part == "front_bumper" and "rear bumper" in text_lower:
                        continue
                    pattern = r'\b' + re.escape(kw) + r'\b'
                    if re.search(pattern, text_lower):
                        detected_part = part
                        inferred_object = obj
                        break
                if detected_part:
                    break
            if detected_part:
                break

    if not detected_part:
        detected_part = "unknown"

    return {
        "issue_type": detected_issue,
        "object_part": detected_part
    }


if __name__ == "__main__":
    # Inline quick unit tests for the module
    logging.basicConfig(level=logging.INFO)
    print("Testing claim_parser.py inline tests...")
    
    # Test Pydantic validation
    test_claim = ClaimRecord(
        claim_id="CLM001",
        user_id="USR101",
        claim_amount=150.0,
        claim_type="Auto Damage",
        date="2026-06-19",
        images="img1.jpg;img2.jpg"
    )
    assert len(test_claim.images) == 2
    assert test_claim.images[0] == "img1.jpg"
    
    # Test extract_claim_info
    res = extract_claim_info("My laptop screen cracked after falling.")
    assert res == {"issue_type": "crack", "object_part": "screen"}, f"Failed: {res}"
    print("ClaimRecord parsing and extract_claim_info tests passed!")
