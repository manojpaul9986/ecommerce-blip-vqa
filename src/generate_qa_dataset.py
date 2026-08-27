"""
Dataset generation pipeline for ABO VQA fine-tuning.
Parses ABO metadata and images.csv, extracts product attributes,
applies multi-template question augmentation, and splits by product_id.
"""

import os
import glob
import gzip
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
from sklearn.model_selection import train_test_split

# Multi-template questions per attribute to encourage robust generalization
QUESTION_TEMPLATES = {
    "color": [
        "What color is this product?",
        "What is the color of this item?",
        "What color is shown in the image?",
        "Tell me the color of this product.",
        "What shade or color is this item?"
    ],
    "material": [
        "What material is this product made of?",
        "What is the material of this item?",
        "What material is used in this product?",
        "What is this product crafted from?",
        "Which material is this made out of?"
    ],
    "product_type": [
        "What type of product is this?",
        "What kind of item is shown?",
        "What is this product?",
        "What category does this item belong to?",
        "Identify the product in the image."
    ],
    "brand": [
        "What brand is this product?",
        "Who is the brand or manufacturer of this item?",
        "Which brand makes this product?",
        "What brand name is on this item?"
    ]
}


def extract_attribute_value(field_data: Any, is_product_type: bool = False) -> Optional[str]:
    """
    Extract clean string value from ABO metadata field.
    - Handles localized dictionaries with language_tag ('en_US', 'en_GB', 'en_IN', etc.)
    - Handles un-tagged enum fields like product_type ('CELLULAR_PHONE_CASE' -> 'cellular phone case')
    - Handles standardized_values fallback for colors/materials
    """
    if not field_data:
        return None
    if isinstance(field_data, str):
        val = field_data.strip().lower()
        return val.replace("_", " ") if is_product_type else val
    if isinstance(field_data, list):
        for entry in field_data:
            if isinstance(entry, dict):
                tag = entry.get("language_tag", "")
                val = entry.get("value", "")

                # Check standardized_values as a high-quality fallback
                std_vals = entry.get("standardized_values", [])
                if not val and std_vals and isinstance(std_vals, list) and len(std_vals) > 0:
                    val = std_vals[0]

                if not val:
                    continue

                # For product_type, language_tag is omitted; clean up underscores
                if is_product_type:
                    return str(val).strip().lower().replace("_", " ")

                # For localized text fields (color, material, brand)
                if not tag or tag.startswith("en") or tag == "en_US":
                    return str(val).strip().lower()
            elif isinstance(entry, str) and entry.strip():
                val = entry.strip().lower()
                return val.replace("_", " ") if is_product_type else val
    return None


def clean_answer(answer: str) -> str:
    """Normalize answer text."""
    ans = answer.strip().lower()
    if ans.endswith("."):
        ans = ans[:-1].strip()
    return ans


def load_image_lookup(images_csv_path: str, image_root_dir: str) -> Dict[str, str]:
    """
    Build a mapping of image_id -> resolved absolute/relative image file path.
    ABO images.csv typically contains columns: 'image_id', 'path'
    """
    lookup = {}
    if not os.path.exists(images_csv_path):
        print(f"[Warning] images.csv not found at {images_csv_path}. Falling back to filename matching.")
        return lookup

    df = pd.read_csv(images_csv_path)
    for _, row in df.iterrows():
        img_id = str(row.get("image_id", "")).strip()
        rel_path = str(row.get("path", "")).strip()
        if img_id and rel_path:
            full_path = os.path.join(image_root_dir, rel_path)
            lookup[img_id] = full_path
    print(f"Loaded {len(lookup)} image mappings from {images_csv_path}")
    return lookup


def parse_metadata_file(filepath: str) -> List[Dict[str, Any]]:
    """Parse a single JSON or JSON.gz ABO metadata file."""
    records = []
    open_fn = gzip.open if filepath.endswith(".gz") else open
    mode = "rt" if filepath.endswith(".gz") else "r"

    with open_fn(filepath, mode, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def generate_qa_pairs_from_records(
    records: List[Dict[str, Any]],
    image_lookup: Dict[str, str],
    image_root_dir: str,
    augment_templates: bool = True,
    verify_images_exist: bool = False
) -> pd.DataFrame:
    """
    Extract color, material, product_type, and brand from ABO records
    and generate template QA samples.
    """
    qa_samples = []

    for item in records:
        product_id = item.get("item_id") or item.get("product_id")
        if not product_id:
            continue

        main_img_id = item.get("main_image_id")
        # Try to resolve image path
        img_path = None
        if main_img_id and main_img_id in image_lookup:
            img_path = image_lookup[main_img_id]
        elif main_img_id:
            # Fallback: check if file directly exists in image_root_dir
            for ext in [".jpg", ".png", ".jpeg"]:
                candidate = os.path.join(image_root_dir, f"{main_img_id}{ext}")
                if os.path.exists(candidate):
                    img_path = candidate
                    break
            if not img_path:
                img_path = os.path.join(image_root_dir, f"{main_img_id}.jpg")

        if not img_path:
            continue

        if verify_images_exist and not os.path.exists(img_path):
            continue

        # Extract attributes
        attr_map = {
            "color": extract_attribute_value(item.get("color")),
            "material": extract_attribute_value(item.get("material")),
            "product_type": extract_attribute_value(item.get("product_type"), is_product_type=True),
            "brand": extract_attribute_value(item.get("brand"))
        }

        # Create QA pairs
        for attr, raw_ans in attr_map.items():
            if raw_ans:
                ans = clean_answer(raw_ans)
                if not ans:
                    continue

                if augment_templates:
                    # Choose a random template from the pool
                    question = random.choice(QUESTION_TEMPLATES[attr])
                else:
                    question = QUESTION_TEMPLATES[attr][0]

                qa_samples.append({
                    "product_id": str(product_id),
                    "image_path": img_path,
                    "attribute": attr,
                    "question": question,
                    "answer": ans
                })

    df = pd.DataFrame(qa_samples)
    print(f"Generated {len(df)} total QA pairs across {df['product_id'].nunique() if not df.empty else 0} products.")
    return df


def split_dataset_by_product(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split QA dataframe strictly by product_id to prevent train/val/test data leakage.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"

    unique_products = df["product_id"].unique()
    test_val_size = val_ratio + test_ratio

    train_pids, val_test_pids = train_test_split(
        unique_products,
        test_size=test_val_size,
        random_state=random_seed
    )

    # Split val and test
    relative_test_size = test_ratio / test_val_size
    val_pids, test_pids = train_test_split(
        val_test_pids,
        test_size=relative_test_size,
        random_state=random_seed
    )

    train_df = df[df["product_id"].isin(train_pids)].reset_index(drop=True)
    val_df = df[df["product_id"].isin(val_pids)].reset_index(drop=True)
    test_df = df[df["product_id"].isin(test_pids)].reset_index(drop=True)

    print(f"Split completed by product_id:")
    print(f"  - Train: {len(train_df)} samples ({len(train_pids)} products)")
    print(f"  - Val:   {len(val_df)} samples ({len(val_pids)} products)")
    print(f"  - Test:  {len(test_df)} samples ({len(test_pids)} products)")

    return train_df, val_df, test_df


def save_splits_to_jsonl(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str
) -> None:
    """Export splits to jsonl format."""
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_json(os.path.join(output_dir, "train.jsonl"), orient="records", lines=True)
    val_df.to_json(os.path.join(output_dir, "val.jsonl"), orient="records", lines=True)
    test_df.to_json(os.path.join(output_dir, "test.jsonl"), orient="records", lines=True)
    print(f"Saved train.jsonl, val.jsonl, and test.jsonl to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate ABO VQA Dataset")
    parser.add_argument("--metadata_dir", type=str, required=True, help="Path to ABO metadata json/json.gz directory")
    parser.add_argument("--images_csv", type=str, default="", help="Path to images.csv")
    parser.add_argument("--image_root", type=str, required=True, help="Root folder where images reside")
    parser.add_argument("--output_dir", type=str, default="./data", help="Output directory for jsonl files")
    parser.add_argument("--verify_images", action="store_true", help="Verify image files exist on disk")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    # 1. Load image lookup
    image_lookup = {}
    if args.images_csv and os.path.exists(args.images_csv):
        image_lookup = load_image_lookup(args.images_csv, args.image_root)

    # 2. Gather metadata files
    meta_files = glob.glob(os.path.join(args.metadata_dir, "*.json*")) + \
                 glob.glob(os.path.join(args.metadata_dir, "**", "*.json*"), recursive=True)
    print(f"Found {len(meta_files)} metadata files in {args.metadata_dir}")

    all_records = []
    for mf in meta_files:
        all_records.extend(parse_metadata_file(mf))
    print(f"Loaded {len(all_records)} total metadata records.")

    # 3. Generate QA dataframe
    df = generate_qa_pairs_from_records(
        records=all_records,
        image_lookup=image_lookup,
        image_root_dir=args.image_root,
        augment_templates=True,
        verify_images_exist=args.verify_images
    )

    if df.empty:
        print("[Error] No QA pairs generated. Check metadata paths and field structure.")
        return

    # 4. Split and Save
    train_df, val_df, test_df = split_dataset_by_product(df, random_seed=args.seed)
    save_splits_to_jsonl(train_df, val_df, test_df, args.output_dir)


if __name__ == "__main__":
    main()
