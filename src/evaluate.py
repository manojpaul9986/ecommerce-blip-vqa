"""
Evaluation module for BLIP VQA.
Computes overall and per-attribute Exact Match (EM) accuracy and token-level F1,
with optional side-by-side comparison against the base pretrained model.
"""

import os
import json
import argparse
from typing import Dict, List, Any, Tuple
from tqdm import tqdm
import pandas as pd
import torch
from transformers import BlipForQuestionAnswering, BlipProcessor
from peft import PeftModel

from src.dataset import ABOVQADataset


def normalize_text(text: str) -> str:
    """Normalize string for evaluation."""
    t = str(text).strip().lower()
    if t.endswith("."):
        t = t[:-1].strip()
    return t


def compute_exact_match(pred: str, ground_truth: str) -> int:
    """Return 1 if normalized strings match exactly, else 0."""
    return 1 if normalize_text(pred) == normalize_text(ground_truth) else 0


def compute_token_f1(pred: str, ground_truth: str) -> float:
    """Compute token-level F1 score between prediction and ground truth."""
    pred_tokens = normalize_text(pred).split()
    gt_tokens = normalize_text(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return 1.0 if pred_tokens == gt_tokens else 0.0

    common = set(pred_tokens) & set(gt_tokens)
    if not common:
        return 0.0

    precision = sum(min(pred_tokens.count(t), gt_tokens.count(t)) for t in common) / len(pred_tokens)
    recall = sum(min(pred_tokens.count(t), gt_tokens.count(t)) for t in common) / len(gt_tokens)
    
    if (precision + recall) == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def generate_predictions(
    model: torch.nn.Module,
    processor: BlipProcessor,
    dataset: ABOVQADataset,
    device: torch.device,
    max_new_tokens: int = 16,
    batch_size: int = 16
) -> List[Dict[str, Any]]:
    """
    Run autoregressive generation over a dataset.
    """
    model.eval()
    results = []
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: b
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating VQA Predictions"):
            images = [dataset._load_image(item["metadata"]["image_path"]) for item in batch]
            questions = [item["metadata"]["question"] for item in batch]

            inputs = processor(images=images, text=questions, return_tensors="pt", padding=True).to(device)
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
            generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)

            for item, pred in zip(batch, generated_texts):
                meta = item["metadata"]
                gt = meta["answer"]
                em = compute_exact_match(pred, gt)
                f1 = compute_token_f1(pred, gt)

                results.append({
                    "product_id": meta["product_id"],
                    "attribute": meta["attribute"],
                    "question": meta["question"],
                    "ground_truth": gt,
                    "prediction": normalize_text(pred),
                    "exact_match": em,
                    "f1_score": f1,
                    "image_path": meta["image_path"]
                })

    return results


def summarize_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate summary accuracy breakdown per attribute."""
    df = pd.DataFrame(results)
    if df.empty:
        return {}

    overall_em = df["exact_match"].mean() * 100
    overall_f1 = df["f1_score"].mean() * 100

    attr_breakdown = {}
    for attr, group in df.groupby("attribute"):
        attr_breakdown[attr] = {
            "count": len(group),
            "exact_match_pct": round(group["exact_match"].mean() * 100, 2),
            "f1_score_pct": round(group["f1_score"].mean() * 100, 2)
        }

    summary = {
        "total_samples": len(df),
        "overall_exact_match_pct": round(overall_em, 2),
        "overall_f1_score_pct": round(overall_f1, 2),
        "per_attribute": attr_breakdown
    }
    return summary


def run_evaluation(
    test_file: str,
    lora_path: str,
    base_model_name: str = "Salesforce/blip-vqa-base",
    compare_with_base: bool = True,
    output_dir: str = "./eval_results",
    batch_size: int = 16
) -> Dict[str, Any]:
    """Execute full evaluation pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on: {device}")

    processor = BlipProcessor.from_pretrained(base_model_name)
    test_dataset = ABOVQADataset(test_file, processor)
    print(f"Loaded {len(test_dataset)} test samples.")

    comparison_report = {}

    # 1. Base Model Zero-Shot (Optional)
    if compare_with_base:
        print("\n--- 1. Evaluating Pretrained Base Model (Zero-Shot) ---")
        base_model = BlipForQuestionAnswering.from_pretrained(base_model_name).to(device)
        base_results = generate_predictions(base_model, processor, test_dataset, device, batch_size=batch_size)
        base_summary = summarize_metrics(base_results)
        comparison_report["pretrained_base"] = base_summary
        
        # Free memory
        del base_model
        torch.cuda.empty_cache()

    # 2. Fine-Tuned Model (Base + LoRA)
    print("\n--- 2. Evaluating Fine-Tuned LoRA Model ---")
    base_model = BlipForQuestionAnswering.from_pretrained(base_model_name)
    ft_model = PeftModel.from_pretrained(base_model, lora_path).to(device)
    ft_results = generate_predictions(ft_model, processor, test_dataset, device, batch_size=batch_size)
    ft_summary = summarize_metrics(ft_results)
    comparison_report["fine_tuned_lora"] = ft_summary

    # 3. Print Results Table
    print("\n==================================================")
    print("               EVALUATION RESULTS SUMMARY          ")
    print("==================================================")
    if compare_with_base:
        print(f"Pretrained Base EM Accuracy: {base_summary.get('overall_exact_match_pct', 0)}%")
    print(f"Fine-Tuned LoRA EM Accuracy: {ft_summary.get('overall_exact_match_pct', 0)}%")
    
    print("\n--- Attribute Breakdown (Fine-Tuned LoRA) ---")
    for attr, metrics in ft_summary.get("per_attribute", {}).items():
        base_em = base_summary.get("per_attribute", {}).get(attr, {}).get("exact_match_pct", "N/A") if compare_with_base else "N/A"
        print(f"  [{attr.upper():<12}] -> Fine-Tuned: {metrics['exact_match_pct']}% | Baseline: {base_em}% (n={metrics['count']})")
    print("==================================================\n")

    # Save detailed predictions and summary
    pd.DataFrame(ft_results).to_csv(os.path.join(output_dir, "fine_tuned_predictions.csv"), index=False)
    with open(os.path.join(output_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)

    print(f"Saved evaluation outputs to {output_dir}")
    return comparison_report


def main():
    parser = argparse.ArgumentParser(description="Evaluate BLIP VQA Model")
    parser.add_argument("--test_file", type=str, default="./data/test.jsonl")
    parser.add_argument("--lora_path", type=str, required=True, help="Path to trained LoRA adapter")
    parser.add_argument("--base_model", type=str, default="Salesforce/blip-vqa-base")
    parser.add_argument("--compare_base", action="store_true", help="Compare against base pretrained model")
    parser.add_argument("--output_dir", type=str, default="./eval_results")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    run_evaluation(
        test_file=args.test_file,
        lora_path=args.lora_path,
        base_model_name=args.base_model,
        compare_with_base=args.compare_base,
        output_dir=args.output_dir,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()
