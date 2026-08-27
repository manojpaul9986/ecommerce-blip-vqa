"""
Training engine for fine-tuning BLIP-vqa-base with LoRA on ABO dataset.
"""

import os
import json
import time
import argparse
from typing import Dict, Any
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from src.dataset import get_dataloaders
from src.model import get_vqa_model_and_processor


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    gradient_accumulation_steps: int = 1,
    epoch: int = 1
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    optimizer.zero_grad()

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=True)
    for step, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch["pixel_values"].to(device)
        decoder_input_ids = batch["decoder_input_ids"].to(device)
        labels = batch["labels"].to(device)

        with torch.cuda.amp.autocast(dtype=torch.float16, enabled=(device.type == "cuda")):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                decoder_input_ids=decoder_input_ids,
                labels=labels
            )
            loss = outputs.loss / gradient_accumulation_steps

        scaler.scale(loss).backward()

        if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == num_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

        current_loss = loss.item() * gradient_accumulation_steps
        total_loss += current_loss
        pbar.set_postfix({"loss": f"{current_loss:.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    epoch: int = 1
) -> float:
    model.eval()
    total_loss = 0.0
    num_batches = len(dataloader)

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]", leave=True)
    with torch.no_grad():
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)
            labels = batch["labels"].to(device)

            with torch.cuda.amp.autocast(dtype=torch.float16, enabled=(device.type == "cuda")):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    decoder_input_ids=decoder_input_ids,
                    labels=labels
                )
                loss = outputs.loss

            total_loss += loss.item()
            pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})

    avg_val_loss = total_loss / max(num_batches, 1)
    return avg_val_loss


def run_training(
    train_file: str,
    val_file: str,
    output_dir: str,
    model_name: str = "Salesforce/blip-vqa-base",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 1,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    num_workers: int = 2
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    model, processor = get_vqa_model_and_processor(
        model_name=model_name,
        use_lora=True,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        freeze_vision=True
    )
    model.to(device)

    loaders = get_dataloaders(
        train_source=train_file,
        val_source=val_file,
        test_source=None,
        processor=processor,
        batch_size=batch_size,
        num_workers=num_workers
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    total_training_steps = (len(train_loader) // gradient_accumulation_steps) * epochs
    warmup_steps = int(0.1 * total_training_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}
    start_time = time.time()

    print(f"\nStarting training for {epochs} epochs ({total_training_steps} optimization steps)...")
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            gradient_accumulation_steps=gradient_accumulation_steps,
            epoch=epoch
        )

        val_loss = validate(
            model=model,
            dataloader=val_loader,
            device=device,
            epoch=epoch
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"--- Epoch {epoch}/{epochs} Summary: Train Loss = {train_loss:.4f} | Val Loss = {val_loss:.4f} ---")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(output_dir, "best_lora_checkpoint")
            print(f">> New best validation loss! Saving LoRA adapter to {save_path}...")
            model.save_pretrained(save_path)
            processor.save_pretrained(save_path)

        latest_path = os.path.join(output_dir, "latest_lora_checkpoint")
        model.save_pretrained(latest_path)

    total_time_min = (time.time() - start_time) / 60
    print(f"\nTraining complete in {total_time_min:.2f} minutes. Best Val Loss: {best_val_loss:.4f}")

    with open(os.path.join(output_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return history


def main():
    parser = argparse.ArgumentParser(description="Train BLIP-VQA with LoRA")
    parser.add_argument("--train_file", type=str, default="./data/train.jsonl")
    parser.add_argument("--val_file", type=str, default="./data/val.jsonl")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--model_name", type=str, default="Salesforce/blip-vqa-base")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    run_training(
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        gradient_accumulation_steps=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_workers=args.workers
    )


if __name__ == "__main__":
    main()
