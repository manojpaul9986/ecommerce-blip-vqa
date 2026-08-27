"""
PyTorch Dataset and DataLoader module for BLIP VQA fine-tuning.
"""

import os
import json
from typing import Dict, List, Optional, Union, Any
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BlipProcessor


class ABOVQADataset(Dataset):
    """
    PyTorch Dataset for ABO Visual Question Answering.
    Formats inputs for Salesforce/blip-vqa-base.
    """

    def __init__(
        self,
        data_source: Union[str, pd.DataFrame, List[Dict[str, Any]]],
        processor: BlipProcessor,
        max_question_length: int = 32,
        max_answer_length: int = 16,
        image_transform = None
    ):
        self.processor = processor
        self.max_question_length = max_question_length
        self.max_answer_length = max_answer_length
        self.image_transform = image_transform

        if isinstance(data_source, str):
            self.samples = []
            with open(data_source, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.samples.append(json.loads(line.strip()))
        elif isinstance(data_source, pd.DataFrame):
            self.samples = data_source.to_dict(orient="records")
        elif isinstance(data_source, list):
            self.samples = data_source
        else:
            raise ValueError(f"Unsupported data_source type: {type(data_source)}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, image_path: str) -> Image.Image:
        """Safely load image with fallback if missing or corrupt."""
        try:
            if os.path.exists(image_path):
                img = Image.open(image_path).convert("RGB")
                if self.image_transform:
                    img = self.image_transform(img)
                return img
        except Exception as e:
            print(f"[Warning] Failed to load image at {image_path}: {e}")
        
        return Image.new("RGB", (384, 384), color=(240, 240, 240))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        image_path = sample.get("image_path", "")
        question = str(sample.get("question", ""))
        answer = str(sample.get("answer", ""))

        image = self._load_image(image_path)

        # Encode image & question using BlipProcessor
        encoding = self.processor(
            images=image,
            text=question,
            padding="max_length",
            max_length=self.max_question_length,
            truncation=True,
            return_tensors="pt"
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "pixel_values": encoding["pixel_values"].squeeze(0)
        }

        # Tokenize answer for decoder inputs and target labels
        if answer:
            ans_encoding = self.processor.tokenizer(
                answer,
                padding="max_length",
                max_length=self.max_answer_length,
                truncation=True,
                return_tensors="pt"
            )
            decoder_input_ids = ans_encoding["input_ids"].squeeze(0)
            
            # Mask padding token IDs with -100 for CrossEntropyLoss
            labels = decoder_input_ids.clone()
            pad_token_id = self.processor.tokenizer.pad_token_id
            labels[labels == pad_token_id] = -100
            
            item["decoder_input_ids"] = decoder_input_ids
            item["labels"] = labels

        # Preserve metadata
        item["metadata"] = {
            "product_id": sample.get("product_id", ""),
            "attribute": sample.get("attribute", ""),
            "question": question,
            "answer": answer,
            "image_path": image_path
        }

        return item


def vqa_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collator to batch tensors and keep metadata lists intact."""
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    pixel_values = torch.stack([item["pixel_values"] for item in batch])

    batch_dict = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "metadata": [item["metadata"] for item in batch]
    }

    if "decoder_input_ids" in batch[0]:
        batch_dict["decoder_input_ids"] = torch.stack([item["decoder_input_ids"] for item in batch])
    if "labels" in batch[0]:
        batch_dict["labels"] = torch.stack([item["labels"] for item in batch])

    return batch_dict


def get_dataloaders(
    train_source: Union[str, pd.DataFrame],
    val_source: Union[str, pd.DataFrame],
    test_source: Optional[Union[str, pd.DataFrame]],
    processor: BlipProcessor,
    batch_size: int = 16,
    num_workers: int = 2,
    pin_memory: bool = True
) -> Dict[str, DataLoader]:
    train_dataset = ABOVQADataset(train_source, processor)
    val_dataset = ABOVQADataset(val_source, processor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=vqa_collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=vqa_collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    loaders = {"train": train_loader, "val": val_loader}

    if test_source is not None:
        test_dataset = ABOVQADataset(test_source, processor)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=vqa_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        loaders["test"] = test_loader

    return loaders
