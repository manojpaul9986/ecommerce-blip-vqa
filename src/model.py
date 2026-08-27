"""
Model loading and LoRA (PEFT) configuration for Salesforce/blip-vqa-base.
"""

from typing import Tuple, Optional
import torch
from transformers import BlipForQuestionAnswering, BlipProcessor
from peft import LoraConfig, get_peft_model, PeftModel


def get_vqa_model_and_processor(
    model_name: str = "Salesforce/blip-vqa-base",
    use_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    freeze_vision: bool = True,
    lora_weights_path: Optional[str] = None
) -> Tuple[torch.nn.Module, BlipProcessor]:
    """
    Load Salesforce/blip-vqa-base, freeze the vision backbone, and apply LoRA.

    Args:
        model_name: HuggingFace model repo ID.
        use_lora: Whether to wrap model in LoRA adapter.
        lora_r: LoRA rank dimension.
        lora_alpha: LoRA scaling coefficient.
        lora_dropout: Dropout probability for LoRA layers.
        freeze_vision: Whether to freeze ViT vision_model weights.
        lora_weights_path: Path to existing saved LoRA adapter checkpoint to resume/load.

    Returns:
        (model, processor) tuple.
    """
    print(f"Loading base processor & model: {model_name}...")
    processor = BlipProcessor.from_pretrained(model_name)
    base_model = BlipForQuestionAnswering.from_pretrained(model_name)

    # 1. Freeze Vision Backbone
    if freeze_vision:
        print("Freezing ViT vision backbone...")
        for param in base_model.vision_model.parameters():
            param.requires_grad = False

    # 2. Attach or Load LoRA
    if lora_weights_path:
        print(f"Loading pretrained LoRA adapter from: {lora_weights_path}")
        model = PeftModel.from_pretrained(base_model, lora_weights_path)
    elif use_lora:
        print(f"Configuring LoRA (r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout})...")
        # Target attention linear layers in text encoder / decoder
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["query", "value", "key", "dense"],
            lora_dropout=lora_dropout,
            bias="none"
        )
        model = get_peft_model(base_model, lora_config)
    else:
        model = base_model

    # Print summary of trainable parameters
    print_trainable_parameters(model)
    return model, processor


def print_trainable_parameters(model: torch.nn.Module) -> None:
    """Print count and percentage of trainable parameters."""
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    pct = 100 * trainable_params / all_params if all_params > 0 else 0
    print(
        f"Trainable params: {trainable_params:,} || "
        f"All params: {all_params:,} || "
        f"Trainable %: {pct:.3f}%"
    )


def merge_lora_and_save(
    base_model_name: str,
    lora_path: str,
    output_merged_path: str
) -> None:
    """
    Merge LoRA adapter weights back into base model and save as standalone model.
    """
    print(f"Loading base model {base_model_name} and LoRA from {lora_path}...")
    base_model = BlipForQuestionAnswering.from_pretrained(base_model_name)
    processor = BlipProcessor.from_pretrained(base_model_name)
    peft_model = PeftModel.from_pretrained(base_model, lora_path)

    print("Merging LoRA adapter into base model weights...")
    merged_model = peft_model.merge_and_unload()

    print(f"Saving merged model to {output_merged_path}...")
    merged_model.save_pretrained(output_merged_path)
    processor.save_pretrained(output_merged_path)
    print("Merged model successfully saved.")
