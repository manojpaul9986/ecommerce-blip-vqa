# 🛍️ Multimodal Visual Question Answering (VQA) for E-Commerce Catalog Intelligence

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace Model](<https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub-yellow>)](https://huggingface.co/manojpaul9986/blip-ecommerce-vqa-lora)
[![PEFT LoRA](https://img.shields.io/badge/PEFT-LoRA-green.svg)](https://github.com/huggingface/peft)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-orange.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An end-to-end multimodal Visual Question Answering (VQA) system built on **Salesforce's BLIP** architecture and fine-tuned using **Parameter-Efficient Dual Vision+Text LoRA** on 8,000 real-world e-commerce products from the **Amazon Berkeley Objects (ABO)** dataset.

The system automates e-commerce catalog curation by extracting structured attribute metadata—**Product Type, Color, Material, and Brand**—directly from raw product photographs with calibrated confidence probabilities and sub-50ms inference latency.

---

## 🚀 Key Features

- **⚡ 1-Click Catalog Auto-Tagger:** Upload an uncurated product photo to automatically generate a structured, schema-compliant JSON catalog payload (`product_type`, `color`, `material`, `brand`).
- **🔬 Scientific Ablation Study:** Rigorous benchmark comparing **Text-Only LoRA (ViT Frozen)** against **Dual Vision+Text LoRA (ViT Adapted)**, proving a **+15.7% gain** on material recognition.
- **📊 Dual-Metric Evaluation:** Combines strict **Exact Match (EM %)** with **Sentence-BERT Semantic Cosine Similarity (%)** to fairly score open-vocabulary synonyms (*plastic* vs. *polycarbonate*, *leather* vs. *faux leather*).
- **🎲 Calibrated Uncertainty Estimation:** Top-3 Beam Search prediction breakdown with normalized softmax confidence probabilities to detect unbranded items and mitigate hallucinations.
- **⚡ Zero-Latency Inference:** Fully exportable via LoRA weight merging (`model.merge_and_unload()`) for high-throughput deployment.

---

## 📊 Dual-Metric Benchmark & Ablation Study Results

Evaluated on a held-out test split of **2,261 multimodal question-answer pairs** across unseen Amazon products (stratified 80/10/10 by `product_id` to prevent data leakage):

| Attribute                  |  Test Samples  | Base BLIP (Pretrained) | Exp 1: Text LoRA | Exp 2: Dual LoRA (Best) | Real Net Gain ($\Delta$ vs Base) | Base Semantic % | Exp 2 Semantic % | Semantic Gain ($\Delta$) |                  |                  |                      |
| :------------------------- | :-------------: | :--------------------: | :--------------: | :---------------------: | :--------------------------------------------------------------------------------------------------: | :--------------: | :--------------: | :-------------------: |
| **`BRAND`**        |       643       |          0.0%          |      75.6%      |     **77.6%**     |                                         **`+77.6%`**                                         |      29.2%      | **85.3%** | **`+56.1%`** |
| **`COLOR`**        |       554       |          7.9%          |      52.3%      |     **62.5%**     |                                         **`+54.6%`**                                         |      43.8%      | **82.6%** | **`+38.8%`** |
| **`MATERIAL`**     |       267       |         25.8%         |      44.6%      |     **60.3%**     |                                         **`+34.5%`**                                         |      62.5%      | **80.7%** | **`+18.2%`** |
| **`PRODUCT_TYPE`** |       797       |          5.3%          |      71.6%      |     **72.0%**     |                                         **`+66.7%`**                                         |      52.8%      | **82.3%** | **`+29.5%`** |
| **OVERALL**          | **2,261** |    **6.86%**    | **64.84%** |    **69.88%**    |                                    **`+63.02% (10.2×)`**                                    | **45.02%** | **83.04%** | **`+38.02%`** |

> **Key Findings:**
>
> 1. **Foundation Model Domain Gap:** The off-the-shelf foundation model (`Salesforce/blip-vqa-base`) achieves only **6.86% Exact Match** and completely fails on commercial brand names (**0.0%**), proving that generic vision-language models lack domain-specific e-commerce catalog grounding.
> 2. **Fine-Tuning Impact:** Parameter-efficient LoRA unlocks a **+63.02% absolute gain** (over **10× improvement** in Exact Match) and elevates semantic understanding to **83.04%**.
> 3. **Dual Vision+Text Adaptation:** Adapting the Vision Transformer (ViT) backbone in addition to the text decoder yields an extra **+15.7% boost in Material** and **+10.1% in Color**, confirming that fine-grained textures and specular finishes benefit from visual domain adaptation.

---

## 🖥️ Interactive Demo Preview

The project includes an interactive **Gradio Visual Intelligence Studio**:

1. **1-Click Catalog Auto-Tagger:** Automatically queries 4 canonical attribute prompts and formats the output into a structured database-ready table and JSON.
2. **Custom VQA & Top-3 Confidence:** Allows users to ask arbitrary open-ended visual questions and inspect top-3 beam predictions with calibrated confidence scores.

```json
{
  "product_type": "Container",
  "color": "Black",
  "material": "Plastic",
  "brand": "Amazonbasics"
}
```

---

## 🏗️ System Architecture

```
                                  ┌────────────────────────────────────────────────────────┐
                                  │                  BLIP VQA ARCHITECTURE                 │
                                  └────────────────────────────────────────────────────────┘

 [ Product Image (384x384) ] ──► [ ViT-B/16 Encoder ] ──────┐
                                   (LoRA on qkv, proj)      │
                                                            ▼ (Keys, Values)
 [ Attribute Question ]      ──► [ Text Self-Attention ] ──► [ Cross-Attention ] ──► [ Autoregressive Decoder ] ──► "Plastic"
                                                               (LoRA on q,v,k,dense)
```

### LoRA Hyperparameters:

- **Base Model:** `Salesforce/blip-vqa-base` (~385M parameters)
- **Rank ($r$):** `16`
- **Alpha ($\alpha$):** `32` ($\frac{\alpha}{r} = 2.0$)
- **LoRA Dropout ($p$):** `0.05`
- **Trainable Parameters:** **~2.8%** of total model weights (~5.2M parameters)
- **Precision:** Mixed Precision (`torch.cuda.amp.autocast` FP16)
- **Optimizer:** `AdamW` ($\text{lr} = 5 \times 10^{-5}$, weight decay $0.01$) with Cosine Annealing (10% warmup)

---

## 📁 Repository Structure

```
├── kaggle_vqa_finetune.ipynb    # Complete end-to-end self-contained Kaggle/Colab notebook
├── requirements.txt             # Project dependencies
├── results.txt                  # Final ablation study benchmark metrics
├── src/
│   ├── __init__.py
│   ├── dataset.py               # PyTorch Dataset, tokenization & image transform collator
│   ├── evaluate.py              # Exact Match & Sentence-BERT evaluation pipeline
│   ├── generate_qa_dataset.py   # ABO JSON metadata parser & leakage-free product splitter
│   ├── inference_demo.py        # Gradio Web UI with 1-Click Auto-Tagger
│   ├── model.py                 # BLIP architecture & PEFT LoRA configuration builder
│   └── train.py                 # Multi-epoch training loop with FP16 AMP & GradScaler
└── README.md
```

---

## 🛠️ Installation & Setup

### 1. Clone Repository

```bash
git clone https://github.com/manojpaul9986/ecommerce-blip-vqa.git
cd ecommerce-blip-vqa
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ⚡ Quickstart & Usage

### 1. Generate Dataset from ABO Metadata

```bash
python -m src.generate_qa_dataset \
    --metadata_dir ./abo_data/listings \
    --image_root ./abo_data/images \
    --output_dir ./data \
    --seed 42
```

### 2. Train LoRA Adapter

```bash
python -m src.train \
    --train_file ./data/train.jsonl \
    --val_file ./data/val.jsonl \
    --output_dir ./checkpoints/best_lora_vision_text \
    --adapt_vision \
    --epochs 5 \
    --batch_size 16 \
    --lr 5e-5
```

### 3. Run Benchmark Evaluation

```bash
python -m src.evaluate \
    --test_file ./data/test.jsonl \
    --lora_path ./checkpoints/best_lora_vision_text \
    --compare_base \
    --output_dir ./eval_results
```

### 4. Launch Interactive Gradio Studio

```bash
python -m src.inference_demo \
    --lora_path ./checkpoints/best_lora_vision_text
```

---

## 📦 Using with Hugging Face Hub

The fine-tuned Dual Vision+Text LoRA adapter is publicly available on Hugging Face:
👉 **[manojpaul9986/blip-ecommerce-vqa-lora](https://huggingface.co/manojpaul9986/blip-ecommerce-vqa-lora)**

You can load and run it directly with:

```python
from transformers import BlipForQuestionAnswering, BlipProcessor
from peft import PeftModel
from PIL import Image

# 1. Load Base BLIP + Trained LoRA Adapter
base_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
model = PeftModel.from_pretrained(base_model, "manojpaul9986/blip-ecommerce-vqa-lora")
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
model.eval()

# 2. Run Inference
image = Image.open("product_sample.jpg").convert("RGB")
question = "What material is this product made of?"
inputs = processor(images=image, text=question, return_tensors="pt")

out = model.generate(**inputs, max_new_tokens=16)
print("Answer:", processor.decode(out[0], skip_special_tokens=True).strip().title())
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
