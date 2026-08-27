"""
Interactive Gradio Demo and Single-Sample Inference for BLIP VQA with LoRA.
"""

import argparse
from PIL import Image
import torch
from transformers import BlipForQuestionAnswering, BlipProcessor
from peft import PeftModel
import gradio as gr


def load_inference_pipeline(
    base_model_name: str = "Salesforce/blip-vqa-base",
    lora_path: str = None
):
    """Load processor and fine-tuned model for inference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading inference pipeline on {device}...")

    processor = BlipProcessor.from_pretrained(base_model_name)
    base_model = BlipForQuestionAnswering.from_pretrained(base_model_name)

    if lora_path:
        print(f"Loading LoRA adapter from {lora_path}...")
        model = PeftModel.from_pretrained(base_model, lora_path)
    else:
        model = base_model

    model.to(device)
    model.eval()
    return model, processor, device


def predict_vqa(
    image: Image.Image,
    question: str,
    model: torch.nn.Module,
    processor: BlipProcessor,
    device: torch.device,
    max_new_tokens: int = 16,
    num_beams: int = 3
) -> str:
    """Run VQA prediction for an image and question pair."""
    if image is None or not question.strip():
        return "Please provide both an image and a question."

    # Process input
    inputs = processor(images=image.convert("RGB"), text=question.strip(), return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            early_stopping=True
        )
        answer = processor.decode(generated_ids[0], skip_special_tokens=True)

    return answer.strip()


def launch_gradio_app(
    lora_path: str,
    base_model_name: str = "Salesforce/blip-vqa-base",
    share: bool = True,
    port: int = 7860
):
    """Launch interactive Gradio Web UI."""
    model, processor, device = load_inference_pipeline(base_model_name, lora_path)

    def gradio_predict(img, q):
        return predict_vqa(img, q, model, processor, device)

    custom_css = """
    .gradio-container { font-family: 'Inter', sans-serif; max-width: 900px; margin: auto; }
    .header-text { text-align: center; margin-bottom: 20px; }
    """

    with gr.Blocks(title="E-Commerce BLIP VQA Assistant") as demo:
        gr.Markdown(
            "# 🛍️ E-Commerce Product VQA (BLIP + LoRA)\n"
            "Ask questions about product attributes such as **Color**, **Material**, **Product Type**, or **Brand**.",
            elem_classes=["header-text"]
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Product Image")
                question_input = gr.Textbox(
                    placeholder="e.g. What color is this product? / What is this made of?",
                    label="Question"
                )
                
                gr.Markdown("#### Quick Question Prompts:")
                with gr.Row():
                    btn_color = gr.Button("Color", size="sm")
                    btn_mat = gr.Button("Material", size="sm")
                    btn_type = gr.Button("Product Type", size="sm")
                    btn_brand = gr.Button("Brand", size="sm")

                btn_color.click(lambda: "What color is this product?", None, question_input)
                btn_mat.click(lambda: "What material is this product made of?", None, question_input)
                btn_type.click(lambda: "What type of product is this?", None, question_input)
                btn_brand.click(lambda: "What brand is this product?", None, question_input)

                submit_btn = gr.Button("Get Answer", variant="primary", size="lg")

            with gr.Column(scale=1):
                answer_output = gr.Textbox(label="Predicted Answer", lines=2)

        submit_btn.click(
            fn=gradio_predict,
            inputs=[image_input, question_input],
            outputs=answer_output
        )

    print(f"Launching Gradio interface (share={share})...")
    demo.launch(share=share, server_port=port)


def main():
    parser = argparse.ArgumentParser(description="Run BLIP VQA Inference or Gradio Demo")
    parser.add_argument("--lora_path", type=str, default=None, help="Path to trained LoRA adapter")
    parser.add_argument("--base_model", type=str, default="Salesforce/blip-vqa-base")
    parser.add_argument("--share", action="store_true", default=True, help="Enable public share link in Gradio")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    launch_gradio_app(args.lora_path, args.base_model, share=args.share, port=args.port)


if __name__ == "__main__":
    main()
