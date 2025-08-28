---
license: other
base_model: llava-hf/llava-1.5-7b-hf
tags:
  - llava
  - lora
  - multimodal
  - vqa
  - animals
language:
  - en
pipeline_tag: image-text-to-text
library_name: transformers
---

# 🦙🔍 LLaVA 1.5 - 7B Animal LoRA

**LLaVA 1.5 - 7B Animal LoRA** is a lightweight **LoRA adapter** fine-tuned on top of **LLaVA 1.5 - 7B** for animal-focused visual question answering (VQA), description, and simple reasoning about animals in images.

> ⚠️ This repository contains **only the LoRA adapter**. Load it on top of the base model **`llava-hf/llava-1.5-7b-hf`** (or a compatible LLaVA 1.5 7B checkpoint).  
> 📦 Model on Hugging Face: **[`gerinsp/llava-1.5-7b-animal-lora`](https://huggingface.co/gerinsp/llava-1.5-7b-animal-lora)**

---

## ✅ Highlights

- Tailored for **animal** prompts (species ID, attributes, environment cues).
- **LoRA-only**: small, quick to download; apply on top of the base LLaVA weights.
- Works with **Transformers + PEFT** or the **official LLaVA** toolkit.

---

## 🧩 Requirements

- Python **3.10+**
- A recent GPU driver + CUDA (recommended for speed)
- Recommended package versions:
  - `transformers >= 4.42`
  - `peft >= 0.11`
  - `accelerate >= 0.30`

### Installation

```bash
# Core deps
pip install -U torch transformers accelerate peft pillow requests

# Optional (reduce VRAM via 4-bit/8-bit)
pip install -U bitsandbytes

# Optional: official LLaVA toolkit/CLI
pip install -U git+https://github.com/haotian-liu/LLaVA.git
```

---

## 🔗 Load the LoRA Adapter (Transformers + PEFT)

```python
import torch
from peft import PeftModel
from transformers import AutoProcessor, LlavaForConditionalGeneration

base_model   = "llava-hf/llava-1.5-7b-hf"
adapter_path = "gerinsp/llava-1.5-7b-animal-lora"

dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# ① Load base LLaVA
model = LlavaForConditionalGeneration.from_pretrained(
    base_model,
    torch_dtype=dtype,
    device_map="auto",  # set to "cuda" if you only have one GPU
)

# ② Apply LoRA adapter
model = PeftModel.from_pretrained(model, adapter_path)

# ③ Load processor (tokenizer + vision preproc)
processor = AutoProcessor.from_pretrained(base_model)

model.eval()
print("Loaded base + LoRA adapter.")
```

> **Low VRAM tip:** use 4-bit quantization with `BitsAndBytesConfig` and pass `load_in_4bit=True` to `from_pretrained`.

---

## 🖼️ Minimal Inference (Chat Template)

```python
import requests
from PIL import Image
import torch

# Example image
url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cat.png"
image = Image.open(requests.get(url, stream=True).raw).convert("RGB")

# Compose multi-modal chat
messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What kind of animal is this? Describe key features."},
            {"type": "image"},
        ],
    }
]

# Build model inputs with the official chat template
text = processor.apply_chat_template(messages, add_generation_prompt=True)
inputs = processor(images=image, text=text, return_tensors="pt").to(model.device)

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=192,
        temperature=0.2,
        top_p=0.9,
        do_sample=True,
    )

print(processor.decode(output_ids[0], skip_special_tokens=True))
```

---

## 🖥️ Inference with LLaVA CLI (Optional)

```bash
python -m llava.serve.cli \
  --model-path llava-hf/llava-1.5-7b-hf \
  --lora-path gerinsp/llava-1.5-7b-animal-lora \
  --image-file path/to/your_image.jpg \
  --prompt "Identify the animal and describe its key features."
```

> Depending on the LLaVA version, you can also use the `liuhaotian/llava-v1.5-7b` base. Ensure your LLaVA package + base checkpoint pair is compatible.

---

## 🧪 Quick Notebook Snippet

```python
# If you are in a notebook:
from IPython.display import display
display(image)
# Then run the generation block from the "Minimal Inference" section.
```

---

## 🧰 (Optional) Merge LoRA → Full Weights

Merging creates a standalone checkpoint (no PEFT at runtime). Useful for deployment.

```python
import torch
from peft import PeftModel
from transformers import AutoProcessor, LlavaForConditionalGeneration

base_model   = "llava-hf/llava-1.5-7b-hf"
adapter_path = "gerinsp/llava-1.5-7b-animal-lora"
save_dir     = "llava-1.5-7b-animal-merged"

model = LlavaForConditionalGeneration.from_pretrained(
    base_model,
    torch_dtype=torch.float16,
    device_map="auto",
)
model = PeftModel.from_pretrained(model, adapter_path)

# Merge LoRA into the base and unload adapters
merged = model.merge_and_unload()

# Save merged model + processor
merged.save_pretrained(save_dir, safe_serialization=True)
processor = AutoProcessor.from_pretrained(base_model)
processor.save_pretrained(save_dir)

print(f"Merged model saved to: {save_dir}")
```

> To upload to the Hub, you can `huggingface-cli upload` or use `from huggingface_hub import HfApi` to push.

---

## ⚙️ VRAM & Performance Tips

- Prefer **FP16** or **4-bit** quantization for consumer GPUs.
- Reduce `max_new_tokens`, lower `image_size` (if supported), and set `temperature` low for more deterministic outputs.
- Ensure `accelerate` is configured for your GPU(s).

---

## 🚫 Limitations & Use

- Optimized for **animal imagery**; general-purpose reasoning may be weaker than the base.
- Avoid safety-critical usage. No guarantees for factual correctness.

---

## 📜 License

This adapter follows the upstream **LLaVA** license and the base model’s license.  
Please review the licenses of:
- Base model: `llava-hf/llava-1.5-7b-hf`
- This LoRA adapter: `gerinsp/llava-1.5-7b-animal-lora`

---

## 🙌 Acknowledgements

- [LLaVA](https://github.com/haotian-liu/LLaVA)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PEFT](https://github.com/huggingface/peft)

