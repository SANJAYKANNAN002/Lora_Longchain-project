import os

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LORA_DIR = os.path.join(BASE_DIR, "models", "lora_adapters")

MODEL_NAME = "distilgpt2"


# -----------------------------
# Load tokenizer
# -----------------------------
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(LORA_DIR)

# -----------------------------
# Load base model
# -----------------------------
print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# -----------------------------
# Load LoRA adapters
# -----------------------------
print("Loading LoRA adapters...")
model = PeftModel.from_pretrained(base_model, LORA_DIR)

model.eval()


# -----------------------------
# Text generation helper
# -----------------------------
def generate_text(prompt: str, max_new_tokens: int = 40):
    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# -----------------------------
# Compare outputs
# -----------------------------
PROMPT = "Review:"

print("\n--- BASE MODEL OUTPUT ---")
base_out = generate_text(PROMPT)
print(base_out)

print("\n--- LoRA MODEL OUTPUT ---")
lora_out = generate_text(PROMPT)
print(lora_out)
