import os

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)

from peft import LoraConfig, get_peft_model


# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "models")
LORA_DIR = os.path.join(MODELS_DIR, "lora_adapters")

os.makedirs(LORA_DIR, exist_ok=True)


# -----------------------------
# Helpers
# -----------------------------
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -----------------------------
# Load tokenizer + model
# -----------------------------
MODEL_NAME = "distilgpt2"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

print("Before LoRA:")
print("Total params:", count_parameters(model))
print("Trainable params:", count_trainable_parameters(model))


# -----------------------------
# Configure LoRA
# -----------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

print("Applying LoRA...")
model = get_peft_model(model, lora_config)

print("After LoRA:")
print("Total params:", count_parameters(model))
print("Trainable params:", count_trainable_parameters(model))


# -----------------------------
# Tiny training dataset
# -----------------------------
data = {
    "text": [
        "Review: This product is amazing and works perfectly.",
        "Review: I hated this item and will never buy it again.",
        "Review: The quality is decent for the price.",
        "Review: Absolutely terrible experience.",
        "Review: I am very happy with this purchase.",
    ]
}

dataset = Dataset.from_dict(data)


def tokenize_function(examples):
    tokens = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=64,
    )

    # For causal LM training: labels = input_ids
    tokens["labels"] = tokens["input_ids"].copy()

    return tokens


tokenized_dataset = dataset.map(tokenize_function, batched=True)
tokenized_dataset.set_format(type="torch")


# -----------------------------
# Training config
# -----------------------------
training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "training_runs"),
    per_device_train_batch_size=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=1,
    save_steps=10,
    report_to="none",
)


# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

print("Starting training...")
trainer.train()


# -----------------------------
# Save adapters
# -----------------------------
print(f"Saving LoRA adapters to: {LORA_DIR}")
model.save_pretrained(LORA_DIR)
tokenizer.save_pretrained(LORA_DIR)

print("✅ Training complete and adapters saved.")
