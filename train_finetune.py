import math
import os
from itertools import chain
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

MODEL_NAME = "ai-forever/rugpt3small_based_on_gpt2"
DATA_FILE = "data/dataset.txt"
OUTPUT_DIR = "outputs/tolstoy-rugpt"
ROOT_DIR = Path(__file__).resolve().parent
HF_CACHE_DIR = ROOT_DIR / ".cache" / "huggingface"
HF_DATASETS_CACHE_DIR = HF_CACHE_DIR / "datasets"
HF_MODELS_CACHE_DIR = HF_CACHE_DIR / "hub"

BLOCK_SIZE = 256
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
SAVE_STEPS = 500
LOGGING_STEPS = 50
SEED = 42

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

set_seed(SEED)
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
HF_DATASETS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
HF_MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if not Path(DATA_FILE).exists():
    raise FileNotFoundError(f"Не найден файл датасета: {DATA_FILE}")

def load_pretrained(loader_cls, pretrained_name: str, **kwargs):
    try:
        return loader_cls.from_pretrained(
            pretrained_name,
            local_files_only=True,
            **kwargs,
        )
    except OSError:
        print("Local cache was not found. Trying to download from Hugging Face Hub...")
        try:
            return loader_cls.from_pretrained(
                pretrained_name,
                cache_dir=str(HF_MODELS_CACHE_DIR),
                **kwargs,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Не удалось загрузить {pretrained_name}. "
                "Либо подключите интернет, либо сначала скачайте модель в локальный кэш."
            ) from exc

print("Loading tokenizer and model...")
tokenizer = load_pretrained(AutoTokenizer, MODEL_NAME, use_fast=True)
model = load_pretrained(AutoModelForCausalLM, MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if model.config.pad_token_id is None:
    model.config.pad_token_id = tokenizer.eos_token_id

print("Loading dataset...")
dataset = load_dataset(
    "text",
    data_files={"train": DATA_FILE},
    cache_dir=str(HF_DATASETS_CACHE_DIR),
)

def tokenize_function(examples):
    return tokenizer(examples["text"])

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    desc="Tokenizing",
)

def group_texts(examples):
    concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
    total_length = len(concatenated_examples["input_ids"])
    total_length = (total_length // BLOCK_SIZE) * BLOCK_SIZE

    result = {
        k: [t[i:i + BLOCK_SIZE] for i in range(0, total_length, BLOCK_SIZE)]
        for k, t in concatenated_examples.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result

lm_dataset = tokenized_dataset.map(
    group_texts,
    batched=True,
    desc=f"Grouping into chunks of {BLOCK_SIZE}",
)

if len(lm_dataset["train"]) == 0:
    raise ValueError(
        "После токенизации датасет оказался пустым. "
        "Проверьте DATA_FILE или уменьшите BLOCK_SIZE."
    )

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

fp16 = torch.cuda.is_available()
optim = "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    warmup_steps=100,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    save_steps=SAVE_STEPS,
    save_total_limit=2,
    logging_steps=LOGGING_STEPS,
    prediction_loss_only=True,
    report_to="none",
    fp16=fp16,
    optim=optim,
    dataloader_pin_memory=torch.cuda.is_available(),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_dataset["train"],
    processing_class=tokenizer,
    data_collator=data_collator,
)

print("Start training...")
train_result = trainer.train()

print("Saving model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

metrics = train_result.metrics
print("\nTraining finished.")
for k, v in metrics.items():
    print(f"{k}: {v}")

if "train_loss" in metrics:
    try:
        ppl = math.exp(metrics["train_loss"])
        print(f"Approx. train perplexity: {ppl:.2f}")
    except OverflowError:
        pass
