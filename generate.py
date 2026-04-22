import math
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

BLOCK_SIZE = 128
NUM_EPOCHS = 1
LEARNING_RATE = 2e-5
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 4
SAVE_STEPS = 1000
LOGGING_STEPS = 20
SEED = 42

set_seed(SEED)
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if not Path(DATA_FILE).exists():
    raise FileNotFoundError(f"Не найден файл датасета: {DATA_FILE}")

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if model.config.pad_token_id is None:
    model.config.pad_token_id = tokenizer.eos_token_id

print("Loading dataset...")
dataset = load_dataset("text", data_files={"train": DATA_FILE})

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

# Для causal language modeling нужен mlm=False.
# В этом режиме labels берутся из input_ids.
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

fp16 = torch.cuda.is_available()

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
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_dataset["train"],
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