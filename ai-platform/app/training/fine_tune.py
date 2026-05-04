"""Fine-tuning pipeline — create your own mini AI model.

This module provides tools to fine-tune a small language model on your own data
using HuggingFace Transformers + PEFT (LoRA) for efficient training.

Workflow:
  1. Prepare training data (question-answer pairs from your knowledge base)
  2. Load a small base model (e.g., TinyLlama, Phi-3-mini, Qwen2-0.5B)
  3. Apply LoRA adapters for parameter-efficient fine-tuning
  4. Train on your data
  5. Export the model for use with Ollama or HuggingFace
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default small models suitable for fine-tuning on consumer hardware
RECOMMENDED_BASE_MODELS = {
    "tiny": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "small": "microsoft/phi-2",
    "medium": "Qwen/Qwen2-1.5B-Instruct",
    "capable": "microsoft/Phi-3-mini-4k-instruct",
}


def prepare_training_data(
    qa_pairs: list[dict[str, str]],
    output_path: str = "training_data.jsonl",
    system_prompt: str = "You are a helpful AI assistant.",
) -> str:
    """Convert question-answer pairs into training format (ChatML).

    Args:
        qa_pairs: List of dicts with 'question' and 'answer' keys.
        output_path: Where to save the JSONL file.
        system_prompt: System prompt to prepend to each example.

    Returns:
        Path to the saved training file.
    """
    path = Path(output_path)
    with path.open("w") as f:
        for pair in qa_pairs:
            example = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": pair["question"]},
                    {"role": "assistant", "content": pair["answer"]},
                ]
            }
            f.write(json.dumps(example) + "\n")

    logger.info("Prepared %d training examples → %s", len(qa_pairs), path)
    return str(path)


def fine_tune_model(
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    training_file: str = "training_data.jsonl",
    output_dir: str = "models/my-mini-model",
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_length: int = 2048,
    use_4bit: bool = True,
) -> dict[str, Any]:
    """Fine-tune a model using LoRA (Low-Rank Adaptation).

    This uses parameter-efficient fine-tuning so you can train on a single GPU
    or even CPU (slowly). The result is a small adapter that sits on top of the
    base model.

    Args:
        base_model: HuggingFace model ID or path.
        training_file: Path to JSONL training data.
        output_dir: Where to save the fine-tuned model.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate.
        lora_r: LoRA rank (lower = smaller adapter, higher = more capacity).
        lora_alpha: LoRA alpha scaling factor.
        lora_dropout: Dropout for LoRA layers.
        max_seq_length: Maximum sequence length.
        use_4bit: Use 4-bit quantization (saves memory).

    Returns:
        Training summary dict.
    """
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer
    except ImportError as e:
        return {
            "status": "error",
            "message": (
                f"Missing dependency: {e}. "
                "Install with: pip install peft trl bitsandbytes accelerate"
            ),
        }

    logger.info("Starting fine-tuning: base=%s, data=%s", base_model, training_file)

    # 1. Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. Quantization config (4-bit for memory efficiency)
    bnb_config = None
    if use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    # 3. Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    if use_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    # 4. LoRA config
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    # 5. Load training data
    dataset = load_dataset("json", data_files=training_file, split="train")

    # 6. Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        report_to="none",
        optim="adamw_torch",
    )

    # 7. Create trainer
    def formatting_func(example):
        messages = example["messages"]
        text = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                text += f"<|system|>\n{content}</s>\n"
            elif role == "user":
                text += f"<|user|>\n{content}</s>\n"
            elif role == "assistant":
                text += f"<|assistant|>\n{content}</s>\n"
        return text

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        max_seq_length=max_seq_length,
        tokenizer=tokenizer,
        args=training_args,
        formatting_func=formatting_func,
    )

    # 8. Train
    train_result = trainer.train()

    # 9. Save
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info("Fine-tuning complete! Model saved to %s", output_dir)

    return {
        "status": "success",
        "base_model": base_model,
        "output_dir": output_dir,
        "epochs": epochs,
        "train_loss": train_result.training_loss,
        "train_runtime": train_result.metrics.get("train_runtime"),
        "samples_per_second": train_result.metrics.get("train_samples_per_second"),
    }


def export_to_ollama(
    model_dir: str = "models/my-mini-model",
    model_name: str = "my-mini-model",
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
) -> dict[str, Any]:
    """Create an Ollama Modelfile to use your fine-tuned model with Ollama.

    After running this, you can:
      ollama create my-mini-model -f models/my-mini-model/Modelfile

    Args:
        model_dir: Directory containing the fine-tuned model.
        model_name: Name for the Ollama model.
        base_model: The base model used for fine-tuning.

    Returns:
        Dict with the Modelfile path and instructions.
    """
    modelfile_content = f"""\
# Modelfile for {model_name}
# Based on: {base_model}
# Fine-tuned with custom data

FROM {model_dir}

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_ctx 2048

TEMPLATE \"\"\"<|system|>
{{{{ .System }}}}</s>
<|user|>
{{{{ .Prompt }}}}</s>
<|assistant|>
\"\"\"

SYSTEM \"\"\"You are a helpful AI assistant fine-tuned on custom knowledge.\"\"\"
"""

    modelfile_path = Path(model_dir) / "Modelfile"
    modelfile_path.parent.mkdir(parents=True, exist_ok=True)
    modelfile_path.write_text(modelfile_content)

    return {
        "modelfile_path": str(modelfile_path),
        "model_name": model_name,
        "instructions": [
            f"1. cd {model_dir}",
            f"2. ollama create {model_name} -f Modelfile",
            f"3. ollama run {model_name}",
        ],
    }


def generate_training_data_from_docs(
    db_session,
    num_pairs: int = 100,
) -> list[dict[str, str]]:
    """Auto-generate Q&A training pairs from ingested documents using the LLM.

    This uses the existing Ollama model to generate question-answer pairs
    from your document chunks — a form of synthetic data generation.
    """
    from app.db.models import DocumentChunk
    from app.llm.ollama_llm import get_chat_llm

    llm = get_chat_llm(temperature=0.7)
    chunks = db_session.query(DocumentChunk).limit(num_pairs * 2).all()

    qa_pairs: list[dict[str, str]] = []
    for chunk in chunks:
        if len(chunk.content.strip()) < 50:
            continue

        prompt = (
            f"Based on the following text, generate one question and its answer.\n\n"
            f"Text: {chunk.content[:1500]}\n\n"
            f"Respond in this exact JSON format:\n"
            f'{{"question": "...", "answer": "..."}}'
        )

        try:
            response = llm.invoke(prompt)
            data = json.loads(response.content)
            if "question" in data and "answer" in data:
                qa_pairs.append(data)
        except Exception:
            continue

        if len(qa_pairs) >= num_pairs:
            break

    logger.info("Generated %d Q&A training pairs from documents", len(qa_pairs))
    return qa_pairs
