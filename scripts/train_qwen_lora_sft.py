import argparse
import inspect
import json
from pathlib import Path

import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


SYSTEM_PROMPT = "你是一个面向造船与船厂安全场景的中文问答助手，回答应准确、简洁，并优先给出安全操作建议。"


def build_training_args(args):
    params = inspect.signature(TrainingArguments.__init__).parameters
    kwargs = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "logging_steps": 10,
    }
    optional = {
        "overwrite_output_dir": True,
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": torch.cuda.is_available(),
        "bf16": False,
        "report_to": "none",
        "remove_unused_columns": False,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    for key, value in optional.items():
        if key in params:
            kwargs[key] = value
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def load_turn_examples(path: Path, tokenizer):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            messages = obj["messages"]
            system = messages[0]["content"] if messages and messages[0]["role"] == "system" else SYSTEM_PROMPT
            history = [{"role": "system", "content": system}]
            for i, message in enumerate(messages):
                if message["role"] != "user":
                    continue
                if i + 1 >= len(messages) or messages[i + 1]["role"] != "assistant":
                    continue
                answer = messages[i + 1]["content"].strip()
                prompt_messages = history + [{"role": "user", "content": message["content"].strip()}]
                prompt = tokenizer.apply_chat_template(
                    prompt_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                rows.append({"prompt": prompt, "answer": answer})
                history.extend(
                    [
                        {"role": "user", "content": message["content"].strip()},
                        {"role": "assistant", "content": answer},
                    ]
                )
    return rows


class ChatSFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.items = []
        eos = tokenizer.eos_token_id
        for row in rows:
            prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(row["answer"], add_special_tokens=False)["input_ids"]
            if eos is not None:
                answer_ids = answer_ids + [eos]

            if len(answer_ids) >= max_length:
                answer_ids = answer_ids[: max_length - 1]
            prompt_budget = max_length - len(answer_ids)
            prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []

            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            attention_mask = [1] * len(input_ids)
            if input_ids and any(x != -100 for x in labels):
                self.items.append(
                    {
                        "input_ids": torch.tensor(input_ids, dtype=torch.long),
                        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                        "labels": torch.tensor(labels, dtype=torch.long),
                    }
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class Collator:
    def __init__(self, pad_token_id):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features):
        return {
            "input_ids": pad_sequence([x["input_ids"] for x in features], batch_first=True, padding_value=self.pad_token_id),
            "attention_mask": pad_sequence([x["attention_mask"] for x in features], batch_first=True, padding_value=0),
            "labels": pad_sequence([x["labels"] for x in features], batch_first=True, padding_value=-100),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--valid-file", type=Path, default=Path("data/processed/valid.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen-shipqa-lora"))
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--device-map-auto", action="store_true")
    args = parser.parse_args()

    print(f"transformers version: {transformers.__version__}")
    print(f"torch version: {torch.__version__}, cuda_available={torch.cuda.is_available()}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if args.device_map_auto and torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_rows = load_turn_examples(args.train_file, tokenizer)
    valid_rows = load_turn_examples(args.valid_file, tokenizer)
    train_dataset = ChatSFTDataset(train_rows, tokenizer, args.max_length)
    valid_dataset = ChatSFTDataset(valid_rows, tokenizer, args.max_length)
    print(f"turn examples: train={len(train_dataset)}, validation={len(valid_dataset)}")

    trainer = Trainer(
        model=model,
        args=build_training_args(args),
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
