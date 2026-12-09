"""Дообучение Qwen3.5-0.8B (LoRA) на эталонных ответах репетитора.

Один и тот же скрипт работает локально (RTX 3060) и в Kaggle (T4 x2).
Промпт берётся из app.tutor.build_messages — ровно тот же, что у сервиса.

  python -m train.sft --out out/run1                       # LoRA-адаптер + слитые веса
  python -m train.sft --out out/run1 --extra data/synth.csv  # + свои/синтетические данные

Результат: out/run1/merged — папка в формате исходной модели (те же имена тензоров),
её дальше конвертирует train/export_gguf.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")  # hub-ядра не нужны, а без сети ломают загрузку

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.tutor import build_messages, reference_json  # noqa: E402


def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            rows += [r for r in csv.DictReader(f) if r.get("ref_diagnosis")]
    return rows


def load_model(model_dir: str, dtype):
    from transformers import AutoModelForImageTextToText
    try:  # hub-ядра (пакет kernels) не нужны и ломают офлайн-запуск
        return AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, use_kernels=False)
    except TypeError:  # старые transformers не знают use_kernels/dtype
        return AutoModelForImageTextToText.from_pretrained(model_dir, torch_dtype=dtype)


def lora_targets(model) -> list[str]:
    """Все Linear-слои языковой части (без зрения и без lm_head)."""
    return [name for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear) and ".language_model.layers." in name]


def encode(tok, row: dict, max_len: int) -> dict | None:
    prompt = tok.apply_chat_template(build_messages(row), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    target = reference_json(row) + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    ids = p_ids + t_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + t_ids}


def merge_into_original(model, src_dir: Path, out_dir: Path) -> None:
    """Вливает LoRA в исходные safetensors, сохраняя имена тензоров и все остальные файлы."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, out_dir / f.name)

    deltas = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            a = mod.lora_A["default"].weight.float()
            b = mod.lora_B["default"].weight.float()
            scale = mod.scaling["default"]
            key = name.split("base_model.model.", 1)[-1] + ".weight"
            deltas[key] = (b @ a * scale).cpu()

    merged_n = 0
    for shard in sorted(src_dir.glob("*.safetensors")):
        tensors = load_file(str(shard))
        for key in list(tensors):
            if key in deltas:
                w = tensors[key]
                tensors[key] = (w.float() + deltas.pop(key)).to(w.dtype)
                merged_n += 1
        save_file(tensors, str(out_dir / shard.name), metadata={"format": "pt"})
    if deltas:
        raise RuntimeError(f"не нашёл в исходных весах {len(deltas)} ключей, напр. {next(iter(deltas))}")
    print(f"слито LoRA-матриц: {merged_n} -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "out" / "run"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (AutoTokenizer, Trainer, TrainingArguments,
                              DataCollatorForSeq2Seq)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    src = Path(snapshot_download(args.model)) if not Path(args.model).is_dir() else Path(args.model)

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16  # T4: fp32-веса + fp16 autocast
    tok = AutoTokenizer.from_pretrained(src)
    model = load_model(str(src), torch.bfloat16 if bf16 else torch.float32)
    model.config.use_cache = False

    rows = load_rows([Path(args.train), *map(Path, args.extra)])
    data = [e for r in rows if (e := encode(tok, r, args.max_len))]
    random.shuffle(data)
    print(f"примеров: {len(data)} (отброшено длинных: {len(rows) - len(data)})")
    print("пример промпта:\n" + tok.decode(data[0]["input_ids"]))

    targets = lora_targets(model)
    print(f"LoRA на {len(targets)} Linear-слоях")
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
        target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    steps = math.ceil(len(data) / (args.batch * args.accum * max(1, torch.cuda.device_count())))
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "ckpt"), num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=max(1, steps // 10),
            weight_decay=0.0, logging_steps=10, save_strategy="no", report_to=[],
            bf16=bf16, fp16=fp16, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=0, seed=args.seed, remove_unused_columns=False),
        train_dataset=data,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()

    model.save_pretrained(out / "lora")
    merge_into_original(model, src, out / "merged")
    (out / "train_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
