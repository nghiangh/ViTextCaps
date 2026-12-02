"""Train and evaluate SaL-Captioner on ViTextCaps."""

import argparse
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration, get_linear_schedule_with_warmup
from transformers.optimization import Adafactor

from butd.data import load_splits, normalize
from butd.metrics import cider_score, evaluate, metric_class
from butd.sal_captioner import SaLCaptioner
from butd.sal_data import SaLBatch, SaLImages


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def make_loader(references, args, tokenizer, settings, device, training=False):
    dataset = SaLImages(references, args.feature_dir, args.ocr_dir, settings["max_objects"],
                        settings["max_ocr_regions"], training=training)
    collate = SaLBatch(tokenizer, settings["max_ocr_tokens"], settings["max_caption_tokens"])
    return DataLoader(dataset, batch_size=args.batch_size if training else args.eval_batch_size,
                      shuffle=training, num_workers=args.workers, collate_fn=collate,
                      pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)


def to_device(visual, device):
    return {name: tensor.to(device, non_blocking=True) for name, tensor in visual.items()}


@torch.inference_mode()
def predict(model, tokenizer, batches, beam_size, max_tokens, device, bf16):
    model.eval()
    predictions = {}
    for image_ids, visual in batches:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            ids = model.generate(to_device(visual, device), beam_size, max_tokens)
        captions = tokenizer.batch_decode(ids, skip_special_tokens=True)
        predictions.update({image_id: [normalize(caption)] for image_id, caption in zip(image_ids, captions)})
    return predictions


def train(args, splits, device, bf16):
    torch.manual_seed(args.seed)
    # ViT5 ships a BPE tokenizer.json. Load it directly to preserve its original token IDs.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model)
    backbone = T5ForConditionalGeneration.from_pretrained(args.model)
    model = SaLCaptioner(backbone).to(device)
    settings = {name: getattr(args, name) for name in
                ("max_objects", "max_ocr_regions", "max_ocr_tokens", "max_caption_tokens")}
    training = make_loader(splits["train"], args, tokenizer, settings, device, training=True)
    dev = make_loader(splits["dev"], args, tokenizer, settings, device)
    if args.optimizer == "adafactor":
        optimizer = Adafactor(model.parameters(), lr=args.learning_rate, weight_decay=0.01,
                              relative_step=False, scale_parameter=False)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(training) * args.epochs
    schedule = get_linear_schedule_with_warmup(optimizer, round(0.05 * total_steps), total_steps)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(args.output / "train_config.json", config | {"device": str(device), "bf16": bf16})
    print(f"Fine-tuning SaL-Captioner from {args.model} on {device}", flush=True)
    best, best_epoch, history = -math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, examples = 0.0, 0
        for step, (_, visual, image_index, labels) in enumerate(training, start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = model.loss(to_device(visual, device), image_index.to(device, non_blocking=True),
                                  labels.to(device, non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(labels)
            examples += len(labels)
            if step % 100 == 0 or step == len(training):
                print(f"Epoch {epoch}, batch {step}/{len(training)}, loss {total / examples:.4f}", flush=True)

        captions = predict(model, tokenizer, dev, args.beam_size, args.max_new_tokens, device, bf16)
        score = cider_score(args.metrics_package, splits["dev"], captions)
        result = {"epoch": epoch, "train_loss": total / examples, "dev_CIDEr": score}
        history.append(result)
        print(result, flush=True)
        if score > best:
            best, best_epoch = score, epoch
            checkpoint = Path(mkdtemp(prefix=f"epoch-{epoch:03d}-", dir=args.output))
            tokenizer.save_pretrained(checkpoint)
            torch.save({
                "architecture": "sal-captioner", "model": model.state_dict(),
                "backbone": backbone.config.to_dict(), "settings": settings,
                "epoch": epoch, "beam_size": args.beam_size, "max_new_tokens": args.max_new_tokens,
            }, checkpoint / "model.pt")
            write_json(args.output / "best.json", result | {"checkpoint": checkpoint.name})
        write_json(args.output / "history.json", history)
        if epoch - best_epoch >= args.patience:
            break


def evaluate_checkpoint(args, references, device, bf16):
    checkpoint = args.checkpoint
    if checkpoint is None:
        best = json.loads((args.output / "best.json").read_text(encoding="utf-8"))
        checkpoint = args.output / best["checkpoint"]
    saved = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    if saved.get("architecture") != "sal-captioner":
        raise ValueError(f"Expected a SaL-Captioner checkpoint in {checkpoint}")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
    backbone = T5ForConditionalGeneration(T5Config.from_dict(saved["backbone"]))
    model = SaLCaptioner(backbone)
    model.load_state_dict(saved["model"])
    model.to(device=device, dtype=torch.bfloat16 if bf16 else torch.float32)
    beam_size = args.beam_size or saved["beam_size"]
    max_tokens = args.max_new_tokens or saved["max_new_tokens"]
    batches = make_loader(references, args, tokenizer, saved["settings"], device)
    captions = predict(model, tokenizer, batches, beam_size, max_tokens, device, bf16)
    write_json(args.output / f"{args.split}_predictions.json",
               [{"image_id": image, "caption": words[0]} for image, words in captions.items()])
    report = {
        "architecture": "sal-captioner", "split": args.split, "images": len(captions),
        "checkpoint": str(checkpoint), "epoch": saved["epoch"], "beam_size": beam_size,
        "max_new_tokens": max_tokens,
        "scores": evaluate(args.metrics_package, references, captions, args.meteor_jar),
    }
    write_json(args.output / f"{args.split}_metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data-dir", type=Path, default=Path("dataset"))
    shared.add_argument("--feature-dir", type=Path, help="Defaults to DATA_DIR/vinvl")
    shared.add_argument("--ocr-dir", type=Path, help="Defaults to DATA_DIR/swintextspotter")
    shared.add_argument("--output", type=Path, default=Path("runs/sal_captioner"))
    shared.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    shared.add_argument("--workers", type=int, default=2)
    shared.add_argument("--eval-batch-size", type=positive_int, default=8)
    shared.add_argument("--metrics-package", default="pycocoevalcap")
    shared.add_argument("--beam-size", type=positive_int)
    shared.add_argument("--max-new-tokens", type=positive_int)

    training = commands.add_parser("train", parents=[shared])
    training.add_argument("--model", default="VietAI/vit5-base", help="ViT5 model ID or local backbone")
    training.add_argument("--epochs", type=positive_int, default=10)
    training.add_argument("--patience", type=positive_int, default=5)
    training.add_argument("--batch-size", type=positive_int, default=4, help="Images per batch")
    training.add_argument("--learning-rate", type=float, default=5e-5)
    training.add_argument("--optimizer", choices=("adamw", "adafactor"), default="adamw",
                          help="Adafactor uses less GPU memory")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--max-objects", type=positive_int, default=50)
    training.add_argument("--max-ocr-regions", type=positive_int, default=50)
    training.add_argument("--max-ocr-tokens", type=positive_int, default=160)
    training.add_argument("--max-caption-tokens", type=positive_int, default=64)

    testing = commands.add_parser("evaluate", parents=[shared])
    testing.add_argument("--checkpoint", type=Path, help="Checkpoint directory, defaults to OUTPUT/best.json")
    testing.add_argument("--split", choices=("dev", "test"), default="test")
    testing.add_argument("--meteor-jar", type=Path)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.command == "train":
        if args.max_ocr_tokens < 2 or not 0 < args.learning_rate < math.inf:
            parser.error("Training requires at least two OCR tokens and a finite positive learning rate")
        args.beam_size = args.beam_size or 3
        args.max_new_tokens = args.max_new_tokens or 48
    return args


def main():
    args = parse_args()
    available = torch.cuda.is_available()
    device = torch.device(("cuda" if available else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not available:
        raise SystemExit("CUDA was requested, but PyTorch cannot access a GPU")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    args.feature_dir = args.feature_dir or args.data_dir / "vinvl"
    args.ocr_dir = args.ocr_dir or args.data_dir / "swintextspotter"
    for directory in (args.feature_dir, args.ocr_dir):
        if not directory.is_dir():
            raise SystemExit(f"Missing feature directory {directory}")
    metric_class(args.metrics_package, "cider", "Cider")
    splits, stats = load_splits(args.data_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "dataset.json", stats)
    if args.command == "train":
        train(args, splits, device, bf16)
    else:
        evaluate_checkpoint(args, splits[args.split], device, bf16)


if __name__ == "__main__":
    main()
