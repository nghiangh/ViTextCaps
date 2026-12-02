"""Fine-tune Microsoft GIT on the ViTextCaps images and captions."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import torch
from PIL import Image, ImageOps
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, GitForCausalLM, get_linear_schedule_with_warmup

from butd.data import load_splits, normalize
from butd.metrics import cider_score, evaluate, metric_class


DEFAULT_MODEL = "microsoft/git-base-textcaps"
VIETNAMESE_LETTERS = (
    "abcdefghijklmnopqrstuvwxyz"
    "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
    "ùúụủũưừứựửữỳýỵỷỹđ"
)


def extend_tokenizer(tokenizer, references, min_count):
    """Keep the pretrained IDs and teach WordPiece to preserve Vietnamese accents."""
    backend = tokenizer.backend_tokenizer
    backend_config = json.loads(backend.to_str())
    normalizer = backend_config["normalizer"]
    model = backend_config["model"]
    if normalizer["type"] != "BertNormalizer" or model["type"] != "WordPiece":
        raise ValueError("Expected the original GIT BERT WordPiece tokenizer")
    normalizer = {key: value for key, value in normalizer.items() if key != "type"}
    backend.normalizer = BertNormalizer(**(normalizer | {"strip_accents": False}))
    tokenizer.init_kwargs["strip_accents"] = False
    tokenizer.strip_accents = False

    vocab = model["vocab"]
    original_size = len(tokenizer)
    characters = set(VIETNAMESE_LETTERS)
    counts = Counter(word for refs in references.values() for caption in refs for word in caption.split()
                     if set(word) <= characters and not word.isascii())
    pieces = [piece for letter in VIETNAMESE_LETTERS for piece in (letter, f"##{letter}")]
    pieces.extend(sorted(word for word, count in counts.items() if count >= min_count))
    next_id = len(tokenizer)
    for piece in pieces:
        if piece not in vocab and backend.token_to_id(piece) is None:
            vocab[piece] = next_id
            next_id += 1
    backend.model = WordPiece(vocab=vocab, unk_token=model["unk_token"],
                              max_input_chars_per_word=model["max_input_chars_per_word"],
                              continuing_subword_prefix=model["continuing_subword_prefix"])
    if len(tokenizer) != next_id:
        raise ValueError("Could not extend the GIT tokenizer while preserving the original IDs")
    return len(tokenizer) - original_size


class CaptionImages(Dataset):
    def __init__(self, paths, examples):
        self.paths = paths
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        image_id, caption = self.examples[index]
        with Image.open(self.paths[image_id]) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        return image_id, rgb, caption


class GitBatch:
    def __init__(self, processor, max_tokens):
        self.processor = processor
        self.max_tokens = max_tokens

    def __call__(self, examples):
        ids, images, captions = zip(*examples)
        inputs = self.processor.image_processor(images=list(images), return_tensors="pt")
        if captions[0] is not None:
            text = self.processor.tokenizer(
                list(captions), padding=True, truncation=True, max_length=self.max_tokens,
                return_tensors="pt",
            )
            inputs["input_ids"] = text["input_ids"]
            inputs["attention_mask"] = text["attention_mask"]
            inputs["labels"] = text["input_ids"].masked_fill(text["attention_mask"] == 0, -100)
        return ids, dict(inputs)


def image_paths(directory, image_ids):
    paths = {}
    for path in directory.iterdir():
        if (path.stem in image_ids and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                and path.is_file()):
            if path.stem in paths:
                raise ValueError(f"Multiple image files match {path.stem} in {directory}")
            paths[path.stem] = path
    missing = image_ids - paths.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing from {directory}, including {min(missing)}")
    return paths


def make_loader(paths, examples, processor, args, device, training=False):
    return DataLoader(
        CaptionImages(paths, examples),
        batch_size=args.batch_size if training else args.eval_batch_size,
        shuffle=training, num_workers=args.workers, pin_memory=device.type == "cuda",
        collate_fn=GitBatch(processor, args.max_tokens if training else None),
    )


def training_examples(references, sampling, epoch):
    if sampling == "cycle":
        return [(image_id, refs[(epoch - 1) % len(refs)]) for image_id, refs in references.items()]
    return [(image_id, caption) for image_id, refs in references.items() for caption in refs]


def inference_examples(references):
    return [(image_id, None) for image_id in references]


def write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def caption_loss(model, inputs):
    labels = inputs.pop("labels")
    # GIT includes image positions in its hidden sequence. Only text positions predict words.
    logits = model(**inputs, use_cache=False, logits_to_keep=labels.shape[1]).logits
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())


@torch.inference_mode()
def predict(model, processor, batches, args, device, bf16):
    model.eval()
    predictions = {}
    tokenizer = processor.tokenizer
    blocked = [[token] for token in (tokenizer.unk_token_id, tokenizer.mask_token_id,
                                     tokenizer.cls_token_id, tokenizer.pad_token_id)
               if token is not None]
    for image_ids, inputs in batches:
        pixels = inputs["pixel_values"].to(device, non_blocking=True)
        start = torch.full((len(pixels), 1), tokenizer.cls_token_id, device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            ids = model.generate(
                input_ids=start, pixel_values=pixels, num_beams=args.beam_size,
                min_new_tokens=1, max_new_tokens=args.max_new_tokens,
                no_repeat_ngram_size=3, bad_words_ids=blocked,
            )
        captions = tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        predictions.update({image_id: [normalize(caption)] for image_id, caption in zip(image_ids, captions)})
    return predictions


def train(args, splits, paths, device, bf16):
    torch.manual_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model)
    model = GitForCausalLM.from_pretrained(args.model)
    original_size = model.get_input_embeddings().num_embeddings
    if len(processor.tokenizer) != original_size:
        raise ValueError("The model and tokenizer vocabulary sizes differ")
    added = extend_tokenizer(processor.tokenizer, splits["train"], args.min_token_count)
    if added:
        model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
    model.to(device)
    if not args.train_vision:
        model.git.image_encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate, weight_decay=0.01)
    examples = training_examples(splits["train"], args.caption_sampling, 1)
    steps = math.ceil(len(examples) / args.batch_size) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.05 * steps), steps)
    dev = make_loader(paths, inference_examples(splits["dev"]), processor, args, device)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(args.output / "train_config.json", config | {
        "device": str(device), "bf16": bf16, "added_tokens": added, "training_examples_per_epoch": len(examples),
    })
    print(f"Fine-tuning {args.model} on {device} with {len(examples):,} captions per epoch "
          f"and {added:,} added Vietnamese tokens.", flush=True)
    best_score, history = -math.inf, []
    for epoch in range(1, args.epochs + 1):
        batches = make_loader(paths, training_examples(splits["train"], args.caption_sampling, epoch),
                              processor, args, device, training=True)
        model.train()
        if not args.train_vision:
            model.git.image_encoder.eval()
        loss_total = example_total = 0
        for step, (_, inputs) in enumerate(batches, start=1):
            optimizer.zero_grad(set_to_none=True)
            inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
            count = len(inputs["input_ids"])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = caption_loss(model, inputs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            loss_total += loss.item() * count
            example_total += count
            if step % 50 == 0 or step == len(batches):
                print(f"epoch {epoch}, batch {step}/{len(batches)}, loss {loss_total / example_total:.4f}",
                      flush=True)

        predictions = predict(model, processor, dev, args, device, bf16)
        score = cider_score(args.metrics_package, splits["dev"], predictions)
        record = {"epoch": epoch, "train_loss": loss_total / example_total, "dev_CIDEr": score}
        print(record, flush=True)
        history.append(record)
        if score > best_score:
            best_score = score
            checkpoint = Path(mkdtemp(prefix=f"epoch-{epoch:03d}-", dir=args.output))
            model.save_pretrained(checkpoint)
            processor.save_pretrained(checkpoint)
            write_json(args.output / "best.json", record | {"checkpoint": checkpoint.name})
        write_json(args.output / "history.json", history)


def evaluate_checkpoint(args, references, paths, device, bf16):
    checkpoint = args.checkpoint
    if checkpoint is None:
        best = json.loads((args.output / "best.json").read_text(encoding="utf-8"))
        checkpoint = args.output / best["checkpoint"]
    processor = AutoProcessor.from_pretrained(checkpoint)
    dtype = torch.bfloat16 if bf16 else torch.float32
    model = GitForCausalLM.from_pretrained(checkpoint, dtype=dtype).to(device)
    batches = make_loader(paths, inference_examples(references), processor, args, device)
    predictions = predict(model, processor, batches, args, device, bf16)
    write_json(args.output / f"{args.split}_predictions.json",
               [{"image_id": image_id, "caption": words[0]} for image_id, words in predictions.items()])
    scores = evaluate(args.metrics_package, references, predictions, args.meteor_jar)
    report = {"architecture": "git", "split": args.split, "images": len(predictions),
              "checkpoint": str(checkpoint), "beam_size": args.beam_size,
              "max_new_tokens": args.max_new_tokens, "scores": scores}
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
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=Path("dataset"))
    common.add_argument("--image-dir", type=Path, help="Defaults to DATA_DIR/images")
    common.add_argument("--output", type=Path, default=Path("runs/git_vitextcaps"))
    common.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    common.add_argument("--workers", type=int, default=4)
    common.add_argument("--eval-batch-size", type=positive_int, default=16)
    common.add_argument("--beam-size", type=positive_int, default=3)
    common.add_argument("--max-new-tokens", type=positive_int, default=40)
    common.add_argument("--metrics-package", default="pycocoevalcap")

    training = commands.add_parser("train", parents=[common])
    training.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local checkpoint")
    training.add_argument("--epochs", type=positive_int, default=5)
    training.add_argument("--batch-size", type=positive_int, default=16)
    training.add_argument("--max-tokens", type=positive_int, default=64)
    training.add_argument("--min-token-count", type=positive_int, default=5)
    training.add_argument("--learning-rate", type=float, default=2e-5)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--train-vision", action="store_true")
    training.add_argument("--caption-sampling", choices=("all", "cycle"), default="all",
                          help="Use all captions each epoch or rotate one caption per image each epoch")

    testing = commands.add_parser("evaluate", parents=[common])
    testing.add_argument("--checkpoint", type=Path, help="Defaults to the checkpoint in OUTPUT/best.json")
    testing.add_argument("--split", choices=("dev", "test"), default="test")
    testing.add_argument("--meteor-jar", type=Path)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.command == "train" and not (3 <= args.max_tokens <= 512 and 0 < args.learning_rate < math.inf):
        parser.error("Training needs 3–512 text tokens per caption and a finite positive learning rate")
    return args


def main():
    args = parse_args()
    cuda_available = torch.cuda.is_available()
    device = torch.device(("cuda" if cuda_available else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not cuda_available:
        raise SystemExit("CUDA was requested, but PyTorch cannot access a CUDA GPU.")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    metric_class(args.metrics_package, "cider", "Cider")
    torch.set_num_threads(4)
    splits, stats = load_splits(args.data_dir)
    active = ("train", "dev") if args.command == "train" else (args.split,)
    paths = image_paths(args.image_dir or args.data_dir / "images",
                        {image_id for split in active for image_id in splits[split]})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "dataset.json", stats)
    if args.command == "train":
        train(args, splits, paths, device, bf16)
    else:
        evaluate_checkpoint(args, splits[args.split], paths, device, bf16)


if __name__ == "__main__":
    main()
