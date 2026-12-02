"""Train and evaluate a region-only BUTD decoder on ViTextCaps."""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from butd.aoa import AoACaptioner
from butd.cnmt import CNMTCaptioner
from butd.data import EOS, PAD, SEGMENTATION_DIM, CaptionImages, build_vocab, load_splits, loader
from butd.difnet import DIFNetCaptioner
from butd.dlct import DLCTCaptioner
from butd.m4c import M4CCaptioner
from butd.m4c_data import CNMTCaptionImages, M4CCaptionImages
from butd.mdsanet import MDSANetCaptioner
from butd.meshed_memory import MeshedMemoryCaptioner
from butd.metrics import cider_score, evaluate, metric_class
from butd.mmasr import MMASRCaptioner
from butd.model import BUTD, DEFAULT_LENGTH_PENALTY, DEFAULT_MIN_WORDS
from butd.object_relation import ObjectRelationCaptioner
from butd.rstnet import RSTNetCaptioner
from butd.transformer import TransformerCaptioner
from butd.unitnt import UniTNTCaptioner
from butd.unitnt_data import UniTNTCaptionImages


MODELS = {
    "butd": BUTD, "transformer": TransformerCaptioner, "m2": MeshedMemoryCaptioner,
    "ort": ObjectRelationCaptioner, "aoa": AoACaptioner, "rstnet": RSTNetCaptioner,
    "dlct": DLCTCaptioner,
    "difnet": DIFNetCaptioner,
    "mdsanet": MDSANetCaptioner,
    "m4c": M4CCaptioner,
    "cnmt": CNMTCaptioner,
    "mmasr": MMASRCaptioner,
    "unitnt": UniTNTCaptioner,
}


def visual_options(architecture, args, model_args):
    if architecture == "difnet":
        return {
            "use_grids": True, "segmentation_dir": args.segmentation_dir,
            "segmentation_dim": model_args["segmentation_dim"],
        }
    return {
        "include_boxes": architecture in ("ort", "rstnet"),
        "use_grids": architecture in ("rstnet", "mdsanet"),
        "include_grids": architecture == "dlct",
    }


def caption_dataset(references, features, architecture, args, model_args, vocab, max_words=40, *,
                    training=False):
    if architecture == "unitnt":
        return UniTNTCaptionImages(references, features, vocab, max_words, training=training,
                                   ocr_dir=args.ocr_dir, max_ocr_tokens=model_args["max_ocr_tokens"])
    if architecture == "cnmt":
        return CNMTCaptionImages(references, features, vocab, max_words, training=training,
                                 ocr_dir=args.ocr_dir, max_ocr_tokens=model_args["max_ocr_tokens"])
    caption_vocab = vocab if training else None
    if architecture in ("m4c", "mmasr"):
        return M4CCaptionImages(references, features, caption_vocab, max_words, ocr_dir=args.ocr_dir,
                               max_ocr_tokens=model_args["max_ocr_tokens"])
    return CaptionImages(references, features, caption_vocab, max_words,
                         **visual_options(architecture, args, model_args))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def predict(model, batches, vocab, device, beam_size, max_words, min_words=DEFAULT_MIN_WORDS,
            length_penalty=DEFAULT_LENGTH_PENALTY):
    model.eval()
    predictions = {}
    for image_ids, regions, mask, *encoder_inputs in batches:
        copy_words = ((),) * len(image_ids)
        if isinstance(model, (M4CCaptioner, MMASRCaptioner)):
            *encoder_inputs, copy_words = encoder_inputs
        sequences = model.generate(
            regions.to(device), mask.to(device), beam_size, max_words, min_words, length_penalty,
            *(value.to(device) for value in encoder_inputs),
        )
        for image_id, sequence, ocr_words in zip(image_ids, sequences, copy_words):
            tokens = itertools.takewhile(lambda token: token != EOS, sequence)
            predictions[image_id] = [" ".join(
                vocab[token] if token < len(vocab) else ocr_words[token - len(vocab)]
                for token in tokens
            )]
    return predictions


def pretrain_language(language, captions, epochs, learning_rate, device):
    batches = DataLoader(
        [caption for group in captions for caption in group],
        batch_size=128, shuffle=True,
        collate_fn=lambda rows: pad_sequence([torch.tensor(row) for row in rows],
                                             batch_first=True, padding_value=PAD),
    )
    language.requires_grad_(True).train()
    optimizer = torch.optim.Adam(language.parameters(), lr=learning_rate)
    for epoch in range(1, epochs + 1):
        loss_total = token_total = 0
        for tokens in batches:
            count = int((tokens[:, 1:] != PAD).sum())
            optimizer.zero_grad(set_to_none=True)
            loss = language.loss(tokens.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(language.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            loss_total += loss.item() * count
            token_total += count
        print(f"Language pretraining epoch {epoch}/{epochs}, loss {loss_total / token_total:.4f}",
              flush=True)
    language.requires_grad_(False).eval()


def train(args, splits, features, device, architecture="butd"):
    torch.manual_seed(args.seed)
    initial = load_checkpoint(args.init_checkpoint, architecture) if args.init_checkpoint else None
    backbone = None
    if initial is not None:
        vocab, model_args = initial["vocab"], initial["model_args"]
    elif architecture == "unitnt":
        if not args.backbone_checkpoint.is_file():
            raise SystemExit(f"Missing Transformer checkpoint {args.backbone_checkpoint}. "
                             "Pass --backbone-checkpoint with a trained ViTextCaps Transformer.")
        backbone = load_checkpoint(args.backbone_checkpoint, "transformer")
        vocab = backbone["vocab"]
        model_args = backbone["model_args"] | {
            name: getattr(args, name) for name in ("ocr_layers", "max_ocr_tokens", "ocr_loss_weight")
        }
    else:
        vocab = build_vocab(splits["train"], args.min_count)
        if architecture == "aoa":
            fields = ("d_model", "heads", "refiner_layers", "dropout")
        elif architecture in ("m4c", "cnmt"):
            fields = ("d_model", "heads", "multimodal_layers", "feedforward_size", "dropout",
                      "max_ocr_tokens")
            if architecture == "cnmt":
                fields += ("common_words",)
        elif architecture == "mmasr":
            fields = ("d_model", "dropout", "max_ocr_tokens")
        elif architecture != "butd":
            fields = ("d_model", "heads", "encoder_layers", "decoder_layers",
                      "feedforward_size", "dropout")
            if architecture == "m2":
                fields += ("memory_slots",)
            if architecture == "rstnet":
                fields += ("language_layers",)
            if architecture == "difnet":
                fields += ("segmentation_dim", "fusion_layers", "fusion_iterations")
            if architecture == "mdsanet":
                fields += ("branches", "branch_dropout")
        else:
            fields = ("hidden_size", "embed_size", "attention_size")
        model_args = {name: getattr(args, name) for name in fields} | {"vocab_size": len(vocab)}
    model = MODELS[architecture](**model_args)
    if initial is not None:
        model.load_state_dict(initial["model"])
    if backbone is not None:
        model.load_backbone(backbone["model"])
    model.to(device)
    del backbone
    train_data = caption_dataset(splits["train"], features, architecture, args, model_args,
                                 vocab, args.max_words, training=True)
    if architecture == "rstnet" and initial is None:
        pretrain_language(model.language, train_data.captions, args.language_epochs,
                          args.learning_rate, device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=args.learning_rate)
    train_batches = loader(train_data, args.batch_size, args.workers, device, shuffle=True)
    dev_data = caption_dataset(splits["dev"], features, architecture, args, model_args, vocab)
    dev_batches = loader(dev_data, args.eval_batch_size, args.workers, device)

    args.output.mkdir(parents=True, exist_ok=True)
    config = vars(args) | model_args | {
        "data_dir": str(args.data_dir), "feature_dir": str(features),
        "output": str(args.output), "device": str(device),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "init_epoch": initial["epoch"] if initial is not None else None,
        "architecture": architecture,
    }
    if architecture == "difnet":
        config["segmentation_dir"] = str(args.segmentation_dir)
    if architecture in ("m4c", "cnmt", "mmasr", "unitnt"):
        config["ocr_dir"] = str(args.ocr_dir)
    if architecture == "unitnt":
        config["backbone_checkpoint"] = str(args.backbone_checkpoint) if args.backbone_checkpoint else None
    write_json(args.output / "train_config.json", config)
    best_score, best_epoch, history = -float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.monotonic()
        loss_total = token_total = 0
        for step, batch in enumerate(train_batches, start=1):
            tokens = batch[3]
            token_count = int((tokens[:, 1:] != PAD).sum())
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(*(value.to(device, non_blocking=True) for value in batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            loss_total += loss.item() * token_count
            token_total += token_count
            if step % 100 == 0:
                print(f"epoch {epoch}, batch {step}/{len(train_batches)}, "
                      f"train loss {loss_total / token_total:.4f}", flush=True)

        predictions = predict(model, dev_batches, vocab, device, args.beam_size, args.max_words,
                              args.min_words, args.length_penalty)
        score = cider_score(args.metrics_package, splits["dev"], predictions)
        mean_words = sum(len(captions[0].split()) for captions in predictions.values())
        record = {
            "epoch": epoch, "train_loss": loss_total / token_total, "dev_CIDEr": score,
            "dev_mean_words": mean_words / len(predictions),
            "seconds": round(time.monotonic() - start, 1),
        }
        print(record, flush=True)
        history.append(record)
        if score > best_score:
            best_score, best_epoch = score, epoch
            checkpoint = {
                "model_args": model_args, "model": model.state_dict(), "vocab": vocab,
                "architecture": architecture,
                "epoch": epoch, "dev_CIDEr": score, "beam_size": args.beam_size,
                "max_words": args.max_words, "min_words": args.min_words,
                "length_penalty": args.length_penalty,
            }
            pending = args.output / "best.pt.tmp"
            torch.save(checkpoint, pending)
            pending.replace(args.output / "best.pt")
        write_json(args.output / "history.json", history)
        if epoch - best_epoch >= args.patience:
            break


def load_checkpoint(path, architecture=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved_architecture = checkpoint.get("architecture", "butd")
    if architecture is not None and saved_architecture != architecture:
        raise SystemExit(f"{path} is a {saved_architecture} checkpoint. Expected {architecture}.")
    return checkpoint


def evaluate_checkpoint(args, splits, features, device, architecture="butd"):
    checkpoint = load_checkpoint(args.checkpoint, architecture)
    decoding = {
        "beam_size": checkpoint["beam_size"],
        "max_words": checkpoint["max_words"],
        "min_words": checkpoint.get("min_words", DEFAULT_MIN_WORDS),
        "length_penalty": checkpoint.get("length_penalty", DEFAULT_LENGTH_PENALTY),
    }
    for name in decoding:
        override = getattr(args, name)
        if override is not None:
            decoding[name] = override
    if decoding["min_words"] > decoding["max_words"]:
        raise SystemExit("--min-words must be at most --max-words")
    model = MODELS[architecture](**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    references = splits[args.split]
    data = caption_dataset(references, features, architecture, args, checkpoint["model_args"],
                           checkpoint["vocab"])
    batches = loader(data, args.eval_batch_size, args.workers, device)
    predictions = predict(model, batches, checkpoint["vocab"], device, **decoding)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / f"{args.split}_predictions.json", [
        {"image_id": image_id, "caption": captions[0]} for image_id, captions in predictions.items()
    ])
    scores = evaluate(args.metrics_package, references, predictions, args.meteor_jar)
    report = {
        "split": args.split, "images": len(predictions),
        "checkpoint": str(args.checkpoint), "epoch": checkpoint["epoch"],
        "architecture": architecture,
        **decoding,
        "metrics_package": args.metrics_package, "scores": scores,
    }
    write_json(args.output / f"{args.split}_metrics.json", report)
    print(json.dumps(report, indent=2))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and at least 0")
    return number


def add_decoding_args(parser, beam_size=None, max_words=None, min_words=None, length_penalty=None):
    parser.add_argument("--beam-size", type=positive_int, default=beam_size)
    parser.add_argument("--max-words", type=positive_int, default=max_words)
    parser.add_argument("--min-words", type=nonnegative_int, default=min_words,
                        help="Minimum number of tokens before ending the caption")
    parser.add_argument("--length-penalty", type=nonnegative_float, default=length_penalty,
                        help="Beam length normalization exponent (0 uses raw log probabilities)")


def parse_args(architecture="butd"):
    descriptions = {
        "butd": __doc__,
        "transformer": "Train and evaluate a region-only Transformer on ViTextCaps.",
        "m2": "Train and evaluate a region-only Meshed-Memory Transformer on ViTextCaps.",
        "ort": "Train and evaluate the Object-Relation Transformer on ViTextCaps.",
        "aoa": "Train and evaluate Attention on Attention (AoANet) on ViTextCaps.",
        "rstnet": "Train and evaluate RSTNet on ViTextCaps.",
        "dlct": "Train and evaluate DLCT on ViTextCaps.",
        "difnet": "Train and evaluate DIFNet on ViTextCaps.",
        "mdsanet": "Train and evaluate MDSANet on ViTextCaps.",
        "m4c": "Train and evaluate M4C-Captioner on ViTextCaps.",
        "cnmt": "Train and evaluate CNMT on ViTextCaps.",
        "mmasr": "Train and evaluate MMA-SR on ViTextCaps.",
        "unitnt": "Train and evaluate UniTNT captioning on ViTextCaps.",
    }
    parser = argparse.ArgumentParser(description=descriptions[architecture])
    subcommands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=Path("."))
    common.add_argument("--feature-dir", type=Path,
                        help="Defaults to DATA_DIR/vinvl, with support for legacy vinvl_vinvl")
    if architecture == "difnet":
        common.add_argument("--segmentation-dir", type=Path,
                            help="Semantic grid features, defaults to DATA_DIR/difnet_segmentation")
    if architecture in ("m4c", "cnmt", "mmasr", "unitnt"):
        common.add_argument("--ocr-dir", type=Path,
                            help="SwinTextSpotter OCR features, defaults to DATA_DIR/swintextspotter")
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    common.add_argument("--threads", type=positive_int, default=4)
    common.add_argument("--workers", type=int, default=0)
    common.add_argument("--eval-batch-size", type=positive_int, default=16)
    common.add_argument("--metrics-package", default="pycocoevalcap")
    training = subcommands.add_parser("train", parents=[common])
    training.add_argument("--epochs", type=positive_int, default=100)
    training.add_argument("--patience", type=positive_int, default=5)
    training.add_argument("--batch-size", type=positive_int, default=16, help="Images per batch")
    training.add_argument("--learning-rate", type=float, default=3e-4)
    if architecture == "unitnt":
        training.add_argument("--backbone-checkpoint", type=Path,
                              help="Trained Transformer checkpoint, defaults to runs/transformer_vinvl/best.pt")
        training.add_argument("--ocr-layers", type=positive_int, default=2)
        training.add_argument("--max-ocr-tokens", type=positive_int, default=128)
        training.add_argument("--ocr-loss-weight", type=nonnegative_float, default=0.05)
        training.set_defaults(learning_rate=1e-4)
    elif architecture == "mmasr":
        training.add_argument("--d-model", type=positive_int, default=256)
        training.add_argument("--dropout", type=nonnegative_float, default=0.1)
        training.add_argument("--max-ocr-tokens", type=positive_int, default=50)
    elif architecture != "butd":
        training.add_argument("--d-model", type=positive_int, default=256)
        training.add_argument("--heads", type=positive_int, default=8)
        training.add_argument("--dropout", type=nonnegative_float, default=0.1)
        if architecture == "aoa":
            training.add_argument("--refiner-layers", type=positive_int, default=6)
        elif architecture in ("m4c", "cnmt"):
            training.add_argument("--multimodal-layers", type=positive_int, default=4)
            training.add_argument("--feedforward-size", type=positive_int, default=1024)
            training.add_argument("--max-ocr-tokens", type=positive_int, default=50)
            if architecture == "cnmt":
                training.add_argument("--common-words", type=nonnegative_int, default=20,
                                      help="Most frequent vocabulary words allowed to repeat")
                training.set_defaults(learning_rate=1e-4)
        else:
            training.add_argument("--encoder-layers", type=positive_int, default=3)
            training.add_argument("--decoder-layers", type=positive_int, default=3)
            training.add_argument("--feedforward-size", type=positive_int, default=1024)
        if architecture == "m2":
            training.add_argument("--memory-slots", type=positive_int, default=40,
                                  help="Learned memory slots in each encoder layer")
        if architecture == "rstnet":
            training.add_argument("--language-layers", type=positive_int, default=2)
            training.add_argument("--language-epochs", type=positive_int, default=5,
                                  help="Text-only pretraining epochs for a fresh model")
        if architecture == "difnet":
            training.add_argument("--segmentation-dim", type=positive_int, default=SEGMENTATION_DIM)
            training.add_argument("--fusion-layers", type=positive_int, default=1)
            training.add_argument("--fusion-iterations", type=positive_int, default=2)
        if architecture == "mdsanet":
            training.add_argument("--branches", type=positive_int, default=3,
                                  help="Parallel attention branches per encoder layer")
            training.add_argument("--branch-dropout", type=nonnegative_float, default=0.4,
                                  help="Probability of dropping each attention branch during training")
    else:
        training.add_argument("--hidden-size", type=positive_int, default=1000)
        training.add_argument("--embed-size", type=positive_int, default=1000)
        training.add_argument("--attention-size", type=positive_int, default=512)
    if architecture != "unitnt":
        training.add_argument("--min-count", type=positive_int, default=10 if architecture == "cnmt" else 5)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--init-checkpoint", type=Path,
                          help="Start a new run with the saved weights, vocabulary, and model sizes")
    add_decoding_args(training, beam_size=1 if architecture == "cnmt" else 5,
                      max_words=30 if architecture == "cnmt" else 40, min_words=DEFAULT_MIN_WORDS,
                      length_penalty=DEFAULT_LENGTH_PENALTY)

    testing = subcommands.add_parser("evaluate", parents=[common])
    testing.add_argument("--checkpoint", type=Path, required=True)
    testing.add_argument("--split", choices=["dev", "test"], default="test")
    add_decoding_args(testing)
    testing.add_argument("--meteor-jar", type=Path)
    args = parser.parse_args()
    if args.min_words is not None and args.max_words is not None and args.min_words > args.max_words:
        parser.error("--min-words must be at most --max-words")
    if args.command == "train":
        if args.init_checkpoint is not None:
            if args.init_checkpoint.resolve() == (args.output / "best.pt").resolve():
                parser.error("--init-checkpoint and the output best.pt must be different files")
        elif architecture not in ("butd", "unitnt"):
            if architecture != "mmasr" and args.d_model % args.heads:
                parser.error("--d-model must be divisible by --heads")
            if args.dropout > 1:
                parser.error("--dropout must be between 0 and 1")
            if architecture == "difnet" and args.fusion_layers > args.encoder_layers:
                parser.error("--fusion-layers must be at most --encoder-layers")
            if architecture == "mdsanet" and not args.branch_dropout < 1:
                parser.error("--branch-dropout must be less than 1")
        if architecture == "unitnt":
            if args.init_checkpoint is not None and args.backbone_checkpoint is not None:
                parser.error("Choose one of --init-checkpoint and --backbone-checkpoint")
            if args.init_checkpoint is None:
                args.backbone_checkpoint = args.backbone_checkpoint or Path("runs/transformer_vinvl/best.pt")
                if args.backbone_checkpoint.resolve() == (args.output / "best.pt").resolve():
                    parser.error("--backbone-checkpoint and the output best.pt must be different files")
    return args


def main(architecture="butd"):
    args = parse_args(architecture)
    cuda_available = torch.cuda.is_available()
    device = torch.device(("cuda" if cuda_available else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not cuda_available:
        raise SystemExit(
            "CUDA was requested, but PyTorch cannot access a CUDA GPU in this process. "
            "Check nvidia-smi from the same environment."
        )
    try:
        metric_class(args.metrics_package, "cider", "Cider")
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"Could not import the CIDEr scorer ({error}). Install pycocoevalcap "
            "or put an equivalent scorer package on PYTHONPATH and pass --metrics-package."
        ) from error
    torch.set_num_threads(args.threads)
    features = args.feature_dir
    if features is None:
        features = args.data_dir / "vinvl"
        legacy = args.data_dir / "vinvl_vinvl"
        if not features.is_dir() and legacy.is_dir():
            features = legacy
    if architecture == "difnet":
        if args.segmentation_dir is None:
            args.segmentation_dir = args.data_dir / "difnet_segmentation"
        if not args.segmentation_dir.is_dir():
            raise SystemExit(
                f"Missing segmentation directory {args.segmentation_dir}. Run ./run_difnet.sh extract first."
            )
    if architecture in ("m4c", "cnmt", "mmasr", "unitnt"):
        if args.ocr_dir is None:
            args.ocr_dir = args.data_dir / "swintextspotter"
        if not args.ocr_dir.is_dir():
            raise SystemExit(f"Missing SwinTextSpotter feature directory {args.ocr_dir}")
    splits, stats = load_splits(args.data_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "dataset.json", stats)
    print(f"Using {device}. Splits: {stats}", flush=True)
    if args.command == "train":
        train(args, splits, features, device, architecture)
    else:
        evaluate_checkpoint(args, splits, features, device, architecture)


if __name__ == "__main__":
    main()
