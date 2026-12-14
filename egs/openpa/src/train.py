#!/usr/bin/env python3
"""Fine-tune Whisper for ASR + SpeechOcean762 pronunciation assessment."""

import argparse
import json
from pathlib import Path

import torch
from datasets import Audio, load_dataset
from peft import (
    LoraConfig,
    cast_mixed_precision_params,
    get_peft_model,
)
from transformers import (
    Seq2SeqTrainingArguments,
    WhisperConfig,
    WhisperProcessor,
    enable_full_determinism,
    set_seed,
)

from apa_utils import (
    APA_LABEL_NAMES,
    APATrainer,
    build_compute_metrics,
    prepare_apa_dataset,
)
from data import (
    DEFAULT_WORD_LABELS,
    DataCollatorWhisperAPA,
    FLUENCY_FEATURE_NAMES,
    PROSODIC_FEATURE_NAMES,
    SCORE_TOKEN,
    UTTERANCE_LABELS,
    MixedTranscriptDataset,
)
from asr_transcripts import load_transcript_records
from modeling_whisper_apa import WhisperForPronunciationAssessment, initialize_score_token_weights


LORA_LINEAR_MODULES = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
DECODER_LORA_TARGET_PATTERN = (
    r".*\.decoder\.layers\.\d+\.(?:.*\.)?"
    r"(?:q_proj|k_proj|v_proj|out_proj|fc1|fc2)"
)


def resolve_model_load_dtype(args, config):
    """Choose the frozen-backbone dtype without making trainable weights FP16."""
    if args.model_load_dtype == "float32":
        return torch.float32
    if args.model_load_dtype == "float16":
        if not args.fp16:
            raise ValueError("--model-load-dtype float16 requires --fp16")
        return torch.float16
    if args.bf16:
        return torch.bfloat16
    checkpoint_dtype = getattr(config, "dtype", None)
    if args.fp16 and checkpoint_dtype == torch.float16:
        return torch.float16
    return torch.float32


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="openai/whisper-small.en")
    parser.add_argument("--dataset", default="mispeech/speechocean762")
    parser.add_argument(
        "--mixed-transcript-training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Sample ground-truth, L2-ASR, and general-ASR transcript views",
    )
    parser.add_argument(
        "--train-l2-transcript",
        default=(
            "references/speechocean762/train/transcripts/"
            "whisperx-fuann_faster-whisper-large-v2-sandift-"
            "float16-beam5.jsonl"
        ),
    )
    parser.add_argument(
        "--train-general-transcript",
        default=(
            "references/speechocean762/train/transcripts/"
            "faster-whisper-medium.en-float16-beam5.jsonl"
        ),
    )
    parser.add_argument(
        "--train-transcript-mix",
        default="0.4,0.4,0.2",
        help="GT,L2,general transcript sampling probabilities",
    )
    parser.add_argument(
        "--substitution-loss-weight", type=float, default=0.5,
        help="Fixed substitution weight, or adaptive minimum at accuracy 10",
    )
    parser.add_argument(
        "--adaptive-substitution-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adapt substitution weight from 1 to --substitution-loss-weight based on human accuracy",
    )
    parser.add_argument(
        "--asr-view-utterance-loss-weight",
        type=float,
        default=0.3,
        help="Utterance-loss weight for L2/general ASR transcript views",
    )
    parser.add_argument("--output-dir", default="exp/whisper-apa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--full-determinism",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic PyTorch/CUDA algorithms where available",
    )
    parser.add_argument("--num-train-epochs", type=float, default=10)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--word-loss-weight", type=float, default=1.0)
    parser.add_argument("--stress-loss-weight", type=float, default=1.0)
    parser.add_argument("--stress-incorrect-weight", type=float, default=1.0)
    parser.add_argument("--binary-stress", action="store_true")
    parser.add_argument("--normalize-word-labels", action="store_true")
    parser.add_argument("--normalize-utterance-labels", action="store_true")
    parser.add_argument(
        "--text-normalization",
        choices=("none", "multipa"),
        default="multipa",
        help="Transcript normalization shared by training and evaluation",
    )
    parser.add_argument("--stress-multisyllabic-only", action="store_true")
    parser.add_argument("--asr-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--mask-score-token-asr-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Exclude <score> targets from ASR cross-entropy",
    )
    parser.add_argument(
        "--word-labels",
        default=",".join(DEFAULT_WORD_LABELS),
        help="Comma-separated word-level targets, e.g. accuracy,stress,total",
    )
    parser.add_argument("--utterance-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--utterance-context-layer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply a lightweight bidirectional context layer to causal word "
            "states before utterance pooling"
        ),
    )
    parser.add_argument(
        "--word-representation",
        choices=("score-token", "bpe-mean", "bpe-last"),
        default="score-token",
        help="Represent each word by its <score>, last BPE, or mean BPE state",
    )
    parser.add_argument(
        "--utterance-pooling",
        choices=("mean", "attention", "aspect-attention"),
        default="attention",
        help=(
            "Pool decoder word representations with mean, shared attention, "
            "or one learned attention distribution per utterance score"
        ),
    )
    parser.add_argument(
        "--handcrafted-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Group-normalize and concatenate the fixed fluency13+prosody4 "
            "features with the decoder representation for all utterance heads"
        ),
    )
    parser.add_argument(
        "--utterance-representation-dropout",
        type=float,
        default=0.0,
        help="Dropout applied to pooled decoder states before utterance prediction",
    )
    parser.add_argument(
        "--fluency-vad",
        choices=("energy", "silero"),
        default="energy",
        help="VAD used to extract fluency duration/pause features",
    )
    parser.add_argument(
        "--fluency-vad-threshold",
        type=float,
        default=0.5,
        help="Silero speech probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--metric-for-best-model",
        default="train_apa_macro_pcc",
        help="Trainer metric name without the leading eval_ prefix",
    )
    parser.add_argument(
        "--validation-data",
        default="train",
        help="Periodic evaluation splits: train, valid, or train,valid",
    )
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument(
        "--head-only",
        action="store_true",
        help="Freeze Whisper and train only word/utterance score heads",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-scope",
        choices=("all", "decoder"),
        default="all",
        help="Apply LoRA to all Whisper layers or decoder layers only",
    )
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--model-load-dtype",
        choices=("auto", "float32", "float16"),
        default="auto",
        help=(
            "Model parameter dtype before PEFT setup. In auto mode, FP16 "
            "checkpoints use an FP16 frozen backbone while trainable weights stay FP32"
        ),
    )
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preprocessing-num-workers", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--spec-augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Whisper's built-in SpecAugment during training",
    )
    parser.add_argument("--mask-time-prob", type=float, default=0.05)
    parser.add_argument("--mask-time-length", type=int, default=10)
    parser.add_argument("--mask-time-min-masks", type=int, default=2)
    parser.add_argument("--mask-feature-prob", type=float, default=0.0)
    parser.add_argument("--mask-feature-length", type=int, default=10)
    parser.add_argument("--mask-feature-min-masks", type=int, default=0)
    return parser.parse_args(argv)


def load_model_and_processor(args):
    processor = WhisperProcessor.from_pretrained(
        args.base_model, language="en", task="transcribe",
        local_files_only=args.local_files_only,
    )
    added = processor.tokenizer.add_special_tokens({"additional_special_tokens": [SCORE_TOKEN]})
    score_token_id = processor.tokenizer.convert_tokens_to_ids(SCORE_TOKEN)
    if score_token_id == processor.tokenizer.unk_token_id:
        raise RuntimeError("Failed to add <score> to the tokenizer")

    config = WhisperConfig.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    config.num_word_scores = len(args.word_label_names)
    config.binary_word_label_indices = list(args.binary_word_label_indices)
    config.stress_loss_weight = args.stress_loss_weight
    config.stress_incorrect_weight = args.stress_incorrect_weight
    config.num_utterance_scores = len(UTTERANCE_LABELS)
    config.asr_loss_weight = args.asr_loss_weight
    config.mask_score_token_asr_loss = args.mask_score_token_asr_loss
    config.word_loss_weight = args.word_loss_weight
    config.utterance_loss_weight = args.utterance_loss_weight
    config.utterance_context_layer = args.utterance_context_layer
    config.score_token_id = score_token_id
    config.word_label_names = list(args.word_label_names)
    config.word_representation = args.word_representation
    config.utterance_label_names = list(UTTERANCE_LABELS)
    config.utterance_context_layer = args.utterance_context_layer
    config.utterance_pooling = args.utterance_pooling
    config.handcrafted_features = args.handcrafted_features
    config.utterance_representation_dropout = (
        args.utterance_representation_dropout
    )
    config.num_prosodic_features = len(PROSODIC_FEATURE_NAMES)
    config.num_fluency_features = len(FLUENCY_FEATURE_NAMES)
    config.text_normalization = args.text_normalization
    config.apply_spec_augment = args.spec_augment
    config.mask_time_prob = args.mask_time_prob
    config.mask_time_length = args.mask_time_length
    config.mask_time_min_masks = args.mask_time_min_masks
    config.mask_feature_prob = args.mask_feature_prob
    config.mask_feature_length = args.mask_feature_length
    config.mask_feature_min_masks = args.mask_feature_min_masks
    checkpoint_dtype = getattr(config, "dtype", None)
    load_dtype = resolve_model_load_dtype(args, config)
    print(
        f"Model load dtype: {load_dtype} "
        f"(requested={args.model_load_dtype}, checkpoint={checkpoint_dtype})",
        flush=True,
    )
    model = WhisperForPronunciationAssessment.from_pretrained(
        args.base_model,
        config=config,
        dtype=load_dtype,
        local_files_only=args.local_files_only,
    )
    if added:
        model.resize_token_embeddings(len(processor.tokenizer))
        initialize_score_token_weights(model, score_token_id)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"

    if args.head_only:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.word_score_head.parameters():
            parameter.requires_grad = True
        for parameter in model.utterance_score_head.parameters():
            parameter.requires_grad = True
        for parameter in model.utterance_pool.parameters():
            parameter.requires_grad = True
        for parameter in model.utterance_context.parameters():
            parameter.requires_grad = True
        for parameter in model.shared_handcrafted_fusion.parameters():
            parameter.requires_grad = True
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if not args.no_lora and not args.head_only:
        target_modules = (
            list(LORA_LINEAR_MODULES)
            if args.lora_scope == "all"
            else DECODER_LORA_TARGET_PATTERN
        )
        modules_to_save = ["word_score_head", "utterance_score_head"]
        if args.utterance_pooling in {"attention", "aspect-attention"}:
            modules_to_save.append("utterance_pool")
        if args.utterance_context_layer:
            modules_to_save.append("utterance_context")
        if args.handcrafted_features:
            modules_to_save.append("shared_handcrafted_fusion")
        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=target_modules,
            modules_to_save=modules_to_save,
        )
        model = get_peft_model(model, lora)
        print(f"LoRA scope: {args.lora_scope}")
    if load_dtype in (torch.float16, torch.bfloat16):
        # PEFT keeps all trainable LoRA/modules_to_save parameters in FP32 and
        # casts only frozen parameters to the memory-saving mixed-precision dtype.
        cast_mixed_precision_params(model, dtype=load_dtype)
    trainable_dtypes = {
        parameter.dtype for parameter in model.parameters() if parameter.requires_grad
    }
    if trainable_dtypes != {torch.float32}:
        raise RuntimeError(
            "All trainable parameters must remain FP32 when using mixed precision; "
            f"found {sorted(str(dtype) for dtype in trainable_dtypes)}"
        )
    frozen_dtypes = {
        parameter.dtype for parameter in model.parameters() if not parameter.requires_grad
    }
    print(
        "Trainable parameter dtypes: "
        + ", ".join(sorted(str(dtype) for dtype in trainable_dtypes)),
        flush=True,
    )
    print(
        "Frozen parameter dtypes: "
        + ", ".join(sorted(str(dtype) for dtype in frozen_dtypes)),
        flush=True,
    )
    return model, processor, score_token_id


def main():
    args = parse_args()
    if args.fp16 and args.bf16:
        raise ValueError("--fp16 and --bf16 cannot both be enabled")
    if args.full_determinism:
        enable_full_determinism(args.seed)
    else:
        set_seed(args.seed)
    print(
        f"Random seed: {args.seed} "
        f"(full_determinism={args.full_determinism})",
        flush=True,
    )
    for name in ("mask_time_prob", "mask_feature_prob"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be between 0 and 1")
    if not 0.0 <= args.fluency_vad_threshold <= 1.0:
        raise ValueError("--fluency-vad-threshold must be between 0 and 1")
    if not 0.0 <= args.utterance_representation_dropout < 1.0:
        raise ValueError("--utterance-representation-dropout must be in [0, 1)")
    for name in ("mask_time_length", "mask_feature_length"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be greater than 0")
    for name in ("mask_time_min_masks", "mask_feature_min_masks"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if args.head_only and not args.no_lora:
        raise ValueError("--head-only requires --no-lora")
    if args.head_only and args.asr_loss_weight != 0:
        raise ValueError("--head-only requires --asr-loss-weight 0")
    args.word_label_names = tuple(
        name.strip() for name in args.word_labels.split(",") if name.strip()
    )
    if not args.word_label_names:
        raise ValueError("--word-labels must contain at least one label")
    if args.binary_stress and "stress" not in args.word_label_names:
        raise ValueError("--binary-stress requires stress in --word-labels")
    args.binary_word_label_indices = (
        (args.word_label_names.index("stress"),) if args.binary_stress else ()
    )
    try:
        args.train_transcript_probabilities = tuple(
            float(value.strip()) for value in args.train_transcript_mix.split(",")
        )
    except ValueError as error:
        raise ValueError("--train-transcript-mix must contain three numbers") from error
    if (
        len(args.train_transcript_probabilities) != 3
        or any(value < 0 for value in args.train_transcript_probabilities)
        or sum(args.train_transcript_probabilities) <= 0
    ):
        raise ValueError("--train-transcript-mix must contain three non-negative values")
    if not 0.0 <= args.substitution_loss_weight <= 1.0:
        raise ValueError("--substitution-loss-weight must be between 0 and 1")
    if args.asr_view_utterance_loss_weight < 0:
        raise ValueError("--asr-view-utterance-loss-weight must be non-negative")
    args.validation_splits = tuple(
        dict.fromkeys(
            split.strip() for split in args.validation_data.split(",") if split.strip()
        )
    )
    unknown_splits = set(args.validation_splits).difference({"train", "valid"})
    if not args.validation_splits or unknown_splits:
        raise ValueError(
            "--validation-data must be train, valid, or train,valid; "
            f"got {args.validation_data!r}"
        )
    metric_split = args.metric_for_best_model.removeprefix("eval_").split("_", 1)[0]
    if metric_split in {"train", "valid"} and metric_split not in args.validation_splits:
        raise ValueError(
            f"--metric-for-best-model uses {metric_split!r}, but that split is not "
            f"enabled by --validation-data {args.validation_data!r}"
        )
    model, processor, score_token_id = load_model_and_processor(args)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.6f}%)")
    raw = load_dataset(args.dataset)
    # Decode with soundfile in data.decode_audio. This avoids datasets importing
    # torchcodec, whose compiled extension must exactly match the PyTorch ABI.
    train_set_raw = raw["train"].cast_column("audio", Audio(decode=False))
    valid_set = raw["test"].cast_column("audio", Audio(decode=False))
    if args.max_train_samples:
        train_set_raw = train_set_raw.select(
            range(min(args.max_train_samples, len(train_set_raw)))
        )
    if args.max_eval_samples:
        valid_set = valid_set.select(range(min(args.max_eval_samples, len(valid_set))))

    train_clean_set = prepare_apa_dataset(
        train_set_raw, processor, score_token_id, args.word_label_names,
        num_proc=args.preprocessing_num_workers,
        desc="Preprocessing train split",
        normalize_word_labels=args.normalize_word_labels,
        normalize_utterance_labels=args.normalize_utterance_labels,
        binary_stress=args.binary_stress,
        stress_multisyllabic_only=args.stress_multisyllabic_only,
        text_normalization=args.text_normalization,
        fluency_vad=args.fluency_vad,
        fluency_vad_threshold=args.fluency_vad_threshold,
        handcrafted_features=args.handcrafted_features,
    )
    if "valid" in args.validation_splits:
        valid_set = prepare_apa_dataset(
            valid_set, processor, score_token_id, args.word_label_names,
            num_proc=args.preprocessing_num_workers,
            desc="Preprocessing valid split",
            normalize_word_labels=args.normalize_word_labels,
            normalize_utterance_labels=args.normalize_utterance_labels,
            binary_stress=args.binary_stress,
            stress_multisyllabic_only=args.stress_multisyllabic_only,
            text_normalization=args.text_normalization,
            fluency_vad=args.fluency_vad,
            fluency_vad_threshold=args.fluency_vad_threshold,
            handcrafted_features=args.handcrafted_features,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_config.json").open("w") as handle:
        json.dump(vars(args), handle, indent=2)
    with (output_dir / "apa_config.json").open("w") as handle:
        json.dump({
            "word_label_names": list(args.word_label_names),
            "word_representation": args.word_representation,
            "utterance_pooling": args.utterance_pooling,
            "utterance_context_layer": args.utterance_context_layer,
            "handcrafted_features": args.handcrafted_features,
            "utterance_representation_dropout": args.utterance_representation_dropout,
            "prosodic_feature_names": list(PROSODIC_FEATURE_NAMES),
            "fluency_feature_names": list(FLUENCY_FEATURE_NAMES),
            "fluency_vad": args.fluency_vad,
            "fluency_vad_threshold": args.fluency_vad_threshold,
            "mixed_transcript_training": args.mixed_transcript_training,
            "train_transcript_mix": list(args.train_transcript_probabilities),
            "train_l2_transcript": args.train_l2_transcript,
            "train_general_transcript": args.train_general_transcript,
            "substitution_loss_weight": args.substitution_loss_weight,
            "adaptive_substitution_loss": args.adaptive_substitution_loss,
            "asr_view_utterance_loss_weight": args.asr_view_utterance_loss_weight,
            "substitution_weighting": (
                "human_accuracy_linear"
                if args.adaptive_substitution_loss
                else "constant"
            ),
            "binary_word_label_indices": list(args.binary_word_label_indices),
            "normalize_word_labels": args.normalize_word_labels,
            "normalize_utterance_labels": args.normalize_utterance_labels,
            "text_normalization": args.text_normalization,
            "binary_stress": args.binary_stress,
            "stress_multisyllabic_only": args.stress_multisyllabic_only,
            "stress_loss_weight": args.stress_loss_weight,
            "stress_incorrect_weight": args.stress_incorrect_weight,
        }, handle, indent=2)
    processor.save_pretrained(output_dir)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model=args.metric_for_best_model,
        greater_is_better=True,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        predict_with_generate=False,
        remove_unused_columns=False,
        label_names=APA_LABEL_NAMES,
        dataloader_num_workers=args.num_workers,
        report_to=["tensorboard"],
        seed=args.seed,
        data_seed=args.seed,
        full_determinism=args.full_determinism,
    )
    train_set = train_clean_set
    if args.mixed_transcript_training:
        print(
            "Loading mixed transcript views: "
            f"GT/L2/general={args.train_transcript_probabilities}",
            flush=True,
        )
        l2_records = load_transcript_records(
            args.train_l2_transcript, require_timestamps=False
        )
        general_records = load_transcript_records(
            args.train_general_transcript, require_timestamps=False
        )
        train_set = MixedTranscriptDataset(
            train_clean_set,
            train_set_raw,
            processor,
            score_token_id,
            args.word_label_names,
            l2_records,
            general_records,
            probabilities=args.train_transcript_probabilities,
            asr_view_utterance_loss_weight=args.asr_view_utterance_loss_weight,
            substitution_weight=args.substitution_loss_weight,
            adaptive_substitution_loss=args.adaptive_substitution_loss,
            normalize_word_labels=args.normalize_word_labels,
            binary_stress=args.binary_stress,
            stress_multisyllabic_only=args.stress_multisyllabic_only,
            text_normalization=args.text_normalization,
            max_target_positions=model.config.max_target_positions,
        )
    available_splits = {"train": train_clean_set, "valid": valid_set}
    eval_datasets = {
        split: available_splits[split] for split in args.validation_splits
    }
    trainer = APATrainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=eval_datasets,
        data_collator=DataCollatorWhisperAPA(
            processor,
            score_token_id,
            model.config.max_target_positions,
            args.word_representation,
        ),
        processing_class=processor.feature_extractor,
        compute_metrics=build_compute_metrics(
            args.word_label_names, args.binary_word_label_indices
        ),
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Keep the exact Trainer/PEFT model selected by load_best_model_at_end.
    # Merging creates a different checkpoint representation and makes Stage 2
    # needlessly diverge from the model evaluated by Trainer.
    final_dir = output_dir / "checkpoint-final"
    trainer.model.save_pretrained(final_dir, save_embedding_layers=True)
    processor.save_pretrained(final_dir)
    with (final_dir / "apa_config.json").open("w") as handle:
        json.dump({
            "word_label_names": list(args.word_label_names),
            "word_representation": args.word_representation,
            "utterance_pooling": args.utterance_pooling,
            "utterance_context_layer": args.utterance_context_layer,
            "handcrafted_features": args.handcrafted_features,
            "utterance_representation_dropout": args.utterance_representation_dropout,
            "prosodic_feature_names": list(PROSODIC_FEATURE_NAMES),
            "fluency_feature_names": list(FLUENCY_FEATURE_NAMES),
            "fluency_vad": args.fluency_vad,
            "fluency_vad_threshold": args.fluency_vad_threshold,
            "mixed_transcript_training": args.mixed_transcript_training,
            "train_transcript_mix": list(args.train_transcript_probabilities),
            "train_l2_transcript": args.train_l2_transcript,
            "train_general_transcript": args.train_general_transcript,
            "substitution_loss_weight": args.substitution_loss_weight,
            "asr_view_utterance_loss_weight": args.asr_view_utterance_loss_weight,
            "substitution_weighting": "human_accuracy_linear",
            "binary_word_label_indices": list(args.binary_word_label_indices),
            "normalize_word_labels": args.normalize_word_labels,
            "normalize_utterance_labels": args.normalize_utterance_labels,
            "text_normalization": args.text_normalization,
            "binary_stress": args.binary_stress,
            "stress_multisyllabic_only": args.stress_multisyllabic_only,
            "stress_loss_weight": args.stress_loss_weight,
            "stress_incorrect_weight": args.stress_incorrect_weight,
        }, handle, indent=2)
    print(f"Saved final checkpoint to {final_dir}")



if __name__ == "__main__":
    main()
