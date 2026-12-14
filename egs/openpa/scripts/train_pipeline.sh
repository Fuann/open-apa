#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$script_dir"
. "$script_dir/path.sh"
run_invocation_args=("$@")

# runtime config
stage=0
stop_stage=3
gpu=0
num_workers=8
exp_dir=exp/openpa-small
seed=168
seeds=168,186,681,333,666
seed_sweep=false
full_determinism=true

# data and preprocessing config
dataset=mispeech/speechocean762
word_labels=accuracy,total
normalize_word_labels=false
normalize_utterance_labels=false
text_normalization=multipa

# mixed-transcript training config
mixed_transcript_training=false
train_l2_transcript=references/speechocean762/train/transcripts/whisperx-fuann_faster-whisper-large-v2-sandift-float16-beam5.jsonl
train_general_transcript=references/speechocean762/train/transcripts/whisperx-medium.en-float16-beam5.jsonl
train_l2_asr_model=fuann/faster-whisper-large-v2-sandift
train_general_asr_model=medium.en
train_transcript_mix=0.5,0.3,0.2
substitution_loss_weight=0.5
adaptive_substitution_loss=false
asr_view_utterance_loss_weight=0.6

# model and objective config
base_model=openai/whisper-small
model_load_dtype=auto
head_only=false
lora_scope=all
lora_r=16
lora_alpha=32
lora_dropout=0.05
asr_loss_weight=1.0
mask_score_token_asr_loss=false
word_loss_weight=1.0
word_representation=score-token
utterance_loss_weight=1.0
utterance_context_layer=false
utterance_pooling=mean
handcrafted_features=false
utterance_representation_dropout=0.0
fluency_vad=silero
fluency_vad_threshold=0.5
binary_stress=false
stress_multisyllabic_only=false
stress_loss_weight=1.0
stress_incorrect_weight=1.0

# optimization config
per_device_train_batch_size=64
per_device_eval_batch_size=64
gradient_accumulation_steps=1
num_train_epochs=20
train_steps=
learning_rate=1e-3
warmup_steps=200

# training validation and checkpoint config
validation_data=train
metric_for_best_model=train_apa_macro_pcc
eval_steps=100
save_steps=100
resume_from_checkpoint=

# SpecAugment config
spec_augment=false
mask_time_prob=0.05
mask_time_length=10
mask_time_min_masks=2
mask_feature_prob=0.0
mask_feature_length=10
mask_feature_min_masks=0

# Stage 2 common evaluation config
test_sets=speechocean762,multipa
eval_checkpoint=
eval_split=test
eval_fp16=true
eval_asr_backend=whisperx

# shared ASR decoding config (Stages 0 and 2)
asr_model=medium.en,large-v3
asr_device=cuda:0
asr_compute_type=float16
asr_beam_size=5
asr_batch_size=16

# shared evaluation cache config
speechocean_cache_dir=data/speechocean762
multipa_cache_dir=data/multipa
charsiu_hf_cache_dir=.cache/huggingface/hub

# SpeechOcean762 evaluation config
speechocean_conditions=close,open
speechocean_transcript_source=
speechocean_transcript_split=test
speechocean_word_alignment=levenshtein #levenshtein, charsiu
speechocean_charsiu_model=charsiu/en_w2v2_fc_10ms

# MultiPA evaluation config
multipa_word_output=total
multipa_transcript_source=
multipa_transcript_split=test
multipa_max_samples=

# YouTube PathBench evaluation config
youtube_conditions=both
youtube_root=data/youtube/raw
youtube_manifest_root=data/youtube/pathbench
youtube_asr_cache_dir=data/youtube
youtube_batch_size=32
youtube_max_samples=

GREEN='\033[0;32m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
NC='\033[0m'

usage() {
    echo "Usage: $0 [options]"
    echo
    echo "Runtime:"
    echo "  --stage N                         first stage (default: $stage)"
    echo "  --stop-stage N                    last stage (default: $stop_stage)"
    echo "  --exp-dir DIR                     experiment directory (default: $exp_dir)"
    echo "  --gpu ID                          CUDA device ID (default: $gpu)"
    echo "  --num-workers N                   data-loader workers (default: $num_workers)"
    echo "  --seed N                          training and DataLoader seed (default: $seed)"
    echo "  --seeds LIST                      seed sweep (default: $seeds)"
    echo "  --seed-sweep BOOL                 orchestrate seed sweep (default: $seed_sweep)"
    echo "  --full-determinism BOOL           deterministic mode (default: $full_determinism)"
    echo
    echo "Data and preprocessing:"
    echo "  --dataset DATASET                 training dataset (default: $dataset)"
    echo "  --word-labels LABELS              word targets (default: $word_labels)"
    echo "  --normalize-word-labels BOOL      divide word labels by 10 (default: $normalize_word_labels)"
    echo "  --normalize-utterance-labels BOOL divide utterance labels by 10 (default: $normalize_utterance_labels)"
    echo "  --text-normalization MODE         none or multipa (default: $text_normalization)"
    echo
    echo "Mixed-transcript training:"
    echo "  --mixed-transcript-training BOOL  sample transcript views (default: $mixed_transcript_training)"
    echo "  --train-l2-transcript PATH        L2-ASR JSONL (default: $train_l2_transcript)"
    echo "  --train-general-transcript PATH   general-ASR JSONL (default: $train_general_transcript)"
    echo "  --train-l2-asr-model MODEL        L2 WhisperX model (default: $train_l2_asr_model)"
    echo "  --train-general-asr-model MODEL   general WhisperX model (default: $train_general_asr_model)"
    echo "  --train-transcript-mix MIX        GT,L2,general probabilities (default: $train_transcript_mix)"
    echo "  --substitution-loss-weight VALUE  substitution weight (default: $substitution_loss_weight)"
    echo "  --adaptive-substitution-loss BOOL adaptive weighting (default: $adaptive_substitution_loss)"
    echo "  --asr-view-utterance-loss-weight W  ASR-view weight (default: $asr_view_utterance_loss_weight)"
    echo
    echo "Model and objective:"
    echo "  --base-model MODEL                Whisper model (default: $base_model)"
    echo "  --model-load-dtype DTYPE          auto, float32, or float16 (default: $model_load_dtype)"
    echo "  --head-only BOOL                  train APA heads only (default: $head_only)"
    echo "  --lora-scope SCOPE                all or decoder (default: $lora_scope)"
    echo "  --lora-r N                        LoRA rank (default: $lora_r)"
    echo "  --lora-alpha N                    LoRA scaling alpha (default: $lora_alpha)"
    echo "  --lora-dropout PROB               LoRA dropout (default: $lora_dropout)"
    echo "  --asr-loss-weight WEIGHT          ASR loss weight (default: $asr_loss_weight)"
    echo "  --mask-score-token-asr-loss BOOL  mask <score> ASR CE (default: $mask_score_token_asr_loss)"
    echo "  --word-loss-weight WEIGHT         word loss weight (default: $word_loss_weight)"
    echo "  --word-representation MODE        score-token, bpe-mean, or bpe-last (default: $word_representation)"
    echo "  --utterance-loss-weight WEIGHT    utterance loss weight (default: $utterance_loss_weight)"
    echo "  --utterance-context-layer BOOL    bidirectional context (default: $utterance_context_layer)"
    echo "  --utterance-pooling MODE          mean/attention/aspect-attention (default: $utterance_pooling)"
    echo "  --handcrafted-features BOOL       handcrafted fusion (default: $handcrafted_features)"
    echo "  --utterance-representation-dropout P  representation dropout (default: $utterance_representation_dropout)"
    echo "  --fluency-vad METHOD              energy or silero (default: $fluency_vad)"
    echo "  --fluency-vad-threshold VALUE     VAD threshold (default: $fluency_vad_threshold)"
    echo "  --binary-stress BOOL              BCE stress (default: $binary_stress)"
    echo "  --stress-multisyllabic-only BOOL  multisyllabic loss only (default: $stress_multisyllabic_only)"
    echo "  --stress-loss-weight WEIGHT       stress loss weight (default: $stress_loss_weight)"
    echo "  --stress-incorrect-weight WEIGHT  incorrect-stress weight (default: $stress_incorrect_weight)"
    echo
    echo "Optimization:"
    echo "  --per-device-train-batch-size N   train batch size (default: $per_device_train_batch_size)"
    echo "  --per-device-eval-batch-size N    eval batch size (default: $per_device_eval_batch_size)"
    echo "  --gradient-accumulation-steps N   accumulation steps (default: $gradient_accumulation_steps)"
    echo "  --learning-rate RATE              learning rate (default: $learning_rate)"
    echo "  --num-train-epochs EPOCHS         training epochs (default: $num_train_epochs)"
    echo "  --train-steps STEPS               override epochs (default: unset)"
    echo "  --warmup-steps STEPS              warmup steps (default: $warmup_steps)"
    echo
    echo "Validation and checkpoints:"
    echo "  --eval-steps STEPS                evaluation interval (default: $eval_steps)"
    echo "  --save-steps STEPS                checkpoint interval (default: $save_steps)"
    echo "  --metric-for-best-model METRIC    selection metric (default: $metric_for_best_model)"
    echo "  --validation-data SPLITS          train/valid/both (default: $validation_data)"
    echo "  --resume-from-checkpoint PATH     checkpoint (default: unset)"
    echo
    echo "SpecAugment:"
    echo "  --spec-augment BOOL               enable SpecAugment (default: $spec_augment)"
    echo "  --mask-time-prob PROB             time mask probability (default: $mask_time_prob)"
    echo "  --mask-time-length N              time mask length (default: $mask_time_length)"
    echo "  --mask-time-min-masks N           minimum time masks (default: $mask_time_min_masks)"
    echo "  --mask-feature-prob PROB          feature mask probability (default: $mask_feature_prob)"
    echo "  --mask-feature-length N           feature mask length (default: $mask_feature_length)"
    echo "  --mask-feature-min-masks N        minimum feature masks (default: $mask_feature_min_masks)"
    echo
    echo "Stage 2 evaluation:"
    echo "  --test-sets SETS                  evaluation sets (default: $test_sets)"
    echo "  --eval-checkpoint PATH            Stage 2 model (default: EXP/checkpoint-final)"
    echo "  --eval-split SPLIT                dataset split (default: $eval_split)"
    echo "  --eval-fp16 true|false            Trainer FP16 (default: $eval_fp16)"
    echo "  --eval-asr-backend BACKEND        ASR backend (default: $eval_asr_backend)"
    echo
    echo "Shared ASR decoding (Stages 0 and 2):"
    echo "  --asr-model MODELS                comma-separated models (default: $asr_model)"
    echo "  --asr-batch-size N                ASR batch size (default: $asr_batch_size)"
    echo "  --asr-device DEVICE               ASR device (default: $asr_device)"
    echo "  --asr-compute-type TYPE           compute type (default: $asr_compute_type)"
    echo "  --asr-beam-size N                 beam size (default: $asr_beam_size)"
    echo
    echo "Evaluation data cache:"
    echo "  --speechocean-cache-dir DIR       cache root (default: $speechocean_cache_dir)"
    echo "  --multipa-cache-dir DIR           cache root (default: $multipa_cache_dir)"
    echo "  --charsiu-hf-cache-dir DIR        model cache (default: $charsiu_hf_cache_dir)"
    echo
    echo "SpeechOcean762 evaluation:"
    echo "  --speechocean-conditions MODES    conditions (default: $speechocean_conditions)"
    echo "  --speechocean-transcript-source SRC transcript source (default: generated)"
    echo "  --speechocean-transcript-split SPLIT source split (default: $speechocean_transcript_split)"
    echo "  --speechocean-word-alignment MODE alignment (default: $speechocean_word_alignment)"
    echo "  --speechocean-charsiu-model MODEL model (default: $speechocean_charsiu_model)"
    echo
    echo "MultiPA evaluation:"
    echo "  --multipa-word-output LABEL       accuracy or total (default: $multipa_word_output)"
    echo "  --multipa-transcript-source SRC   transcript source (default: generated)"
    echo "  --multipa-transcript-split SPLIT  source split (default: $multipa_transcript_split)"
    echo "  --multipa-max-samples N           sample limit (default: unset)"
    echo
    echo "YouTube PathBench evaluation:"
    echo "  --youtube-conditions MODES        conditions (default: $youtube_conditions)"
    echo "  --youtube-root DIR                audio root (default: $youtube_root)"
    echo "  --youtube-manifest-root DIR       manifest root (default: $youtube_manifest_root)"
    echo "  --youtube-asr-cache-dir DIR       ASR cache (default: $youtube_asr_cache_dir)"
    echo "  --youtube-batch-size N            inference batch size (default: $youtube_batch_size)"
    echo "  --youtube-max-samples N           sample limit (default: unset)"
    echo
    echo "Stages:"
    echo "  0  Prepare reusable L2/general ASR train transcripts when enabled"
    echo "  1  Train on the full train split"
    echo "  2  Evaluate selected test sets (default: SpeechOcean762 + MultiPA)"
    echo "  3  Report test PCC mean ± std across training seeds"
}

help_message="$(usage)"
. ./parse_options.sh || exit 1

if [[ $# -ne 0 ]]; then
    echo -e "${RED}Unexpected positional arguments: $*${NC}" >&2
    exit 2
fi

if ! [[ "$stage" =~ ^-?[0-9]+$ && "$stop_stage" =~ ^-?[0-9]+$ ]]; then
    echo -e "${RED}stage and stop_stage must be integers.${NC}" >&2
    exit 2
fi

if (( stage > stop_stage )); then
    echo -e "${RED}stage ($stage) cannot exceed stop_stage ($stop_stage).${NC}" >&2
    exit 2
fi
if ! [[ "$seed" =~ ^[0-9]+$ ]]; then
    echo -e "${RED}--seed must be a non-negative integer.${NC}" >&2
    exit 2
fi
if [[ "$seed_sweep" != "true" && "$seed_sweep" != "false" ]]; then
    echo -e "${RED}--seed-sweep must be true or false.${NC}" >&2
    exit 2
fi
if [[ "$full_determinism" != "true" && "$full_determinism" != "false" ]]; then
    echo -e "${RED}--full-determinism must be true or false.${NC}" >&2
    exit 2
fi
if [[ "$lora_scope" != "all" && "$lora_scope" != "decoder" ]]; then
    echo -e "${RED}--lora-scope must be all or decoder.${NC}" >&2
    exit 2
fi
if [[ "$model_load_dtype" != "auto" && "$model_load_dtype" != "float32" && "$model_load_dtype" != "float16" ]]; then
    echo -e "${RED}--model-load-dtype must be auto, float32, or float16.${NC}" >&2
    exit 2
fi
if [[ "$utterance_pooling" != "mean" && "$utterance_pooling" != "attention" && "$utterance_pooling" != "aspect-attention" ]]; then
    echo -e "${RED}--utterance-pooling must be mean, attention, or aspect-attention.${NC}" >&2
    exit 2
fi
if [[ "$utterance_context_layer" != "true" && "$utterance_context_layer" != "false" ]]; then
    echo -e "${RED}--utterance-context-layer must be true or false.${NC}" >&2
    exit 2
fi
if [[ "$word_representation" != "score-token" && "$word_representation" != "bpe-mean" && "$word_representation" != "bpe-last" ]]; then
    echo -e "${RED}--word-representation must be score-token, bpe-mean, or bpe-last.${NC}" >&2
    exit 2
fi
if [[ "$handcrafted_features" != "true" && "$handcrafted_features" != "false" ]]; then
    echo -e "${RED}--handcrafted-features must be true or false.${NC}" >&2
    exit 2
fi
if ! awk -v value="$utterance_representation_dropout" \
    'BEGIN { exit !(value >= 0 && value < 1) }'; then
    echo -e "${RED}--utterance-representation-dropout must be in [0, 1).${NC}" >&2
    exit 2
fi
if ! awk -v value="$asr_view_utterance_loss_weight" 'BEGIN { exit !(value >= 0) }'; then
    echo -e "${RED}--asr-view-utterance-loss-weight must be non-negative.${NC}" >&2
    exit 2
fi
if [[ "$fluency_vad" != "energy" && "$fluency_vad" != "silero" ]]; then
    echo -e "${RED}--fluency-vad must be energy or silero.${NC}" >&2
    exit 2
fi
if ! awk -v value="$fluency_vad_threshold" 'BEGIN { exit !(value >= 0 && value <= 1) }'; then
    echo -e "${RED}--fluency-vad-threshold must be between 0 and 1.${NC}" >&2
    exit 2
fi
asr_backend_for_model() {
    local model_name=${1,,}
    if [[ "$model_name" == *qwen3-asr* ]]; then
        echo qwen3-asr
    elif [[ "$model_name" == *ft* ]]; then
        echo whisperx
    else
        echo faster-whisper
    fi
}
validation_data="${validation_data//[[:space:]]/}"
if [[ "$validation_data" != "train" && "$validation_data" != "valid" && "$validation_data" != "train,valid" && "$validation_data" != "valid,train" ]]; then
    echo -e "${RED}--validation-data must be train, valid, or train,valid.${NC}" >&2
    exit 2
fi

if [[ "$seed_sweep" == "true" ]]; then
    normalized_seeds=${seeds//[[:space:]]/}
    [[ -n "$normalized_seeds" ]] || { echo "--seeds must not be empty" >&2; exit 2; }
    IFS=',' read -r -a sweep_seeds <<< "$normalized_seeds"
    declare -A seen_seeds=()
    seed_summary_args=()
    first_seed=${sweep_seeds[0]}

    evaluation_is_complete() {
        local directory=$1
        [[ -d "$directory/checkpoint-final" ]] || return 1
        (( stop_stage >= 2 )) || return 0
        local selected=${test_sets//[[:space:]]/}
        [[ "$selected" != "both" ]] || selected=speechocean762,multipa
        [[ "$selected" != "all" ]] || selected=speechocean762,multipa,youtube
        IFS=',' read -r -a selected_sets <<< "$selected"
        for selected_set in "${selected_sets[@]}"; do
            find "$directory/evaluation/$selected_set" -name results.json -print -quit \
                2>/dev/null | grep -q . || return 1
        done
    }

    if (( stop_stage < 1 )); then
        exec bash scripts/train_pipeline.sh "${run_invocation_args[@]}" \
            --seed-sweep false --seed "$first_seed"
    fi
    if [[ -n "$eval_checkpoint" ]]; then
        echo -e "${RED}--eval-checkpoint cannot be shared across a seed sweep.${NC}" >&2
        echo -e "${YELLOW}Use per-seed defaults, or pass --seed-sweep false.${NC}" >&2
        exit 2
    fi

    for sweep_index in "${!sweep_seeds[@]}"; do
        sweep_seed=${sweep_seeds[$sweep_index]}
        [[ "$sweep_seed" =~ ^[0-9]+$ ]] || {
            echo -e "${RED}Invalid seed in --seeds: $sweep_seed${NC}" >&2; exit 2;
        }
        [[ -z "${seen_seeds[$sweep_seed]+set}" ]] || {
            echo -e "${RED}Duplicate seed in --seeds: $sweep_seed${NC}" >&2; exit 2;
        }
        seen_seeds[$sweep_seed]=1
        sweep_exp_dir=$exp_dir/$sweep_index
        seed_summary_args+=(--experiment "${sweep_seed}=${sweep_exp_dir}")

        if evaluation_is_complete "$sweep_exp_dir"; then
            echo -e "${YELLOW}Seed ${sweep_seed}: completed outputs found; skipping.${NC}"
            continue
        fi
        child_stage=$stage
        if (( child_stage <= 1 )) && [[ -d "$sweep_exp_dir/checkpoint-final" ]]; then
            if (( stop_stage >= 2 )); then
                child_stage=2
                echo -e "${YELLOW}Seed ${sweep_seed}: reusing checkpoint; evaluation only.${NC}"
            else
                echo -e "${YELLOW}Seed ${sweep_seed}: checkpoint exists; skipping.${NC}"
                continue
            fi
        fi
        echo -e "${GREEN}Seed ${sweep_seed}: ${sweep_exp_dir}${NC}"
        bash scripts/train_pipeline.sh "${run_invocation_args[@]}" \
            --seed-sweep false --seed "$sweep_seed" --exp-dir "$sweep_exp_dir" \
            --stage "$child_stage"
    done

    if (( stage <= 3 && stop_stage >= 3 )); then
        python src/summarize_seed_results.py \
            "${seed_summary_args[@]}" \
            --test-sets "$test_sets" \
            --output-dir "$exp_dir/evaluation"
    fi
    echo -e "${GREEN}Finished seed sweep: ${normalized_seeds}.${NC}"
    exit 0
fi

resume_args=()
if [[ -n "$resume_from_checkpoint" ]]; then
    resume_args=(--resume-from-checkpoint "$resume_from_checkpoint")
fi

determinism_args=(--no-full-determinism)
determinism_env=()
if [[ "$full_determinism" == "true" ]]; then
    determinism_args=(--full-determinism)
    determinism_env=(
        "PYTHONHASHSEED=$seed"
        "CUBLAS_WORKSPACE_CONFIG=:4096:8"
    )
fi

if (( stage <= 0 && stop_stage >= 0 )) && [[ "$mixed_transcript_training" == "true" ]]; then
    echo -e "${GREEN}Stage 0: Prepare mixed-training ASR transcripts${NC}"
    # Use one decoding implementation for every mixed-training ASR view.  The
    # evaluation backend remains independently selectable with
    # --eval-asr-backend.
    train_l2_asr_backend=whisperx
    train_general_asr_backend=whisperx
    echo -e "${YELLOW}L2 ASR: ${train_l2_asr_backend} ${train_l2_asr_model}${NC}"
    env "${determinism_env[@]}" CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 \
    python src/prepare_speechocean_transcripts.py \
        --dataset "$dataset" \
        --split train \
        --output "$train_l2_transcript" \
        --model "$train_l2_asr_model" \
        --backend "$train_l2_asr_backend" \
        --device "$asr_device" \
        --compute-type "$asr_compute_type" \
        --beam-size "$asr_beam_size" \
        --batch-size "$asr_batch_size"
    echo -e "${YELLOW}General ASR: ${train_general_asr_backend} ${train_general_asr_model}${NC}"
    env "${determinism_env[@]}" CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 \
    python src/prepare_speechocean_transcripts.py \
        --dataset "$dataset" \
        --split train \
        --output "$train_general_transcript" \
        --model "$train_general_asr_model" \
        --backend "$train_general_asr_backend" \
        --device "$asr_device" \
        --compute-type "$asr_compute_type" \
        --beam-size "$asr_beam_size" \
        --batch-size "$asr_batch_size"
    echo
fi

if (( stage <= 1 && stop_stage >= 1 )); then
    if [[ "$mixed_transcript_training" == "true" ]]; then
        missing_transcripts=()
        [[ -f "$train_l2_transcript" ]] || missing_transcripts+=("$train_l2_transcript")
        [[ -f "$train_general_transcript" ]] || missing_transcripts+=("$train_general_transcript")
        if (( ${#missing_transcripts[@]} > 0 )); then
            echo -e "${RED}Mixed-training transcript files are missing:${NC}" >&2
            printf '  %s\n' "${missing_transcripts[@]}" >&2
            echo -e "${YELLOW}Run with --stage 0 so they are generated before training.${NC}" >&2
            exit 1
        fi
    fi
    echo -e "${GREEN}Stage 1: Train on the full SpeechOcean762 train split${NC}"
    echo -e "${YELLOW}Best checkpoint is selected by eval_${metric_for_best_model}.${NC}"
    mkdir -p "$exp_dir"

    train_length_args=(--num-train-epochs "$num_train_epochs")
    if [[ -n "${train_steps:-}" ]]; then
        train_length_args=(--max-steps "$train_steps")
    fi
    score_mask_args=(--no-mask-score-token-asr-loss)
    if [[ "$mask_score_token_asr_loss" == "true" ]]; then
        score_mask_args=(--mask-score-token-asr-loss)
    fi
    utterance_context_args=(--no-utterance-context-layer)
    if [[ "$utterance_context_layer" == "true" ]]; then
        utterance_context_args=(--utterance-context-layer)
    fi
    handcrafted_feature_args=(--no-handcrafted-features)
    if [[ "$handcrafted_features" == "true" ]]; then
        handcrafted_feature_args=(--handcrafted-features)
    fi
    training_mode_args=()
    if [[ "$head_only" == "true" ]]; then
        training_mode_args=(--no-lora --head-only --no-gradient-checkpointing)
    fi
    spec_augment_args=(--no-spec-augment)
    if [[ "$spec_augment" == "true" ]]; then
        spec_augment_args=(--spec-augment)
    fi
    mixed_transcript_args=(--no-mixed-transcript-training)
    if [[ "$mixed_transcript_training" == "true" ]]; then
        mixed_transcript_args=(--mixed-transcript-training)
    fi
    substitution_weighting_args=(--no-adaptive-substitution-loss)
    if [[ "$adaptive_substitution_loss" == "true" ]]; then
        substitution_weighting_args=(--adaptive-substitution-loss)
    fi
    stress_args=()
    if [[ "$binary_stress" == "true" ]]; then
        stress_args+=(--binary-stress)
    fi
    if [[ "$normalize_word_labels" == "true" ]]; then
        stress_args+=(--normalize-word-labels)
    fi
    if [[ "$normalize_utterance_labels" == "true" ]]; then
        stress_args+=(--normalize-utterance-labels)
    fi
    if [[ "$stress_multisyllabic_only" == "true" ]]; then
        stress_args+=(--stress-multisyllabic-only)
    fi

    env "${determinism_env[@]}" CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 \
    python src/train.py \
        --base-model "$base_model" \
        --model-load-dtype "$model_load_dtype" \
        --dataset "$dataset" \
        --output-dir "$exp_dir" \
        --seed "$seed" \
        "${determinism_args[@]}" \
        --per-device-train-batch-size "$per_device_train_batch_size" \
        --per-device-eval-batch-size "$per_device_eval_batch_size" \
        --gradient-accumulation-steps "$gradient_accumulation_steps" \
        "${train_length_args[@]}" \
        --eval-steps "$eval_steps" \
        --save-steps "$save_steps" \
        --learning-rate "$learning_rate" \
        --warmup-steps "$warmup_steps" \
        --asr-loss-weight "$asr_loss_weight" \
        "${score_mask_args[@]}" \
        "${training_mode_args[@]}" \
        --word-loss-weight "$word_loss_weight" \
        --word-representation "$word_representation" \
        --word-labels "$word_labels" \
        --text-normalization "$text_normalization" \
        "${mixed_transcript_args[@]}" \
        --train-l2-transcript "$train_l2_transcript" \
        --train-general-transcript "$train_general_transcript" \
        --train-transcript-mix "$train_transcript_mix" \
        --substitution-loss-weight "$substitution_loss_weight" \
        --asr-view-utterance-loss-weight "$asr_view_utterance_loss_weight" \
        "${substitution_weighting_args[@]}" \
        --lora-scope "$lora_scope" \
        --lora-r "$lora_r" \
        --lora-alpha "$lora_alpha" \
        --lora-dropout "$lora_dropout" \
        --stress-loss-weight "$stress_loss_weight" \
        --stress-incorrect-weight "$stress_incorrect_weight" \
        "${stress_args[@]}" \
        --utterance-loss-weight "$utterance_loss_weight" \
        "${utterance_context_args[@]}" \
        --utterance-pooling "$utterance_pooling" \
        "${handcrafted_feature_args[@]}" \
        --utterance-representation-dropout "$utterance_representation_dropout" \
        --fluency-vad "$fluency_vad" \
        --fluency-vad-threshold "$fluency_vad_threshold" \
        --metric-for-best-model "$metric_for_best_model" \
        --validation-data "$validation_data" \
        --num-workers "$num_workers" \
        "${spec_augment_args[@]}" \
        --mask-time-prob "$mask_time_prob" \
        --mask-time-length "$mask_time_length" \
        --mask-time-min-masks "$mask_time_min_masks" \
        --mask-feature-prob "$mask_feature_prob" \
        --mask-feature-length "$mask_feature_length" \
        --mask-feature-min-masks "$mask_feature_min_masks" \
        "${resume_args[@]}"
    echo

fi

if (( stage <= 2 && stop_stage >= 2 )); then
    echo -e "${GREEN}Stage 2: Evaluate saved checkpoint on test sets${NC}"
    [[ -n "$eval_checkpoint" ]] || eval_checkpoint="$exp_dir/checkpoint-final"

    if [[ ! -d "$eval_checkpoint" ]]; then
        echo -e "${RED}Evaluation checkpoint not found: $eval_checkpoint${NC}" >&2
        echo -e "${YELLOW}Run Stage 1 first or pass --eval-checkpoint PATH.${NC}" >&2
        exit 1
    fi
    if [[ "$eval_fp16" != "true" && "$eval_fp16" != "false" ]]; then
        echo -e "${RED}--eval-fp16 must be true or false.${NC}" >&2
        exit 2
    fi
    if [[ "$eval_asr_backend" != "auto" && "$eval_asr_backend" != "whisperx" && "$eval_asr_backend" != "faster-whisper" && "$eval_asr_backend" != "qwen3-asr" ]]; then
        echo -e "${RED}--eval-asr-backend must be auto, whisperx, faster-whisper, or qwen3-asr.${NC}" >&2
        exit 2
    fi
    if [[ "$multipa_word_output" != "accuracy" && "$multipa_word_output" != "total" ]]; then
        echo -e "${RED}--multipa-word-output must be accuracy or total.${NC}" >&2
        exit 2
    fi
    youtube_conditions="${youtube_conditions//[[:space:]]/}"
    if [[ "$youtube_conditions" != "reference_text" && "$youtube_conditions" != "reference_free" && "$youtube_conditions" != "both" ]]; then
        echo -e "${RED}--youtube-conditions must be reference_text, reference_free, or both.${NC}" >&2
        exit 2
    fi
    if ! [[ "$youtube_batch_size" =~ ^[1-9][0-9]*$ ]]; then
        echo -e "${RED}--youtube-batch-size must be a positive integer.${NC}" >&2
        exit 2
    fi
    if [[ -n "$youtube_max_samples" ]] && ! [[ "$youtube_max_samples" =~ ^[1-9][0-9]*$ ]]; then
        echo -e "${RED}--youtube-max-samples must be a positive integer.${NC}" >&2
        exit 2
    fi

    echo -e "${YELLOW}Checkpoint: $eval_checkpoint${NC}"

    eval_precision_args=(--no-fp16)
    if [[ "$eval_fp16" == "true" ]]; then
        eval_precision_args=(--fp16)
    fi

    multipa_limit_args=()
    [[ -z "$multipa_max_samples" ]] || multipa_limit_args=(--multipa-max-samples "$multipa_max_samples")
    youtube_limit_args=()
    [[ -z "$youtube_max_samples" ]] || youtube_limit_args=(--youtube-max-samples "$youtube_max_samples")

    run_stage2_evaluation() {
        local eval_asr_model=$1
        local eval_asr_backend=$2
        local eval_asr_batch_size=$3
        local eval_conditions=$4
        local eval_speechocean_source=$5
        local eval_multipa_source=$6
        if [[ -z $eval_speechocean_source ]]; then
            eval_speechocean_source=$(openpa_reference_transcript \
                speechocean762 "$eval_asr_backend" "$eval_asr_model" \
                "$asr_compute_type" "$asr_beam_size" || true)
        fi
        if [[ -z $eval_multipa_source ]]; then
            eval_multipa_source=$(openpa_reference_transcript \
                multipa "$eval_asr_backend" "$eval_asr_model" \
                "$asr_compute_type" "$asr_beam_size" || true)
        fi
        echo -e "${YELLOW}Open ASR: ${eval_asr_backend} ${eval_asr_model}${NC}"
        echo "SpeechOcean762 transcript: ${eval_speechocean_source:-generated}"
        echo "MultiPA transcript: ${eval_multipa_source:-generated}"
        env "${determinism_env[@]}" CUDA_VISIBLE_DEVICES="$gpu" \
        PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 \
        python src/evaluate.py \
        --checkpoint "$eval_checkpoint" \
        --seed "$seed" \
        "${determinism_args[@]}" \
        --test-sets "$test_sets" \
        --dataset "$dataset" \
        --split "$eval_split" \
        --speechocean-conditions "$eval_conditions" \
        --speechocean-cache-dir "$speechocean_cache_dir" \
        --speechocean-transcript-source "$eval_speechocean_source" \
        --speechocean-transcript-split "$speechocean_transcript_split" \
        --speechocean-asr-model "$eval_asr_model" \
        --speechocean-asr-backend "$eval_asr_backend" \
        --speechocean-asr-batch-size "$eval_asr_batch_size" \
        --speechocean-asr-device "$asr_device" \
        --speechocean-asr-compute-type "$asr_compute_type" \
        --speechocean-asr-beam-size "$asr_beam_size" \
        --speechocean-word-alignment "$speechocean_word_alignment" \
        --speechocean-charsiu-model "$speechocean_charsiu_model" \
        --speechocean-charsiu-device "$asr_device" \
        --speechocean-charsiu-model-cache-dir "$charsiu_hf_cache_dir" \
        --multipa-cache-dir "$multipa_cache_dir" \
        --multipa-word-output "$multipa_word_output" \
        --multipa-transcript-source "$eval_multipa_source" \
        --multipa-transcript-split "$multipa_transcript_split" \
        --per-device-eval-batch-size "$per_device_eval_batch_size" \
        --num-workers "$num_workers" \
        --multipa-asr-model "$eval_asr_model" \
        --multipa-asr-backend "$eval_asr_backend" \
        --multipa-asr-batch-size "$eval_asr_batch_size" \
        --multipa-asr-device "$asr_device" \
        --multipa-asr-compute-type "$asr_compute_type" \
        --multipa-asr-beam-size "$asr_beam_size" \
        "${multipa_limit_args[@]}" \
        --youtube-conditions "$youtube_conditions" \
        --youtube-root "$youtube_root" \
        --youtube-manifest-root "$youtube_manifest_root" \
        --youtube-asr-cache-dir "$youtube_asr_cache_dir" \
        --youtube-batch-size "$youtube_batch_size" \
        --youtube-asr-model "$eval_asr_model" \
        --youtube-asr-backend "$eval_asr_backend" \
        --youtube-asr-batch-size "$eval_asr_batch_size" \
        --youtube-asr-device "$asr_device" \
        --youtube-asr-compute-type "$asr_compute_type" \
        --youtube-asr-beam-size "$asr_beam_size" \
        "${youtube_limit_args[@]}" \
        "${eval_precision_args[@]}"
    }

    IFS=',' read -r -a evaluation_asr_models <<< "$asr_model"
    evaluated_asr_count=0
    for evaluation_asr_model in "${evaluation_asr_models[@]}"; do
        evaluation_asr_model="${evaluation_asr_model#"${evaluation_asr_model%%[![:space:]]*}"}"
        evaluation_asr_model="${evaluation_asr_model%"${evaluation_asr_model##*[![:space:]]}"}"
        [[ -n "$evaluation_asr_model" ]] || continue

        if [[ "$eval_asr_backend" == "auto" ]]; then
            evaluation_asr_backend=$(asr_backend_for_model "$evaluation_asr_model")
        else
            evaluation_asr_backend=$eval_asr_backend
        fi

        if (( evaluated_asr_count == 0 )); then
            run_stage2_evaluation \
                "$evaluation_asr_model" "$evaluation_asr_backend" "$asr_batch_size" \
                "$speechocean_conditions" \
                "$speechocean_transcript_source" "$multipa_transcript_source"
        else
            run_stage2_evaluation \
                "$evaluation_asr_model" "$evaluation_asr_backend" "$asr_batch_size" \
                open "" ""
        fi
        ((evaluated_asr_count += 1))
    done
    if (( evaluated_asr_count == 0 )); then
        echo -e "${RED}--asr-model must contain at least one model.${NC}" >&2
        exit 2
    fi
    echo
fi

echo -e "${GREEN}Finished stages ${stage} through ${stop_stage}.${NC}"
