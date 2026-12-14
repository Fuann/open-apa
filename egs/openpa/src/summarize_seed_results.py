#!/usr/bin/env python3
"""Aggregate PCC metrics into one clear report per evaluation test set."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        action="append",
        required=True,
        metavar="SEED=DIR",
        help="Seed and experiment directory; repeat once per seed",
    )
    output_group = parser.add_mutually_exclusive_group(required=True)
    output_group.add_argument(
        "--output-dir",
        help="Evaluation root; writes TEST_SET/seed_summary.{json,md}",
    )
    output_group.add_argument(
        "--output",
        help="Legacy path for one combined JSON summary",
    )
    parser.add_argument(
        "--test-sets",
        default="speechocean762,multipa",
        help="Comma-separated evaluation directories, or both/all",
    )
    return parser.parse_args()


def flatten_pcc(value, prefix=""):
    """Yield stable metric paths for every finite numeric PCC leaf."""
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}/{key}" if prefix else key
            yield from flatten_pcc(child, child_prefix)
    elif prefix.lower().endswith("pcc") and isinstance(value, (int, float)):
        numeric = float(value)
        if math.isfinite(numeric):
            yield prefix, numeric


def parse_test_sets(value):
    selected = []
    for name in value.replace(" ", "").split(","):
        if name == "both":
            names = ("speechocean762", "multipa")
        elif name == "all":
            names = ("speechocean762", "multipa", "torgo", "youtube")
        elif name in {"speechocean762", "multipa", "torgo", "youtube"}:
            names = (name,)
        else:
            raise ValueError(f"Unknown test set in --test-sets: {name!r}")
        for selected_name in names:
            if selected_name not in selected:
                selected.append(selected_name)
    return tuple(selected)


def collect_experiment(seed, experiment_dir, test_sets):
    evaluation_dir = Path(experiment_dir) / "evaluation"
    if not evaluation_dir.is_dir():
        raise FileNotFoundError(
            f"Seed {seed} has no evaluation directory: {evaluation_dir}"
        )
    metrics = {}
    result_files = (
        result_file
        for test_set in test_sets
        for result_file in (evaluation_dir / test_set).rglob("results.json")
    )
    for result_file in sorted(result_files):
        relative = result_file.relative_to(evaluation_dir).as_posix()
        with result_file.open(encoding="utf-8") as handle:
            result = json.load(handle)
        for metric, value in flatten_pcc(result):
            metrics[f"{relative}/{metric}"] = value
    if not metrics:
        raise ValueError(f"Seed {seed} has no PCC metrics under {evaluation_dir}")
    return metrics


def summarize(experiments, test_sets):
    values = defaultdict(dict)
    for seed, directory in experiments:
        for metric, value in collect_experiment(seed, directory, test_sets).items():
            values[metric][seed] = value

    requested_seeds = [seed for seed, _ in experiments]
    summary = {}
    for metric, by_seed in sorted(values.items()):
        ordered = [by_seed[seed] for seed in requested_seeds if seed in by_seed]
        summary[metric] = {
            "mean": float(np.mean(ordered)),
            "std": float(np.std(ordered, ddof=0)),
            "num_seeds": len(ordered),
            "values": {
                seed: by_seed[seed] for seed in requested_seeds if seed in by_seed
            },
            "missing_seeds": [seed for seed in requested_seeds if seed not in by_seed],
        }
    return summary


def display_metric(metric, test_set):
    parts = metric.removeprefix(f"{test_set}/").split("/")
    parts = [part for part in parts if part != "results.json"]
    return " / ".join(parts[:-1]) or "default", parts[-1]


def metric_label(name):
    """Turn internal metric keys into compact table labels."""
    for prefix in (
        "close_test_",
        "open_test_",
        "multipa_",
        "torgo_",
        "youtube_",
    ):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    words = name.split("_")
    replacements = {"apa": "APA", "pcc": "PCC", "asr": "ASR"}
    return " ".join(replacements.get(word, word.capitalize()) for word in words)


def metric_order(item):
    """Keep the human report in macro, word, then utterance order."""
    name = item[0]
    normalized = name.removeprefix("close_test_").removeprefix("open_test_")
    normalized = normalized.removeprefix("multipa_")
    if normalized == "apa_macro_pcc":
        return (0, normalized)
    if normalized.startswith("word_"):
        return (1, normalized)
    if normalized.startswith("utterance_"):
        return (2, normalized)
    return (3, normalized)


def test_set_label(test_set):
    return {
        "speechocean762": "SpeechOcean762",
        "multipa": "MultiPA",
        "torgo": "TORGO",
        "youtube": "YouTube",
    }.get(test_set, test_set)


def transcript_label(value):
    prefix = "faster-whisper-"
    suffix = "-float16-beam5"
    if value.startswith(prefix):
        value = value[len(prefix) :]
    if value.endswith(suffix):
        value = value[: -len(suffix)]
    return f"Whisper {value}"


def setting_label(setting):
    parts = setting.split(" / ")
    if parts[:2] == ["close", "test"]:
        return "Close condition · Transcript: ground truth"
    if parts and parts[0] == "open":
        transcript = transcript_label(parts[1]) if len(parts) > 1 else "unknown"
        alignment = f" · Alignment: {parts[2]}" if len(parts) > 2 else ""
        return f"Open condition · Transcript: {transcript}{alignment}"
    if parts and parts[0].startswith("faster-whisper-"):
        return f"Transcript: {transcript_label(parts[0])}"
    return setting


def metrics_for_test_set(metrics, test_set):
    """Nest a flat metric map by condition/ASR setting for one test set."""
    settings = defaultdict(dict)
    for metric, result in metrics.items():
        if not metric.startswith(f"{test_set}/"):
            continue
        setting, name = display_metric(metric, test_set)
        settings[setting][name] = result
    return {
        setting: dict(sorted(setting_metrics.items()))
        for setting, setting_metrics in sorted(settings.items())
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def write_markdown(path, test_set, settings, requested_seeds):
    lines = [
        f"# {test_set_label(test_set)} seed summary",
        "",
        f"Training seeds: {', '.join(requested_seeds)}  ",
        "Values are PCC; summary uses mean ± population standard deviation (ddof=0).",
    ]
    for setting, setting_metrics in settings.items():
        lines.extend(
            [
                "",
                f"## {setting_label(setting)}",
                "",
                "| Metric | Mean ± std | "
                + " | ".join(f"Seed {seed}" for seed in requested_seeds)
                + " |",
                "| :-- | --: | " + " | ".join("--:" for _ in requested_seeds) + " |",
            ]
        )
        for name, result in sorted(setting_metrics.items(), key=metric_order):
            values = result["values"]
            seed_values = [
                f"{values[seed]:.4f}" if seed in values else "—"
                for seed in requested_seeds
            ]
            lines.append(
                f"| {metric_label(name)} | "
                f"{result['mean']:.4f} ± {result['std']:.4f} | "
                + " | ".join(seed_values)
                + " |"
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def print_summary(metrics, test_sets, requested_seeds, output):
    requested_count = len(requested_seeds)
    complete = {
        metric: result
        for metric, result in metrics.items()
        if result["num_seeds"] == requested_count
    }
    incomplete = {
        metric: result
        for metric, result in metrics.items()
        if result["num_seeds"] != requested_count
    }

    print("=" * 78)
    print(f"TEST PCC SUMMARY — {requested_count} TRAINING SEEDS")
    print(f"Seeds: {', '.join(requested_seeds)}")
    print("Values: mean ± population std (ddof=0)")
    print("=" * 78)
    for test_set in test_sets:
        rows = [
            (*display_metric(metric, test_set), result)
            for metric, result in complete.items()
            if metric.startswith(f"{test_set}/")
        ]
        if not rows:
            continue
        print(f"\n[{test_set}]")
        current_setting = None
        for setting, name, result in rows:
            if setting != current_setting:
                print(f"  {setting}")
                current_setting = setting
            print(
                f"    {name:<42}  "
                f"{result['mean']:.4f} ± {result['std']:.4f}"
            )

    print("\n" + "-" * 78)
    print(f"Complete metrics: {len(complete)} ({requested_count}/{requested_count} seeds)")
    if incomplete:
        print(
            f"Incomplete metrics hidden from this table: {len(incomplete)} "
            "(usually stale or additional ASR settings)"
        )
    print(f"Full per-seed details: {output}")


def main():
    args = parse_args()
    experiments = []
    for specification in args.experiment:
        if "=" not in specification:
            raise ValueError(f"Expected SEED=DIR, got {specification!r}")
        seed, directory = specification.split("=", 1)
        if not seed or not directory:
            raise ValueError(f"Expected SEED=DIR, got {specification!r}")
        experiments.append((seed, directory))

    test_sets = parse_test_sets(args.test_sets)
    metrics = summarize(experiments, test_sets)
    requested_seeds = [seed for seed, _ in experiments]
    common_payload = {
        "seeds": [int(seed) for seed, _ in experiments],
        "std_definition": "population standard deviation across training seeds (ddof=0)",
        "experiments": {seed: directory for seed, directory in experiments},
    }
    if args.output:
        output = Path(args.output)
        payload = {
            **common_payload,
            "test_sets": list(test_sets),
            "metrics": metrics,
            "num_complete_metrics": sum(
                result["num_seeds"] == len(experiments)
                for result in metrics.values()
            ),
            "num_incomplete_metrics": sum(
                result["num_seeds"] != len(experiments)
                for result in metrics.values()
            ),
        }
        write_json(output, payload)
        print_summary(metrics, test_sets, requested_seeds, output)
        return

    output_dir = Path(args.output_dir)
    for test_set in test_sets:
        settings = metrics_for_test_set(metrics, test_set)
        if not settings:
            raise ValueError(f"No PCC metrics found for test set {test_set!r}")
        test_metrics = [
            result
            for setting_metrics in settings.values()
            for result in setting_metrics.values()
        ]
        payload = {
            **common_payload,
            "test_set": test_set,
            "settings": settings,
            "num_complete_metrics": sum(
                result["num_seeds"] == len(experiments)
                for result in test_metrics
            ),
            "num_incomplete_metrics": sum(
                result["num_seeds"] != len(experiments)
                for result in test_metrics
            ),
        }
        test_set_dir = output_dir / test_set
        json_output = test_set_dir / "seed_summary.json"
        markdown_output = test_set_dir / "seed_summary.md"
        write_json(json_output, payload)
        write_markdown(
            markdown_output,
            test_set,
            settings,
            requested_seeds,
        )
        print(f"[{test_set}] {len(test_metrics)} PCC metrics")
        print(f"  JSON: {json_output}")
        print(f"  Table: {markdown_output}")


if __name__ == "__main__":
    main()
