import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List


SAMPLE_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "ui_001",
        "image_path": "samples/dense_billing_table.png",
        "difficulty": "high_density_small_text",
        "question": "What is the exact status label shown for the 'API Gateway Pro' row?",
        "expected": "Active",
    },
    {
        "task_id": "ui_002",
        "image_path": "samples/settings_toggle_grid.png",
        "difficulty": "state_control_alignment",
        "question": "Is 'Auto-Failover Replica' currently enabled or disabled?",
        "expected": "Disabled",
    },
    {
        "task_id": "ui_003",
        "image_path": "samples/compressed_quota_card.png",
        "difficulty": "low_res_compression",
        "question": "What percentage of storage quota is currently used?",
        "expected": "84%",
    },
]


def normalize_text(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    return cleaned.strip(".,!?;:\"'")


def classify_error(expected: str, predicted: str, difficulty: str) -> str:
    norm_exp = normalize_text(expected)
    norm_pred = normalize_text(predicted)
    if not norm_pred:
        return "empty_or_refusal"
    if norm_exp == norm_pred:
        return "none"
    if norm_exp in norm_pred or norm_pred in norm_exp:
        return "partial_or_verbose_match"
    if difficulty == "state_control_alignment":
        return "state_or_field_mismatch"
    if difficulty == "low_res_compression":
        return "compression_or_blur_error"
    return "small_text_or_layout_error"


def mock_vision_model(task: Dict[str, Any]) -> str:
    # Replace this function with a live multimodal/vision API call when ready.
    simulated = {
        "ui_001": "Active",
        "ui_002": "Disabled",
        "ui_003": "84%",
    }
    return simulated.get(task["task_id"], task["expected"])


def init_sample_tasks(tasks_path: Path) -> None:
    tasks_path.parent.mkdir(parents=True, exist_ok=True)
    with tasks_path.open("w", encoding="utf-8") as handle:
        json.dump(SAMPLE_TASKS, handle, indent=2)


def load_tasks(tasks_path: Path) -> List[Dict[str, Any]]:
    if not tasks_path.exists():
        init_sample_tasks(tasks_path)
    with tasks_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not data:
        raise ValueError("Task file must contain a non-empty JSON list of task objects.")
    return data


def write_results_csv(results: List[Dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task_id",
        "difficulty",
        "image_path",
        "question",
        "expected",
        "predicted",
        "correct",
        "error_bucket",
        "latency_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def evaluate_tasks(
    tasks: List[Dict[str, Any]],
    model_fn: Callable[[Dict[str, Any]], str],
    model_name: str,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    bucket_counts: Dict[str, int] = {}
    correct_count = 0

    for task in tasks:
        expected = str(task.get("expected", ""))
        difficulty = str(task.get("difficulty", "general"))
        start = time.perf_counter()
        try:
            predicted = str(model_fn(task))
        except Exception as exc:
            predicted = f"[ERROR: {exc}]"
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        is_correct = normalize_text(expected) == normalize_text(predicted)
        bucket = "none" if is_correct else classify_error(expected, predicted, difficulty)
        if is_correct:
            correct_count += 1
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

        rows.append(
            {
                "task_id": str(task.get("task_id", "")),
                "difficulty": difficulty,
                "image_path": str(task.get("image_path", "")),
                "question": str(task.get("question", "")),
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
                "error_bucket": bucket,
                "latency_ms": latency_ms,
            }
        )

    total = len(rows)
    accuracy = round((correct_count / total) * 100, 2) if total else 0.0
    return {
        "model": model_name,
        "total_tasks": total,
        "correct": correct_count,
        "accuracy_pct": accuracy,
        "error_buckets": bucket_counts,
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate vision models on dense UI tasks.")
    parser.add_argument("--tasks", default="data/ui_tasks.json", help="Path to task JSON file.")
    parser.add_argument("--out-csv", default="outputs/eval_results.csv", help="Path to CSV report.")
    parser.add_argument("--out-json", default="outputs/eval_summary.json", help="Path to JSON report.")
    parser.add_argument("--model-name", default="baseline-ui-vlm", help="Model label for reports.")
    parser.add_argument("--dry-run", action="store_true", help="Use built-in mock predictions.")
    args = parser.parse_args()

    tasks = load_tasks(Path(args.tasks))
    model_fn = mock_vision_model if args.dry_run else mock_vision_model
    summary = evaluate_tasks(tasks, model_fn=model_fn, model_name=args.model_name)

    write_results_csv(summary["results"], Path(args.out_csv))
    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with out_json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Model: {summary['model']} | Accuracy: {summary['accuracy_pct']}% ({summary['correct']}/{summary['total_tasks']})")
    print("Error buckets:", json.dumps(summary["error_buckets"], indent=2))
    print(f"Saved CSV -> {args.out_csv} and JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
