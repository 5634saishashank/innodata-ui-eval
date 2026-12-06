# Dense UI Visual Problem & Model Evaluation (Track 2)

Evaluates vision/multimodal models on dense UI screens and forms across small-text reading, field-to-value/state alignment, and compression/downscaling stress cases.

## Quick Run
```bash
python ui_eval.py --dry-run
```

## Outputs
- `data/ui_tasks.json`: Structured UI evaluation task records
- `outputs/eval_results.csv`: Per-task evaluation log and error buckets
- `outputs/eval_summary.json`: Aggregate accuracy and error bucket summary
