# Dense UI Visual Problem & Model Evaluation (Track 2)

Automated evaluation pipeline for **Innodata AI Hackathon — Track 2 (Visual Problem & Model Evaluation)** focused on dense UI screens and forms. It builds structured JSON/CSV task records, runs vision/multimodal model evaluations, normalizes outputs, and buckets failure modes across small-text extraction, field-to-value/state alignment, and compression/downscaling degradation.

## Problem & Image Family
- **Image Family:** Dense UI screens and forms (multi-field tables, toggle grids, status and quota cards).
- **Practical Challenge:** Vision models often struggle with fine-grained small text, adjacent row/column or control-state alignment, and low-resolution/compressed UI layouts.
- **Error Buckets Tracked:**
  - `state_or_field_mismatch`
  - `small_text_or_layout_error`
  - `compression_or_blur_error`
  - `partial_or_verbose_match`
  - `empty_or_refusal`

## Repository Contents
- `ui_eval.py`: Initializes or loads task records, executes model evaluation, normalizes answers, classifies errors into buckets, and exports CSV/JSON reports.
- `perturb_ui.py`: Generates downscaled and JPEG-compressed image variants using `Pillow` to test visual degradation.
- `requirements.txt`: Python dependencies (`Pillow>=10.0.0`).
- `data/ui_tasks.json`: Structured UI evaluation task dataset (`task_id`, `image_path`, `difficulty`, `question`, `expected`).
- `outputs/eval_results.csv`: Row-level evaluation log with correctness, error buckets, and latency.
- `outputs/eval_summary.json`: Aggregate accuracy and error-bucket counts.

## Setup & Quick Run
```bash
pip install -r requirements.txt
python ui_eval.py --dry-run
