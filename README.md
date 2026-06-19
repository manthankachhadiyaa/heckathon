# Multimodal Damage Claim Verification System

A production-ready Python system to process, analyze, validate, and verify multimodal damage claim records (CSV metadata combined with raw images). 

## Project Structure

```
├── config.json                 # System-wide configurable thresholds
├── requirements.txt            # Project dependencies
├── README.md                   # Setup and usage instructions
│
├── data/                       # CSV inputs and raw images
│   ├── claims.csv
│   ├── sample_claims.csv
│   ├── user_history.csv
│   └── evidence_requirements.csv
│
├── src/                        # Source Code
│   ├── claim_parser.py         # Parses CSV files and extracts claim text info
│   ├── image_validator.py      # Quality checks images (blur, lighting, obstruction)
│   ├── damage_detector.py      # Detects damage regions, severity, and scores
│   ├── evidence_checker.py     # Matches evidence count/keywords against requirements
│   ├── risk_analyzer.py        # Evaluates user history and claim value deviation
│   ├── decision_engine.py      # Consolidates all signals to make a final decision
│   ├── output_generator.py     # Writes output.csv and evaluation reports
│   └── main.py                 # Pipeline entrypoint orchestrator
│
└── evaluation/                 # Metrics and evaluation summary
    ├── metrics.json
    └── evaluation_report.md
```

## Requirements

- Python 3.11+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Usage

To run the complete verification pipeline:
```bash
python3 src/main.py --config config.json
```

To run all unit tests:
```bash
PYTHONPATH=. python3 -m unittest discover tests/
```

## Modules Summary

1. **`claim_parser.py`**:
   Loads CSV metadata, enforces schemas with Pydantic, handles missing values, and performs NLP rule-based extraction from user descriptions.
2. **`image_validator.py`**:
   Uses OpenCV (Laplacian variance, brightness histograms, standard deviation) to reject blurry, low-light, or obstructed images.
3. **`damage_detector.py`**:
   Performs contour and edge-density analysis with OpenCV to calculate a damage score (0.0 to 1.0) and categorize damage types.
4. **`evidence_checker.py`**:
   Ensures the submitted files meet the minimum requirements and matching keywords for the specified claim category.
5. **`risk_analyzer.py`**:
   Analyzes claim amounts against typical baselines and weights user rating history to evaluate fraud risk.
6. **`decision_engine.py`**:
   Applies business rules to classify claims as `APPROVED`, `REJECTED`, or `FLAGGED_FOR_REVIEW`.
