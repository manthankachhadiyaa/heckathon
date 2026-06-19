# Multimodal Verification Evaluation Report

This report summarizes the operational and performance statistics for the Multimodal Damage Claim Verification system.

## Performance Metrics

- **Accuracy**: 75.00%
- **Macro Precision**: 83.33%
- **Macro Recall**: 75.00%
- **Macro F1 Score**: 73.33%

## Processing Statistics

- **Number of Claims Processed**: 4
- **Number of Images Processed**: 5

## Vision Model Simulation Estimates

- **Approximate Model Calls**: 5
- **Approximate Input Tokens**: 7000
- **Approximate Output Tokens**: 1000
- **Total Token Count**: 8000
- **Estimated API Cost**: $0.000825 (Based on Gemini 1.5 Flash rates)
- **Estimated Runtime**: 0.750 seconds

## API Considerations & Strategies

### TPM/RPM Considerations
- Gemini 1.5 Flash has a free-tier rate limit of 15 RPM (Requests Per Minute) and 1M TPM (Tokens Per Minute).
- For large production batches, implement a token bucket or sliding-window rate limiter to keep calls below configured tier limits.

### Retry Strategy
- Wrap API calls with exponential backoff and randomized jitter to handle `429 (Rate Limit Exceeded)` and `5xx (Server Error)` responses.
- Recommended configuration: Max 5 retries, starting backoff of 2 seconds, multiplier of 2.0.

### Caching Strategy
- Use context caching (supported natively by Gemini) for static system instructions or few-shot examples when processing batches.
- Hash and cache image analysis results locally to avoid redundant model invocations for identical images.

## Limitations
1. **Heuristic Baseline Limitations**: Local edge and contour heuristics can struggle on extremely low-contrast surfaces or complex lighting.
2. **Resolution Restrictions**: Resizing images below 200x200 pixel thresholds will significantly decrease OCR and fine-detail detection quality.
3. **Reflections vs. Damage**: Shiny car/screen surfaces can generate edge contours from environment reflections, occasionally leading to false-positive scratch detections.
