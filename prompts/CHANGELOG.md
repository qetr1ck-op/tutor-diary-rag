# Prompts changelog

## ocr_v1
First OCR prompt for the handwritten daily pages. Returns JSON rows with the same four columns as the hand transcripts (activity, situation, success, difficulty), so OCR output and ground truth compare cell by cell.

## answer_v1
Answer prompt for RAG. Only facts from the fragments, every claim cites fragment labels ([S1]...), found=false with a fixed "не знаю" sentence when the fragments do not answer. Date questions answered only from fragments of that date; conflicting weekly summaries resolved by the most recent one.

## judge_v1
LLM judge (gemini-3.7-flash): correct vs the human reference + per-claim support against the fragments. Calibration on 16 hand-labelled answers: correct agreement 0.94 / kappa 0.77 (missed a04: one episode accepted for "almost every day"); grounded agreement 0.94 / kappa 0.00: it called every answer grounded and missed an inference ("принесли обід" -> "їв обід").

## judge_v2
After calibration: the judge must quote evidence words for every claim; a likely inference is not support; one unsupported detail fails the claim; a pattern reduced to a single episode misses the main fact. Examples in the prompt are deliberately NOT taken from the label set (first draft used the a12 case itself, replaced to avoid tuning on the test). Calibration: correct 1.00 / kappa 1.00, grounded 1.00 / kappa 1.00 (n=16, 4 negatives, no held-out set).
