#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/external_datasets}"
RAW_DIR="${RAW_DIR:-$DATA_DIR/raw}"
BUNDLE_DIR="${BUNDLE_DIR:-$DATA_DIR/external-training-bundle}"
DB_PATH="${DB_PATH:-$ROOT_DIR/data/sare.db}"
MAX_ROWS_PER_DATASET="${MAX_ROWS_PER_DATASET:-400}"
MAX_GSM8K_EXPRESSIONS="${MAX_GSM8K_EXPRESSIONS:-1200}"

mkdir -p "$RAW_DIR" "$BUNDLE_DIR"

GSM8K_URL="https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"
AQUA_URL="https://huggingface.co/datasets/divelab/aqua/resolve/main/train.jsonl"
STRATEGYQA_URL="https://raw.githubusercontent.com/eladsegal/strategyqa/master/data/strategyqa/train.json"

GSM8K_RAW="$RAW_DIR/gsm8k_train.jsonl"
AQUA_RAW="$RAW_DIR/aqua_train.jsonl"
STRATEGYQA_RAW="$RAW_DIR/strategyqa_train.json"
LEARNING_JSONL="$BUNDLE_DIR/learning_examples.jsonl"
MANIFEST_JSON="$BUNDLE_DIR/manifest.json"

download_if_missing() {
  local url="$1"
  local dest="$2"
  if [[ -s "$dest" ]]; then
    echo "Using cached $(basename "$dest")"
    return 0
  fi
  echo "Downloading $(basename "$dest")"
  curl -L --fail --retry 3 --retry-delay 2 "$url" -o "$dest"
}

append_gsm8k_word_problems() {
  sed -n "1,${MAX_ROWS_PER_DATASET}p" "$GSM8K_RAW" | jq -c \
    '
      {
          id: ("gsm8k-word::" + (input_line_number | tostring)),
          prompt: .question,
          expected: .answer,
          domain: "word_problems",
          source_kind: "external_dataset",
          source_id: ("gsm8k-word::" + (input_line_number | tostring)),
          source_path: "gsm8k_train.jsonl",
          verification_level: "verified",
          difficulty: 1.25,
          task_type: "word_problem",
          metadata: {
            dataset: "gsm8k",
            split: "train",
            format: "question_answer"
          }
        }
    ' >>"$LEARNING_JSONL"
}

append_aqua_questions() {
  sed -n "1,${MAX_ROWS_PER_DATASET}p" "$AQUA_RAW" | jq -c \
    '
      {
          id: ("aqua::" + (input_line_number | tostring)),
          prompt: .question,
          expected: {
            answer: .answer,
            solution: .solution
          },
          domain: "mathematics",
          source_kind: "external_dataset",
          source_id: ("aqua::" + (input_line_number | tostring)),
          source_path: "aqua_train.jsonl",
          verification_level: "verified",
          difficulty: ((.difficulty // 8) / 10),
          task_type: "multiple_choice_reasoning",
          metadata: {
            dataset: "aqua",
            split: "train",
            level: .level
          }
        }
    ' >>"$LEARNING_JSONL"
}

append_strategyqa_questions() {
  jq -c \
    --arg max_rows "$MAX_ROWS_PER_DATASET" \
    '
      .[0:($max_rows | tonumber)][]
      | {
          id: ("strategyqa::" + (.qid // "unknown")),
          prompt: .question,
          expected: .answer,
          domain: "reasoning",
          source_kind: "external_dataset",
          source_id: ("strategyqa::" + (.qid // "unknown")),
          source_path: "strategyqa_train.json",
          verification_level: "verified",
          difficulty: 1.1,
          task_type: "boolean_reasoning",
          metadata: {
            dataset: "strategyqa",
            split: "train",
            term: .term,
            facts: .facts,
            decomposition: .decomposition
          }
        }
    ' "$STRATEGYQA_RAW" >>"$LEARNING_JSONL"
}

append_gsm8k_expression_replays() {
  local limit="$1"
  local count=0

  while IFS=$'\t' read -r expr answer; do
    [[ -n "$expr" ]] || continue
    [[ -n "$answer" ]] || continue
    jq -nc \
      --arg id "gsm8k-expr::$count" \
      --arg prompt "$expr" \
      --arg expected "$answer" \
      '{
        id: $id,
        prompt: $prompt,
        expected: $expected,
        domain: "mathematics",
        source_kind: "external_dataset",
        source_id: $id,
        source_path: "gsm8k_train.jsonl",
        verification_level: "verified",
        difficulty: 0.75,
        task_type: "expression_replay",
        metadata: {
          dataset: "gsm8k",
          split: "train",
          derived_from: "answer_equation"
        }
      }' >>"$LEARNING_JSONL"
    count=$((count + 1))
  done < <(
    jq -r '.answer' "$GSM8K_RAW" \
      | grep -o '<<[^>]*>>' \
      | sed 's/^<</ /; s/>>$//' \
      | awk -F= -v limit="$limit" '
          BEGIN { count = 0 }
          NF == 2 {
            expr = $1
            ans = $2
            gsub(/^ +| +$/, "", expr)
            gsub(/^ +| +$/, "", ans)
            if (expr ~ /^[0-9\.\+\-\*\/\(\) ]+$/ && ans ~ /^-?[0-9\.]+$/) {
              print expr "\t" ans
              count++
              if (count >= limit) {
                exit
              }
            }
          }
        '
  )
}

write_manifest() {
  local rows
  rows="$(wc -l < "$LEARNING_JSONL" | tr -d ' ')"
  jq -nc \
    --arg generated_at "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
    --arg gsm8k_url "$GSM8K_URL" \
    --arg aqua_url "$AQUA_URL" \
    --arg strategyqa_url "$STRATEGYQA_URL" \
    --argjson row_count "$rows" \
    --argjson max_rows "$MAX_ROWS_PER_DATASET" \
    --argjson max_expr "$MAX_GSM8K_EXPRESSIONS" \
    '{
      generated_at: $generated_at,
      row_count: $row_count,
      max_rows_per_dataset: $max_rows,
      max_gsm8k_expressions: $max_expr,
      sources: [
        {dataset: "gsm8k", url: $gsm8k_url},
        {dataset: "aqua", url: $aqua_url},
        {dataset: "strategyqa", url: $strategyqa_url}
      ]
    }' >"$MANIFEST_JSON"
}

download_if_missing "$GSM8K_URL" "$GSM8K_RAW"
download_if_missing "$AQUA_URL" "$AQUA_RAW"
download_if_missing "$STRATEGYQA_URL" "$STRATEGYQA_RAW"

: >"$LEARNING_JSONL"
append_gsm8k_word_problems
append_aqua_questions
append_strategyqa_questions
append_gsm8k_expression_replays "$MAX_GSM8K_EXPRESSIONS"
write_manifest

echo "Built external learning bundle:"
echo "  $LEARNING_JSONL"
echo "  rows=$(wc -l < "$LEARNING_JSONL" | tr -d ' ')"

cd "$ROOT_DIR"
cargo run --quiet -- import python-learning "$BUNDLE_DIR" "$DB_PATH"
