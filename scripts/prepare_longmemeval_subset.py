from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = REPO_ROOT / "external" / "longmemeval" / "data" / "longmemeval_s_cleaned.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "longmemeval"

WHITESPACE_RE = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and clean a small LongMemEval subset into ChronoMem constructor input format."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to longmemeval_s_cleaned.json. Default: {DEFAULT_DATASET_PATH}",
    )
    parser.add_argument(
        "--entry-index",
        type=int,
        default=0,
        help="Which benchmark entry to extract from. Default: 0",
    )
    parser.add_argument(
        "--target-utterances",
        type=int,
        default=200,
        help="Target number of utterances to keep. Extraction keeps whole sessions and chooses the closest count. Default: 200",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = json.loads(args.dataset_path.read_text(encoding="utf-8"))
    entry = dataset[args.entry_index]

    selected_session_indices = _select_sessions(
        entry["haystack_sessions"],
        entry.get("haystack_session_ids", []),
        entry.get("answer_session_ids", []),
        args.target_utterances,
    )
    turns, session_spans = _build_turns(entry, selected_session_indices)

    dialogue_id = f"longmemeval_s_entry_{args.entry_index:03d}_{len(turns)}turns"
    dialogue_path = args.output_dir / f"{dialogue_id}.json"
    metadata_path = args.output_dir / f"{dialogue_id}.metadata.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dialogue_path.write_text(json.dumps(turns, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {
        "dialogue_id": dialogue_id,
        "source_dataset": "longmemeval_s_cleaned",
        "source_path": str(args.dataset_path),
        "entry_index": args.entry_index,
        "question": entry.get("question"),
        "question_type": entry.get("question_type"),
        "answer_session_ids": entry.get("answer_session_ids", []),
        "selected_session_ids": [entry["haystack_session_ids"][idx] for idx in selected_session_indices],
        "selected_session_dates": [entry["haystack_dates"][idx] for idx in selected_session_indices],
        "selected_session_indices": selected_session_indices,
        "session_spans": session_spans,
        "utterance_count": len(turns),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[longmemeval] source entry: {args.entry_index}")
    print(f"[longmemeval] question: {entry.get('question')}")
    print(f"[longmemeval] selected sessions: {len(selected_session_indices)}")
    print(f"[longmemeval] utterances: {len(turns)}")
    print(f"[longmemeval] dialogue file: {dialogue_path}")
    print(f"[longmemeval] metadata file: {metadata_path}")


def _select_sessions(
    haystack_sessions: list[list[dict]],
    haystack_session_ids: list[str],
    answer_session_ids: list[str],
    target_utterances: int,
) -> list[int]:
    cleaned_counts = [sum(1 for turn in session if _clean_turn(turn) is not None) for session in haystack_sessions]
    gold_indices = [idx for idx, session_id in enumerate(haystack_session_ids) if session_id in set(answer_session_ids)]
    if not gold_indices:
        return _prefix_selection(cleaned_counts, target_utterances)

    selected = set(gold_indices)
    current_count = sum(cleaned_counts[idx] for idx in selected)
    left = min(gold_indices) - 1
    right = max(gold_indices) + 1

    while left >= 0 or right < len(haystack_sessions):
        left_count = cleaned_counts[left] if left >= 0 else None
        right_count = cleaned_counts[right] if right < len(haystack_sessions) else None

        candidates: list[tuple[int, int]] = []
        if left_count and left_count > 0:
            candidates.append((left, abs((current_count + left_count) - target_utterances)))
        if right_count and right_count > 0:
            candidates.append((right, abs((current_count + right_count) - target_utterances)))
        if not candidates:
            if left >= 0:
                left -= 1
            if right < len(haystack_sessions):
                right += 1
            continue

        best_idx, best_distance = min(candidates, key=lambda item: (item[1], item[0]))
        current_distance = abs(current_count - target_utterances)
        if current_count >= target_utterances and best_distance > current_distance:
            break

        selected.add(best_idx)
        current_count += cleaned_counts[best_idx]
        if best_idx == left:
            left -= 1
        if best_idx == right:
            right += 1

    return sorted(selected)


def _prefix_selection(cleaned_counts: list[int], target_utterances: int) -> list[int]:
    best_indices: list[int] = []
    best_distance: int | None = None
    running_count = 0
    current_indices: list[int] = []

    for idx, cleaned_turn_count in enumerate(cleaned_counts):
        if cleaned_turn_count == 0:
            continue
        running_count += cleaned_turn_count
        current_indices.append(idx)
        distance = abs(running_count - target_utterances)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_indices = list(current_indices)
        if running_count >= target_utterances and best_distance == 0:
            break
    return best_indices


def _build_turns(entry: dict, session_indices: list[int]) -> tuple[list[dict], list[dict]]:
    turns: list[dict] = []
    session_spans: list[dict] = []
    next_turn_id = 0

    for idx in session_indices:
        session = entry["haystack_sessions"][idx]
        session_id = entry["haystack_session_ids"][idx]
        session_date = entry["haystack_dates"][idx]
        session_start = next_turn_id
        for raw_turn in session:
            cleaned = _clean_turn(raw_turn)
            if cleaned is None:
                continue
            turns.append(
                {
                    "turn_id": next_turn_id,
                    "speaker": cleaned["speaker"],
                    "text": cleaned["text"],
                }
            )
            next_turn_id += 1
        session_end = next_turn_id - 1
        if session_end >= session_start:
            session_spans.append(
                {
                    "session_id": session_id,
                    "session_date": session_date,
                    "turn_start": session_start,
                    "turn_end": session_end,
                    "has_answer": session_id in entry.get("answer_session_ids", []),
                }
            )
    return turns, session_spans


def _clean_turn(turn: dict) -> dict | None:
    role = str(turn.get("role", "")).strip().lower()
    if role not in {"user", "assistant"}:
        return None
    text = str(turn.get("content", ""))
    text = WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return None
    return {"speaker": role, "text": text}


if __name__ == "__main__":
    main()
