from __future__ import annotations

import json
import os
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any
from unicodedata import normalize

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read the ordered list of conversations from a UTF-8 JSON file."""

    with path.open(encoding="utf-8") as source:
        conversations = json.load(source)
    if not isinstance(conversations, list) or not all(isinstance(item, dict) for item in conversations):
        raise ValueError(f"{path} must contain a JSON array of conversation objects")
    return conversations


def _matched_facts(answer: str, expected: list[str]) -> int:
    answer = normalize("NFC", answer).casefold()
    normalized_facts = [normalize("NFC", fact).casefold() for fact in expected]
    return sum(bool(fact) and fact in answer for fact in normalized_facts)


def recall_points(answer: str, expected: list[str]) -> float:
    """Award 1 for full recall, 0.5 for partial recall, and 0 otherwise."""

    matched = _matched_facts(answer, expected)
    if matched == 0:
        return 0.0
    return 1.0 if matched == len(expected) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Score 5 × the fraction of expected facts present, or 0 for an empty list.

    This measures lexical coverage. An answer can score well while contradicting a fact.
    """

    return 5.0 * _matched_facts(answer, expected) / len(expected) if expected else 0.0


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Run training and recall in order for one freshly initialized agent."""

    users = dict.fromkeys(conversation["user_id"] for conversation in conversations)
    initial_bytes = sum(agent.memory_file_size(user_id) for user_id in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"training-{conversation_index}"
        threads.append(training_thread)
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)

        for question_index, recall in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall-{conversation_index}-{question_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, recall["question"])["response"]
            expected = recall["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    final_bytes = sum(agent.memory_file_size(user_id) for user_id in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=fmean(recall_scores) if recall_scores else 0.0,
        response_quality=fmean(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=final_bytes - initial_bytes,
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format the agent names and all six metrics as a Markdown table."""

    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    return tabulate([astuple(row) for row in rows], headers=headers, tablefmt="pipe", floatfmt=".3f")


def main() -> None:
    """Run both offline suites in fresh temporary state directories."""

    root = Path(__file__).resolve().parents[2]
    suites = (
        ("Standard", "conversations.json"),
        ("Long-Context Stress", "advanced_long_context.json"),
    )
    agent_types = (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))
    with TemporaryDirectory(prefix="day18-benchmark-") as directory:
        # load_config creates its state directory, so point it at temporary storage too.
        previous_state_dir = os.environ.get("LAB_STATE_DIR")
        os.environ["LAB_STATE_DIR"] = directory
        try:
            config = load_config(root)
        finally:
            if previous_state_dir is None:
                os.environ.pop("LAB_STATE_DIR", None)
            else:
                os.environ["LAB_STATE_DIR"] = previous_state_dir

        for title, filename in suites:
            dataset_path = config.data_dir / filename
            conversations = load_conversations(dataset_path)
            suite_config = replace(config, state_dir=Path(directory) / dataset_path.stem)
            suite_config.state_dir.mkdir()
            rows = [
                run_agent_benchmark(name, agent_type(suite_config, force_offline=True), conversations, suite_config)
                for name, agent_type in agent_types
            ]
            training_turns = sum(len(conversation["turns"]) for conversation in conversations)
            recall_questions = sum(len(conversation["recall_questions"]) for conversation in conversations)
            print(f"## {title}\n")
            print(
                f"Conversations: {len(conversations)} | Training turns: {training_turns} | "
                f"Recall questions: {recall_questions}\n"
            )
            print(format_rows(rows), end="\n\n")


if __name__ == "__main__":
    main()
