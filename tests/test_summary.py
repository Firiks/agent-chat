"""Pure logic of the summary port: the fold trigger and which turns a fold takes."""

import pytest

from agentchat import constants
from agentchat.errors import AppError
from agentchat.models import ChatMessage
from agentchat.summary import SummaryService, foldable_messages, reached_percent


def conversation(turns: int) -> list[dict]:
    """Synthetic rows: each turn is a user message, an answer and a tool row with its result."""
    rows: list[dict] = []
    for turn in range(1, turns + 1):
        rows.append({"id": len(rows) + 1, "role": constants.MESSAGE_ROLE_USER, "content": f"q{turn}"})
        rows.append({"id": len(rows) + 1, "role": constants.MESSAGE_ROLE_ASSISTANT, "content": f"a{turn}"})
        rows.append({"id": len(rows) + 1, "role": constants.MESSAGE_ROLE_TOOL, "content": f"tool{turn}"})
    return rows


def ids(messages: list[dict]) -> list[int]:
    return [message["id"] for message in messages]


def trigger(answer: int, prompt: int = 200, history: int = 100, limit: int | None = 1000, percent: int = 60) -> bool:
    """reached_percent with fixtures: prompt = history + the fixed part that cannot be folded."""
    return reached_percent(
        input_tokens=prompt, output_tokens=answer, history_tokens=history, token_limit=limit, percent=percent
    )


# ---- fold trigger ----


def test_trigger_is_the_inclusive_percent_of_the_room_the_fixed_part_leaves():
    # room = 1000 limit - 100 fixed = 900, 60% of it is 540; a fold shrinks history + answer
    assert trigger(answer=440) is True
    assert trigger(answer=439) is False


def test_urgent_level_needs_more_of_the_room():
    # same prompt: 85% of the 900 room means history + answer must reach 765
    assert trigger(answer=600, percent=85) is False
    assert trigger(answer=700, percent=85) is True


def test_only_the_foldable_part_counts_towards_the_room():
    # 800 of the 1000 prompt tokens are instructions, context and files: room 200, 60% of it is 120
    assert trigger(answer=10, prompt=900) is False
    assert trigger(answer=50, prompt=900) is True


def test_no_fold_when_the_fixed_part_alone_fills_the_limit():
    assert trigger(answer=900, prompt=1100) is False


def test_no_token_limit_never_folds():
    assert trigger(answer=900, limit=None) is False


# ---- which turns get folded ----


def test_normal_level_folds_all_but_the_kept_turns():
    rows = conversation(10)

    folded = foldable_messages(rows, keep_turns=4, min_fold_turns=constants.SUMMARY_MIN_FOLD_TURNS)

    assert ids(folded) == ids(rows[:18])  # turns 1-6; turns 7-10 stay verbatim
    assert folded[-1]["role"] == constants.MESSAGE_ROLE_TOOL  # the tool row stays with turn 6's answer


def test_the_cut_falls_before_a_user_message_even_with_odd_rows_inside_a_turn():
    rows = conversation(8)
    rows[10]["role"] = constants.MESSAGE_ROLE_TOOL  # turn 4 now holds two tool rows

    folded = foldable_messages(rows, keep_turns=4, min_fold_turns=4)
    kept = [message for message in rows if message["id"] not in ids(folded)]

    assert kept[0]["role"] == constants.MESSAGE_ROLE_USER
    assert ids(kept) == ids(rows[12:])


def test_normal_level_waits_for_a_whole_batch():
    rows = conversation(7)  # only 3 foldable turns when 4 are kept

    assert foldable_messages(rows, keep_turns=4, min_fold_turns=constants.SUMMARY_MIN_FOLD_TURNS) == []


def test_urgent_keeps_fewer_turns_and_folds_a_single_one():
    rows = conversation(3)

    folded = foldable_messages(rows, keep_turns=constants.SUMMARY_URGENT_KEEP_TURNS, min_fold_turns=1)

    assert ids(folded) == ids(rows[:3])  # turn 1 only; turns 2-3 stay verbatim


def test_single_turn_folds_when_nothing_is_kept():
    rows = conversation(1)

    assert ids(foldable_messages(rows, keep_turns=0, min_fold_turns=1)) == ids(rows)


def test_nothing_to_fold_without_pending_user_messages():
    rows = [{"id": 1, "role": constants.MESSAGE_ROLE_TOOL, "content": "orphan"}]

    assert foldable_messages(rows, keep_turns=0, min_fold_turns=1) == []
    assert foldable_messages([], keep_turns=4, min_fold_turns=4) == []


# ---- trigger entry points ----


def assistant_message(input_tokens: int | None, output_tokens: int | None) -> ChatMessage:
    role = constants.MESSAGE_ROLE_ASSISTANT
    return ChatMessage(id=7, role=role, input_tokens=input_tokens, output_tokens=output_tokens)


def test_whole_prompt_check_runs_before_any_history_is_counted():
    service = SummaryService(gateway=None)

    assert service.may_need_summary(assistant_message(150, 50), 200) is True
    assert service.may_need_summary(assistant_message(100, 50), 1000) is False


def test_missing_usage_is_an_error_so_summaries_never_silently_stop():
    service = SummaryService(gateway=None)
    without_usage = assistant_message(None, None)

    with pytest.raises(AppError):
        service.may_need_summary(without_usage, 1000)
    with pytest.raises(AppError):
        service.needs_summary(without_usage, 1000, 500)


def test_without_a_token_limit_no_usage_is_needed():
    service = SummaryService(gateway=None)
    without_usage = assistant_message(None, None)

    assert service.may_need_summary(without_usage, None) is False
    assert service.needs_summary(without_usage, None, 500) is False
    assert service.is_urgent(without_usage, None, 500) is False


def test_history_level_triggers_use_the_percent_of_the_room():
    service = SummaryService(gateway=None)
    small_history = assistant_message(200, 500)  # room 900, see above

    assert service.needs_summary(small_history, 1000, 100) is True
    assert service.is_urgent(small_history, 1000, 100) is False
    assert service.is_urgent(assistant_message(200, 700), 1000, 100) is True
