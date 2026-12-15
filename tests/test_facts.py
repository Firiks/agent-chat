from agentchat import constants
from agentchat.facts import FactService, extraction_input
from agentchat.models import ChatFact, ChatMessage


def test_add_operation_is_squished_and_kept():
    operation = {
        "op": "add",
        "id": None,
        "content": "  The user\n\talways wants   short\nanswers.  ",
        "category": "style",
        "importance": 4,
    }

    assert FactService.fact_attributes(operation) == {
        "content": "The user always wants short answers.",
        "category": "style",
        "importance": 4,
    }


def test_content_is_squished_then_cut_to_the_column_size():
    squished = " ".join(["prefers"] * 200)  # longer than the column
    operation = {"content": "\n " + squished + " \t ", "category": "other", "importance": 3}

    attributes = FactService.fact_attributes(operation)
    assert attributes["content"] == squished[: constants.FACT_CONTENT_MAX]
    assert len(attributes["content"]) == constants.FACT_CONTENT_MAX


def test_empty_content_is_unusable():
    for content in ("", "   ", "\n\t "):
        assert FactService.fact_attributes({"content": content, "category": "style", "importance": 5}) is None


def test_unknown_category_falls_back_to_other():
    for category in (None, "", "work context", "personal"):
        attributes = FactService.fact_attributes({"content": "Role: planner", "category": category, "importance": 4})
        assert attributes["category"] == constants.FACT_CATEGORY_OTHER


def test_known_categories_are_kept():
    for category in constants.FACT_CATEGORIES:
        operation = {"content": "Prefers bullet points", "category": category, "importance": 3}
        assert FactService.fact_attributes(operation)["category"] == category


def test_importance_is_clamped_to_one_to_five():
    for given, expected in ((0, 1), (-4, 1), (None, 1), ("high", 1), (6, 5), (99, 5), ("3", 3), (2.7, 2)):
        operation = {"content": "Prefers short answers", "category": "preference", "importance": given}
        assert FactService.fact_attributes(operation)["importance"] == expected


def test_extraction_input_lists_facts_then_groups_messages_per_chat():
    facts = [
        ChatFact(id=1, user_id=9, content="Always answer in bullets", category="style", importance=5, source="user")
    ]
    messages = [
        ChatMessage(id=10, agent_chat_id=3, role="user", content="Please answer briefly"),
        ChatMessage(id=11, agent_chat_id=3, role="user", content="Briefly, please."),
        ChatMessage(id=12, agent_chat_id=4, role="user", content="Keep it formal"),
    ]

    text = extraction_input(facts, messages)

    assert text.index("## Current facts") < text.index("## New messages of the user")
    assert '"id": 1, "source": "user"' in text
    assert '["Please answer briefly", "Briefly, please."]' in text  # one chat, one group
    assert '["Keep it formal"]' in text


def test_normalize_strips_diacritics_and_punctuation():
    assert FactService.normalize("Résumé in poínts, plĚase!") == "resume in points please"


def test_normalize_ignores_case_punctuation_and_repeated_spaces():
    assert FactService.normalize("  Always   answer in BULLETS!!! ") == "always answer in bullets"


def test_two_writings_of_one_fact_share_the_key():
    first = FactService.normalize("The user wants brief answers.")
    second = FactService.normalize("the  USER WANTS BRIEF\nANSWERS")

    assert first == second
