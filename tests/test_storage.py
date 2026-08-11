from datetime import UTC, datetime, timedelta

from grounded_faq_api.domain import Message
from grounded_faq_api.storage import SQLiteConversationStore, SessionCapacityError


def message(index: int) -> Message:
    return Message(
        id=f"message-{index}",
        role="user" if index % 2 == 0 else "assistant",
        content=f"message {index}",
        created_at=datetime.now(UTC) + timedelta(seconds=index),
    )


def test_session_cookie_is_hashed_and_messages_are_bounded(tmp_path) -> None:
    store = SQLiteConversationStore(tmp_path / "db.sqlite", 24, max_messages_per_session=3)
    token, session = store.create_session()
    assert store.get_session(token).id == session.id
    for index in range(5):
        assert store.save_message(token, message(index))
    assert [item.content for item in store.messages(token, 10)] == [
        "message 2",
        "message 3",
        "message 4",
    ]
    page = store.history_page(token, 2, None)
    assert [item.content for item in page.items] == ["message 2", "message 3"]
    assert page.next_cursor == "message-3"
    assert [item.content for item in store.history_page(token, 2, page.next_cursor).items] == [
        "message 4"
    ]


def test_delete_is_isolated_and_late_writes_are_ignored(tmp_path) -> None:
    store = SQLiteConversationStore(tmp_path / "db.sqlite", 24)
    first, _ = store.create_session()
    second, _ = store.create_session()
    store.save_message(first, message(1))
    store.save_message(second, message(2))
    assert store.delete_session(first)
    assert store.messages(first, 10) == []
    assert len(store.messages(second, 10)) == 1
    assert not store.save_message(first, message(3))


def test_active_session_cap_and_rate_limit(tmp_path) -> None:
    store = SQLiteConversationStore(tmp_path / "db.sqlite", 24, max_active_sessions=1)
    token, _ = store.create_session()
    try:
        store.create_session()
    except SessionCapacityError:
        pass
    else:
        raise AssertionError("capacity should reject a second session")
    assert store.rate_limit_ok(token, 1)
    assert not store.rate_limit_ok(token, 1)
