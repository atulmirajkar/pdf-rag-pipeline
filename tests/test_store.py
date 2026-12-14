"""Unit tests for the store names, errors and messages, no database needed."""

import pytest
from store_records import FOOTNOTE_8_ID, VENT_CASEMENT_ID, Row

from catalog_rag.store import (
    DEFAULT_TABLE,
    StoreMismatchError,
    StoreModel,
    StoreTables,
    check_unique_ids,
    check_vectors,
    empty_store_message,
    mismatch_message,
    store_tables,
)

BGE_SMALL = StoreModel("bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384)
E5_SMALL = StoreModel("e5-small@ffb93f3bd4047442299a41ebb6fa998a38507c52", 384)
# The fake embedder's identity format, with another dimension than the real models.
FAKE_768 = StoreModel("fake-768d-510t@0", 768)


@pytest.mark.parametrize(
    ("name", "parents"),
    [
        ("chunks", "chunks_parents"),
        ("chunks_e5_small", "chunks_e5_small_parents"),
        ("parents", "parents_parents"),
        ("chunks_parents_archive", "chunks_parents_archive_parents"),
        ("_scratch", "_scratch_parents"),
        ("t_0a1b2c3d", "t_0a1b2c3d_parents"),
        ("a" * 41, "a" * 41 + "_parents"),
    ],
)
def test_store_tables_derives_the_parent_table(name: str, parents: str) -> None:
    assert store_tables(name) == StoreTables(chunks=name, parents=parents)


def test_default_table_is_the_one_pg_save_creates() -> None:
    assert store_tables(DEFAULT_TABLE) == StoreTables("chunks", "chunks_parents")


@pytest.mark.parametrize(
    "name",
    [
        "chunks; DROP TABLE chunks",
        "Chunks",
        "1chunks",
        "chunks-e5",
        "chunks e5",
        '"chunks"',
        "",
        "a" * 42,
    ],
)
def test_store_tables_rejects_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError, match="table name"):
        store_tables(name)


@pytest.mark.parametrize(
    "name",
    ["_parents", "chunks_parents", "chunks_parents_parents", "a" * 33 + "_parents"],
)
def test_store_tables_reserves_parent_names(name: str) -> None:
    with pytest.raises(ValueError, match="reserved") as error:
        store_tables(name)

    assert name in str(error.value)


def test_mismatch_message_names_both_models_and_both_fixes() -> None:
    message = mismatch_message("chunks", stored=BGE_SMALL, wanted=E5_SMALL)

    assert message == (
        f"table chunks holds {BGE_SMALL.identity} vector(384), "
        f"this run uses {E5_SMALL.identity} vector(384).\n"
        "Rebuild it with: python ingest.py --rebuild --embedding-model e5-small\n"
        "or keep both with: python ingest.py --embedding-model e5-small "
        "--table chunks_e5_small"
    )


def test_mismatch_message_names_both_dimensions() -> None:
    message = mismatch_message("chunks", stored=BGE_SMALL, wanted=FAKE_768)

    assert "vector(384)" in message
    assert "vector(768)" in message


def test_mismatch_message_for_another_store_rebuilds_that_store() -> None:
    message = mismatch_message("chunks_e5_small", stored=E5_SMALL, wanted=BGE_SMALL)

    assert (
        "python ingest.py --rebuild --embedding-model bge-small "
        "--table chunks_e5_small\n" in message
    )
    assert message.endswith(
        "python ingest.py --embedding-model bge-small --table chunks_bge_small"
    )


def test_mismatch_message_keeps_both_in_another_table_than_this_one() -> None:
    message = mismatch_message("chunks_e5_small", stored=BGE_SMALL, wanted=E5_SMALL)

    assert message.endswith(
        "python ingest.py --embedding-model e5-small --table chunks_e5_small_alt"
    )


def test_mismatch_message_suggests_a_valid_table_name() -> None:
    wanted = StoreModel("fake-384d-510t@0", 384)

    message = mismatch_message("chunks", stored=BGE_SMALL, wanted=wanted)

    suggested = message.rsplit("--table ", 1)[1]
    assert suggested == "chunks_fake_384d_510t"
    assert store_tables(suggested).chunks == suggested


@pytest.mark.parametrize(
    ("table", "command"),
    [
        ("chunks", "python ingest.py"),
        ("chunks_e5_small", "python ingest.py --table chunks_e5_small"),
    ],
)
def test_empty_store_message_names_the_ingest_command(table: str, command: str) -> None:
    assert empty_store_message(table) == f"store {table} is empty, run: {command}"


def test_store_mismatch_error_carries_the_message() -> None:
    message = mismatch_message("chunks", stored=BGE_SMALL, wanted=E5_SMALL)

    with pytest.raises(StoreMismatchError) as caught:
        raise StoreMismatchError(message)

    assert str(caught.value) == message


def test_check_unique_ids_passes_distinct_ids() -> None:
    check_unique_ids([VENT_CASEMENT_ID, FOOTNOTE_8_ID])


def test_check_unique_ids_names_a_repeated_id() -> None:
    with pytest.raises(ValueError) as caught:
        check_unique_ids([VENT_CASEMENT_ID, FOOTNOTE_8_ID, VENT_CASEMENT_ID])

    assert str(caught.value) == f"id {VENT_CASEMENT_ID} appears twice"


def test_check_vectors_passes_vectors_of_the_dimension() -> None:
    check_vectors([Row("a", "", [0.6, 0.8, 0.0]), Row("b", "", [1.0, 0.0, 0.0])], 3)


def test_check_vectors_names_the_chunk_with_another_length() -> None:
    with pytest.raises(StoreMismatchError) as caught:
        check_vectors([Row("a", "", [1.0, 0.0, 0.0]), Row("b", "", [1.0, 0.0])], 3)

    assert str(caught.value) == "chunk b has 2 values, the store holds 3"
