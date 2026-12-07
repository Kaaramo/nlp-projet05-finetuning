import re
from collections import Counter
from typing import Any

import pytest


def speakers(dialogue: str) -> int:
    return len(set(re.findall(r"#Person\d+#", dialogue)))


def test_douze_dialogues_ids_uniques(synthetic_dialogues: list[dict[str, str]]) -> None:
    ids = [row["id"] for row in synthetic_dialogues]
    assert ids == [f"syn-{i:02d}" for i in range(1, 13)]
    assert all(set(row) == {"id", "dialogue", "summary", "topic"} for row in synthetic_dialogues)


def test_repartition_locuteurs(synthetic_dialogues: list[dict[str, str]]) -> None:
    counts = Counter(speakers(row["dialogue"]) for row in synthetic_dialogues)
    assert counts == {2: 8, 3: 3, 4: 1}


def test_format_des_tours(synthetic_dialogues: list[dict[str, str]]) -> None:
    for row in synthetic_dialogues:
        for line in row["dialogue"].split("\n"):
            assert re.match(r"^#Person\d+#: \S", line), (row["id"], line)


def test_cas_particuliers_presents(synthetic_dialogues: list[dict[str, str]]) -> None:
    by_id = {row["id"]: row for row in synthetic_dialogues}
    assert len(by_id["syn-07"]["dialogue"].split()) > 600
    doubtful = by_id["syn-12"]
    assert len(doubtful["summary"].split()) == 5
    assert "#Person3#" in doubtful["summary"] and "#Person3#" not in doubtful["dialogue"]
    original, near = by_id["syn-03"]["dialogue"].split(), by_id["syn-11"]["dialogue"].split()
    assert len(original) == len(near)
    assert sum(a != b for a, b in zip(original, near, strict=True)) == 2


@pytest.mark.network
def test_tiny_t5_genere(tiny_t5: tuple[Any, Any]) -> None:
    tokenizer, model = tiny_t5
    inputs = tokenizer(["Summarize the following conversation.\n\n#Person1#: Hi."],
                       return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=5)
    assert output.shape[0] == 1
    assert output.shape[1] <= 6  # jeton de départ du décodeur + 5 au plus
