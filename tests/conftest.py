"""Fixtures partagées : T5 miniature du Hub et petit jeu de dialogues synthétiques.

Le jeu reproduit le format DialogSum (tours « #PersonN#: texte » séparés par des retours
à la ligne) et contient les cas que les sprints suivants doivent savoir traiter :
un dialogue trop long (syn-07), un quasi-doublon (syn-11 reprend syn-03) et une
référence douteuse (syn-12 : résumé de 5 mots citant un #Person3# absent).
"""

from __future__ import annotations

from typing import Any

import pytest

TINY_T5 = "hf-internal-testing/tiny-random-T5ForConditionalGeneration"


def _dialogue(*turns: tuple[int, str]) -> str:
    return "\n".join(f"#Person{speaker}#: {text}" for speaker, text in turns)


def _long_dialogue() -> str:
    lines = [
        "I think we should go over the whole moving plan one more time before Saturday.",
        "Fine, but let's be quick, I still have to pack the kitchen and the books.",
        "The van arrives at eight, so we need the boxes by the door before that.",
        "Who is driving the van, you or your brother?",
        "My brother drives, and you follow with the plants in your car.",
        "What about the sofa? It did not fit through the door last time.",
        "We take the legs off first, it worked when we moved it in.",
        "And the keys? The landlord wants them back before noon.",
    ]
    turns = [(1 + i % 2, f"{lines[i % len(lines)]} (point {i + 1})") for i in range(64)]
    return _dialogue(*turns)


_SYN_03 = _dialogue(
    (1, "Hi, I'd like to book a table for two tonight, around seven."),
    (2, "Let me check. We have seven thirty by the window, is that fine?"),
    (1, "Seven thirty is perfect. The name is Garcia."),
    (2, "Done. Please call us if you are going to be late."),
)

_DIALOGUES: list[dict[str, str]] = [
    {
        "id": "syn-01",
        "dialogue": _dialogue(
            (1, "Excuse me, how much is this blue shirt?"),
            (2, "It's twenty dollars, but today everything is ten percent off."),
            (1, "Great, I'll take it in medium."),
        ),
        "summary": "#Person1# buys a blue shirt in medium with a ten percent discount.",
        "topic": "shopping",
    },
    {
        "id": "syn-02",
        "dialogue": _dialogue(
            (1, "Did you finish the report for Monday?"),
            (2, "Not yet, I'm waiting for the sales figures from Anna."),
            (1, "Ask her today, the manager wants it by Friday noon."),
            (2, "Okay, I'll email her right now."),
        ),
        "summary": "#Person2# will ask Anna for the sales figures to finish the report by Friday.",
        "topic": "work",
    },
    {
        "id": "syn-03",
        "dialogue": _SYN_03,
        "summary": "#Person1# books a table for two at seven thirty under the name Garcia.",
        "topic": "restaurant",
    },
    {
        "id": "syn-04",
        "dialogue": _dialogue(
            (1, "My flight was cancelled, can you put me on the next one?"),
            (2, "The next flight to Madrid leaves at six, there are two seats left."),
            (1, "Please book one for me, an aisle seat if possible."),
        ),
        "summary": "#Person2# rebooks #Person1# on the six o'clock flight to Madrid.",
        "topic": "travel",
    },
    {
        "id": "syn-05",
        "dialogue": _dialogue(
            (1, "Doctor, I've had a headache for three days."),
            (2, "Are you sleeping well and drinking enough water?"),
            (1, "Not really, I've been working late every night."),
            (2, "Rest this weekend, and come back if it doesn't stop."),
        ),
        "summary": "The doctor tells #Person1# to rest and come back if the headache continues.",
        "topic": "health",
    },
    {
        "id": "syn-06",
        "dialogue": _dialogue(
            (1, "Where should we go for Mia's birthday dinner?"),
            (2, "The Italian place near the station, she loves pasta."),
            (3, "It's closed on Sundays, how about Saturday instead?"),
            (1, "Saturday works for me. I'll call them."),
        ),
        "summary": "Three friends plan Mia's birthday dinner at an Italian place on Saturday.",
        "topic": "friends",
    },
    {
        "id": "syn-07",
        "dialogue": _long_dialogue(),
        "summary": "#Person1# and #Person2# go over their Saturday moving plan in detail.",
        "topic": "moving",
    },
    {
        "id": "syn-08",
        "dialogue": _dialogue(
            (1, "Team, the client moved the demo to Thursday."),
            (2, "Then I need the test server ready by Wednesday morning."),
            (3, "I can set it up tomorrow if Tom gives me access."),
            (1, "I'll ask Tom today. Thanks, both of you."),
        ),
        "summary": "The demo moves to Thursday; #Person3# will set up the test server once Tom gives access.",
        "topic": "work",
    },
    {
        "id": "syn-09",
        "dialogue": _dialogue(
            (1, "Mom, can we get a dog?"),
            (2, "Who is going to walk it every morning?"),
            (3, "I will, I promise, and Leo can do the evenings."),
            (2, "Let's talk about it with your father tonight."),
        ),
        "summary": "Two children ask their mother for a dog; she will discuss it with their father.",
        "topic": "family",
    },
    {
        "id": "syn-10",
        "dialogue": _dialogue(
            (1, "Let's split the tasks for the school fair."),
            (2, "I'll handle the cake stand."),
            (3, "I can do the posters this week."),
            (4, "Then I'll collect the money at the entrance."),
            (1, "Perfect, and I'll talk to the principal."),
        ),
        "summary": "Four parents split the school fair tasks: cakes, posters, money and the principal.",
        "topic": "school",
    },
    {
        "id": "syn-11",
        # syn-03 avec deux mots changés : quasi-doublon attendu par le contrôle de fuite.
        "dialogue": _SYN_03.replace("tonight", "today").replace("perfect", "great"),
        "summary": "#Person1# books a table for two at seven thirty under the name Garcia.",
        "topic": "restaurant",
    },
    {
        "id": "syn-12",
        "dialogue": _dialogue(
            (1, "Is the library open on Sunday?"),
            (2, "Only in the afternoon, from one to five."),
            (1, "Thanks, I'll come at two then."),
        ),
        # Référence douteuse : 5 mots, et #Person3# n'existe pas dans le dialogue.
        "summary": "#Person3# visits the public library.",
        "topic": "library",
    },
]


@pytest.fixture
def synthetic_dialogues() -> list[dict[str, str]]:
    return [dict(row) for row in _DIALOGUES]


@pytest.fixture(scope="session")
def tiny_t5() -> tuple[Any, Any]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TINY_T5)
    model = AutoModelForSeq2SeqLM.from_pretrained(TINY_T5)
    return tokenizer, model
