from app.llm import FakeChatModel


def _prompt(question: str, *sources: str) -> str:
    blocks = "\n".join(f'<source id="{i}" name="doc.md">\n{s}\n</source>' for i, s in enumerate(sources, 1))
    return f"{blocks}\n\nQuestion: {question}"


def test_overlapping_chunks_do_not_repeat_a_sentence():
    shared = "SMS codes are not allowed as a second factor."
    answer = FakeChatModel().complete("", _prompt("Can I use SMS codes for MFA?", f"Intro. {shared}", shared))
    assert answer.count(shared) == 1 and "[1]" in answer


def test_refuses_when_nothing_matches():
    answer = FakeChatModel().complete("", _prompt("Who won the World Cup?", "Laptops need disk encryption."))
    assert answer == "I couldn't find that in the documents."
