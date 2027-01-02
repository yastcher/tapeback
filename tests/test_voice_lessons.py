"""What the voice profiles learn from the voices of a recording, and which of the names typed for
them its note can take (docs/spec/2027-01-02-whose-voice-a-name-is.md). The names are made up."""

import numpy as np
import pytest

from tapeback import _learning
from tapeback._learning import Refusal, names_that_hold, teach
from tapeback.models import VoiceProfile, VoiceSample

A = (1.0, 0.0, 0.0)
B = (0.0, 1.0, 0.0)
C = (0.0, 0.0, 1.0)
NEAR_A = (0.95, 0.312, 0.0)  # 0.95 to A: the same person in another call


CALL = "2026-01-06_10-00-00"


def _here(vector: tuple[float, ...], speaker: str = "SPEAKER_00") -> VoiceSample:
    """A voice of the recording a lesson is about."""
    return VoiceSample(vector=vector, session=CALL, speaker=speaker)


def _like_a(cosine: float) -> tuple[float, ...]:
    return (cosine, (1 - cosine**2) ** 0.5, 0.0)


def _cosine(u: tuple[float, ...], v: tuple[float, ...]) -> float:
    """As the lesson computes it, each side made unit length first."""
    a, b = np.asarray(u), np.asarray(v)
    return float((a / np.linalg.norm(a)) @ (b / np.linalg.norm(b)))


def _profile(name: str, *vectors: tuple[float, ...]) -> VoiceProfile:
    samples = tuple(
        VoiceSample(vector=vector, session="2026-01-05_10-00-00", speaker=f"SPEAKER_0{i}")
        for i, vector in enumerate(vectors)
    )
    return VoiceProfile(id=f"id-{name}", name=name, samples=samples)


UNLIKE = Refusal(
    "their voice is nothing like the one known by that name. Give another person another name; if "
    "the voice known is the wrong one, `tapeback voices forget` it first"
)


def _people(profiles: list[VoiceProfile]) -> dict[str, list[tuple[float, ...]]]:
    return {profile.name: [sample.vector for sample in profile.samples] for profile in profiles}


def test_a_new_name_makes_a_new_profile():
    lesson = teach([], {"Ann": _here(A)}, {"Ann": "Ann"}, [])

    [ann] = lesson.profiles
    assert (ann.name, ann.samples) == ("Ann", (_here(A),))
    assert len(ann.id) == 36  # a fresh uuid
    assert (lesson.missed, lesson.taken) == ({}, {})


@pytest.mark.parametrize("label", ["Ann", "ann"], ids=["as it is kept", "in other letters"])
def test_a_known_name_keeps_its_samples_and_gains_one(label):
    known = _profile("Ann", A)

    [ann] = teach([known], {label: _here(NEAR_A)}, {label: label}, []).profiles

    assert (ann.id, ann.name, ann.samples) == ("id-Ann", "Ann", (*known.samples, _here(NEAR_A)))


def test_a_name_typed_in_other_letters_is_written_so_from_then_on():
    known = _profile("ann", A)

    lesson = teach([known], {"ann": _here(NEAR_A)}, {"ann": "Ann"}, ["ann"])

    [ann] = lesson.profiles
    assert (ann.id, ann.name, len(ann.samples)) == ("id-ann", "Ann", 2)
    assert lesson.taken == {}


def test_two_names_make_two_profiles():
    heard = {"Speaker 1": _here(A), "Speaker 2": _here(B, "SPEAKER_01")}

    lesson = teach([], heard, {"Speaker 1": "Ann", "Speaker 2": "Boris"}, heard)

    assert _people(lesson.profiles) == {"Ann": [A], "Boris": [B]}


@pytest.mark.parametrize("label", ["Ann", "Speaker 1"])
@pytest.mark.parametrize(("nudge", "replaced"), [(0, True), (1, False)], ids=["at", "above"])
def test_a_recording_learned_again_gives_its_voice_anew(monkeypatch, label, nudge, replaced):
    """Unless it is another voice. Another note of the recording may count its speakers in another
    order, or an earlier recording had this one's name: which of the two is hers, nobody can say."""
    edge = _cosine(A, _like_a(0.5))
    monkeypatch.setattr(_learning, "UNLIKE_SIMILARITY", np.nextafter(edge, 2) if nudge else edge)
    ann = VoiceProfile("id-Ann", "Ann", (_here(_like_a(0.5), "SPEAKER_02"),))

    lesson = teach([ann], {label: _here(A)}, {label: "Ann"}, [label])

    assert lesson.missed == ({} if replaced else {label: UNLIKE})
    [again] = lesson.profiles
    assert again.samples == ((_here(A),) if replaced else ann.samples)


@pytest.mark.parametrize(("elsewhere", "hers"), [(A, True), (B, False)], ids=["hers", "not hers"])
def test_her_other_calls_tell_which_voice_of_this_one_is_hers(elsewhere, hers):
    other = VoiceSample(elsewhere, "another call", "SPEAKER_00")
    ann = VoiceProfile("id-Ann", "Ann", (other, _here(B, "SPEAKER_01")))

    lesson = teach([ann], {"Ann": _here(A)}, {"Ann": "Ann"}, ["Ann"])

    [again] = lesson.profiles
    assert again.samples == ((other, _here(A)) if hers else ann.samples)
    assert lesson.missed == ({} if hers else {"Ann": UNLIKE})


def test_a_person_under_two_labels_is_known_by_both_voices():
    heard = {"Speaker 1": _here(A), "Speaker 2": _here(NEAR_A, "SPEAKER_01")}

    lesson = teach([], heard, dict.fromkeys(heard, "Ann"), heard)

    assert _people(lesson.profiles) == {"Ann": [A, NEAR_A]}


def test_one_voice_under_two_labels_is_kept_once():
    heard = {"Speaker 1": _here(A), "Speaker 2": _here(A)}

    assert _people(teach([], heard, dict.fromkeys(heard, "Ann"), heard).profiles) == {"Ann": [A]}


def _known_from_here(name: str, vector: tuple[float, ...]) -> VoiceProfile:
    return VoiceProfile(id=f"id-{name}", name=name, samples=(_here(vector),))


@pytest.mark.parametrize("asked", [True, False])
def test_only_a_name_asked_for_takes_a_sample_from_another(asked):
    """An older note says Ana still, and is learned for somebody else in it."""
    anna = _known_from_here("Anna", A)

    lesson = teach([anna], {"Ana": _here(A)}, {"Ana": "Ana"}, ["Ana"] if asked else [])

    if asked:
        assert (_people(lesson.profiles), lesson.taken) == ({"Ana": [A]}, {("Anna", "Ana"): 1})
    else:
        assert (lesson.profiles, lesson.taken) == ([anna], {})
        assert lesson.missed == {"Ana": Refusal("their voice is the one known as Anna", "Anna")}


@pytest.mark.parametrize(("nudge", "taken"), [(0, True), (1, False)], ids=["at", "above"])
def test_a_sample_of_this_recording_is_told_by_its_voice(monkeypatch, nudge, taken):
    """Another person of the same recording was learned as Ana, under whatever number."""
    edge = _cosine(A, _like_a(0.8))
    monkeypatch.setattr(_learning, "PERSON_SIMILARITY", np.nextafter(edge, 2) if nudge else edge)
    ana = _known_from_here("Ana", _like_a(0.8))

    lesson = teach([ana], {"Anna": _here(A)}, {"Anna": "Anna"}, ["Anna"])

    assert lesson.taken == ({("Ana", "Anna"): 1} if taken else {})
    assert _people(lesson.profiles) == {
        **({} if taken else {"Ana": [_like_a(0.8)]}),
        "Anna": [A],
    }


def test_a_name_typed_for_a_number_takes_nobodys_sample_of_this_recording():
    """In another note of it Speaker 2 may be Ann, and nothing in that one says so."""
    ann = _known_from_here("Ann", A)

    lesson = teach([ann], {"Speaker 2": _here(A)}, {"Speaker 2": "Boris"}, ["Speaker 2"])

    assert (lesson.profiles, lesson.taken) == ([ann], {})
    assert lesson.missed == {"Speaker 2": Refusal("their voice is the one known as Ann", "Ann")}


@pytest.mark.parametrize(("nudge", "hers"), [(0, True), (1, False)], ids=["at", "above"])
def test_a_person_called_anew_is_told_by_their_voice(monkeypatch, nudge, hers):
    """Under that, somebody else may have been called Ann in this note: by hand, or by `--with`."""
    edge = _cosine(A, _like_a(0.8))
    monkeypatch.setattr(_learning, "PERSON_SIMILARITY", np.nextafter(edge, 2) if nudge else edge)
    ann = _profile("Ann", _like_a(0.8), _like_a(0.7))

    lesson = teach([ann], {"Ann": _here(A)}, {"Ann": "Anya"}, ["Ann"])

    assert lesson.taken == ({("Ann", "Anya"): 2} if hers else {})
    assert _people(lesson.profiles) == (
        {"Anya": [_like_a(0.8), _like_a(0.7), A]}
        if hers
        else {"Ann": [_like_a(0.8), _like_a(0.7)], "Anya": [A]}
    )


@pytest.mark.parametrize(("nudge", "goes"), [(0, True), (1, False)], ids=["at", "above"])
def test_what_is_not_likely_the_voice_stays_with_the_old_name(monkeypatch, nudge, goes):
    """Two people may be half alike, and after a slip and its correction one had them both."""
    edge = _cosine(A, _like_a(0.6))
    monkeypatch.setattr(_learning, "LIKELY_SIMILARITY", np.nextafter(edge, 2) if nudge else edge)
    ann = _profile("Ann", A, _like_a(0.6))

    lesson = teach([ann], {"Ann": _here(A)}, {"Ann": "Anya"}, ["Ann"])

    assert lesson.taken == {("Ann", "Anya"): 2 if goes else 1}
    assert [profile.name for profile in lesson.profiles] == (["Anya"] if goes else ["Ann", "Anya"])


@pytest.mark.parametrize("name", ["mira", "Room 1"], ids=["my own", "of a microphone"])
@pytest.mark.parametrize("asked", [True, False])
def test_a_person_under_a_name_nobody_can_say_goes_by_the_new_one(name, asked):
    """They were learned as Mira before I took the name, or by a version that had no rooms."""
    known = _profile(name, A, NEAR_A, B)

    lesson = teach(
        [known], {"Ann": _here(A)}, {"Ann": "Ann"}, ["Ann"] if asked else [], ["You", "Mira"]
    )

    assert _people(lesson.profiles) == {name: [B], "Ann": [A, NEAR_A, A]}
    assert lesson.taken == {(name, "Ann"): 2}


def test_two_people_an_older_version_told_by_a_capital_stay_two():
    known = [_profile("Ann", A), _profile("ann", B)]

    lesson = teach(known, {"Cleo": _here(C)}, {"Cleo": "Cleo"}, ["Cleo"])

    assert _people(lesson.profiles) == {"Ann": [A], "ann": [B], "Cleo": [C]}


def test_a_sample_goes_to_whoever_it_is_more_like():
    """Both were learned from this recording as Ana, one of them badly."""
    ana = VoiceProfile("1", "Ana", (_here(A), _here(_like_a(0.85), "SPEAKER_01")))
    heard = {"Anna": _here(A), "Boris": _here(_like_a(0.85), "SPEAKER_01")}

    lesson = teach([ana], heard, {"Anna": "Anna", "Boris": "Boris"}, heard)

    assert lesson.taken == {("Ana", "Anna"): 1, ("Ana", "Boris"): 1}


@pytest.mark.parametrize(("nudge", "learned"), [(0, True), (1, False)], ids=["at", "above"])
def test_a_voice_nothing_like_the_one_known_by_the_name_is_not_learned(monkeypatch, nudge, learned):
    edge = _cosine(A, _like_a(0.5))
    monkeypatch.setattr(_learning, "UNLIKE_SIMILARITY", np.nextafter(edge, 2) if nudge else edge)
    ann = _profile("Ann", B, _like_a(0.5))

    lesson = teach([ann], {"Speaker 1": _here(A)}, {"Speaker 1": "Ann"}, ["Speaker 1"])

    assert lesson.missed == ({} if learned else {"Speaker 1": UNLIKE})
    assert len(lesson.profiles[0].samples) == (3 if learned else 2)


@pytest.mark.parametrize(("nudge", "learned"), [(0, False), (1, True)], ids=["at", "above"])
def test_a_voice_known_by_another_name_is_not_learned(monkeypatch, nudge, learned):
    edge = _cosine(A, _like_a(0.8))
    monkeypatch.setattr(_learning, "PERSON_SIMILARITY", np.nextafter(edge, 2) if nudge else edge)
    known = [_profile("Cleo", C), _profile("Ann", B, _like_a(0.8))]

    lesson = teach(known, {"Speaker 1": _here(A)}, {"Speaker 1": "Boris"}, ["Speaker 1"])

    assert lesson.missed == (
        {} if learned else {"Speaker 1": Refusal("their voice is the one known as Ann", "Ann")}
    )
    assert _people(lesson.profiles) == _people(known) | ({"Boris": [A]} if learned else {})


@pytest.mark.parametrize(("nudge", "learned"), [(0, True), (1, False)], ids=["at", "above"])
def test_unless_it_is_clearly_more_like_the_one_known_by_this(monkeypatch, nudge, learned):
    """One voice in two profiles names nobody, and one more sample of it would not help."""
    margin = _cosine(A, A) - _cosine(A, _like_a(0.82))
    monkeypatch.setattr(_learning, "PERSON_MARGIN", np.nextafter(margin, 2) if nudge else margin)
    known = [_profile("Ann", A), _profile("Anya", _like_a(0.82))]

    lesson = teach(known, {"Ann": _here(A)}, {"Ann": "Ann"}, ["Ann"])

    assert lesson.missed == (
        {} if learned else {"Ann": Refusal("their voice is the one known as Anya", "Anya")}
    )


def test_a_name_refused_takes_nothing_and_the_others_are_asked_again():
    """Ann and Boris change places, and Boris is known by yet another voice."""
    known = [_profile("Ann", A), _profile("Boris", B, C)]
    heard = {"Ann": _here(A), "Boris": _here(B, "SPEAKER_01")}

    lesson = teach(known, heard, {"Ann": "Boris", "Boris": "Ann"}, heard)

    assert (lesson.profiles, lesson.taken) == (known, {})
    assert lesson.missed == {"Ann": UNLIKE, "Boris": UNLIKE}


@pytest.mark.parametrize(
    ("voice", "holds"), [(B, False), (NEAR_A, True), (None, True)], ids=["another", "hers", "none"]
)
def test_a_name_goes_into_the_note_unless_another_voice_there_has_it(voice, holds):
    """Somebody may say too little for a voice, and then nothing speaks against the name."""
    voices = {"Ann": A} | ({"Speaker 1": voice} if voice else {})

    assert names_that_hold({"Speaker 1": "Ann"}, voices) == ({"Speaker 1": "Ann"} if holds else {})


def test_a_name_in_the_note_is_the_one_typed_however_its_letters_came():
    """An earlier version left the accent a letter of its own."""
    assert names_that_hold({"Speaker 1": "Jos\u00e9"}, {"Speaker 1": A, "Jose\u0301": B}) == {}


def test_neither_of_two_unlike_voices_gets_the_name_typed_for_both():
    typed = {"Speaker 1": "Ann", "Speaker 2": "Ann", "Speaker 3": "Cleo"}

    held = names_that_hold(typed, {"Speaker 1": A, "Speaker 2": B, "Speaker 3": C})

    assert held == {"Speaker 3": "Cleo"}


def test_a_name_that_was_to_be_free_is_not():
    """Ann was to be Boris, but he is there already."""
    typed = {"Ann": "Boris", "Speaker 1": "Ann"}

    assert names_that_hold(typed, {"Ann": A, "Boris": B, "Speaker 1": C}) == {}


@pytest.mark.parametrize(("nudge", "holds"), [(0, True), (1, False)], ids=["at", "above"])
def test_two_labels_are_one_person_by_how_alike_they_are(monkeypatch, nudge, holds):
    edge = _cosine(A, _like_a(0.5))
    monkeypatch.setattr(_learning, "UNLIKE_SIMILARITY", np.nextafter(edge, 2) if nudge else edge)

    held = names_that_hold({"Speaker 1": "Ann"}, {"Ann": A, "Speaker 1": _like_a(0.5)})

    assert held == ({"Speaker 1": "Ann"} if holds else {})
