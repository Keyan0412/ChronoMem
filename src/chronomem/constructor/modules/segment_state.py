from __future__ import annotations

from collections import Counter
from typing import List, Sequence

from chronomem.constructor.core.schemas import LocalState, SegmentState, Utterance


RELATION_PRIORS = {
    "ask": "introduce",
    "answer": "respond",
    "respond": "respond",
    "elaborate": "elaborate",
    "reflect": "continue",
    "change_topic": "introduce",
}


def aggregate_segment_state(utterances: Sequence[Utterance], local_states: Sequence[LocalState]) -> SegmentState:
    if not utterances or not local_states:
        raise ValueError("Cannot aggregate an empty segment.")

    entity_counter = Counter(e.lower() for ls in local_states for e in ls.salient_entities)
    entities = [e for e, _ in entity_counter.most_common(6)]

    topic_tokens = Counter(tok for ls in local_states for tok in ls.summary_topic.split(" / "))
    stable_parts = [t for t, _ in topic_tokens.most_common(4)]
    stable_topic = " / ".join(stable_parts[:3]) if stable_parts else local_states[0].summary_topic

    focus_topics = [ls.summary_topic for ls in local_states[-3:]]

    open_obligations: List[str] = []
    resolved = set(x for ls in local_states for x in ls.obligation.resolves)
    for ls in local_states:
        for item in ls.obligation.opens:
            if item not in resolved:
                open_obligations.append(item)

    intent_counter = Counter(RELATION_PRIORS.get(ls.intent, "continue") for ls in local_states)
    dominant_relation = intent_counter.most_common(1)[0][0]

    discourse_goal = _infer_discourse_goal(local_states, stable_topic)

    return SegmentState(
        stable_topic=stable_topic,
        discourse_goal=discourse_goal,
        focus_topics=focus_topics,
        entity_core=entities,
        open_obligations=open_obligations,
        dominant_relation=dominant_relation,
    )


def _infer_discourse_goal(local_states: Sequence[LocalState], stable_topic: str) -> str:
    intents = Counter(ls.intent for ls in local_states)
    if intents.get("ask", 0) >= intents.get("answer", 0) and intents.get("ask", 0) >= 2:
        return f"Clarify or request guidance about {stable_topic}"
    if intents.get("answer", 0) + intents.get("elaborate", 0) >= max(2, len(local_states) // 2):
        return f"Explain or solve issues related to {stable_topic}"
    if intents.get("change_topic", 0) > 0:
        return f"Transition discussion around {stable_topic}"
    return f"Develop discussion around {stable_topic}"


def infer_segment_state(utterances: Sequence[Utterance], local_states: Sequence[LocalState] | None = None) -> SegmentState:
    if not utterances:
        raise ValueError("Cannot infer a segment state from an empty segment.")
    if local_states:
        return aggregate_segment_state(utterances, local_states)

    user_texts = [utterance.text.strip() for utterance in utterances if utterance.speaker.lower() == "user" and utterance.text.strip()]
    anchor_text = user_texts[0] if user_texts else utterances[0].text.strip()
    stable_topic = _truncate_text(anchor_text, limit=48) or "dialogue segment"

    final_text = utterances[-1].text.strip()
    discourse_goal = _truncate_text(final_text or stable_topic, limit=72) or f"Develop discussion around {stable_topic}"

    focus_topics = [_truncate_text(utterance.text.strip(), limit=32) for utterance in utterances[-3:] if utterance.text.strip()]
    entity_core = _collect_entities(utterances)

    return SegmentState(
        stable_topic=stable_topic,
        discourse_goal=discourse_goal,
        focus_topics=focus_topics[:3],
        entity_core=entity_core[:6],
        open_obligations=[],
        dominant_relation="continue",
    )


def _truncate_text(text: str, *, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _collect_entities(utterances: Sequence[Utterance]) -> List[str]:
    seen: List[str] = []
    for utterance in utterances:
        for token in utterance.text.replace("\n", " ").split():
            candidate = token.strip(".,!?;:'\"()[]{}")
            if len(candidate) < 3:
                continue
            if not any(char.isalpha() for char in candidate):
                continue
            lowered = candidate.lower()
            if lowered in {item.lower() for item in seen}:
                continue
            seen.append(candidate)
            if len(seen) >= 6:
                return seen
    return seen
