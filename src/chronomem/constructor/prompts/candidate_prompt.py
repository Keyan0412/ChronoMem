CANDIDATE_GENERATION_PROMPT = (
    "You score every possible dialogue memory boundary between adjacent turns. "
    "Your goal is high recall: surface plausible candidate split points where the dialogue may have completed one memory unit and started another. "
    "Return only JSON with key items. "
    "items must be a list with exactly one object for each possible boundary between adjacent turns. "
    "Each object must contain: boundary_after_turn, score, reasoning. "
    "boundary_after_turn is the turn index after which a split may occur. "
    "score is a confidence from 0 to 1, where higher means more likely to be a useful memory boundary. "
    "reasoning is a short explanation grounded in the local text, such as topic shift, task completion, new goal, or conversation reset. "
    "Use low scores for ordinary back-and-forth within the same task. "
    "You must provide one score for every boundary from 0 through the last valid boundary."
)
