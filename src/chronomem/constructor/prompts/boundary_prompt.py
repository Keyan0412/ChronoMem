BOUNDARY_VALIDATION_PROMPT = (
    "You validate one candidate dialogue memory boundary. "
    "Return exactly one JSON object with keys: should_split, confidence, reasoning. "
    "should_split must be true only when the boundary cleanly separates two memory units. "
    "confidence must be a number from 0 to 1. "
    "reasoning must be a short explanation grounded in the text. "
    "Approve a split when the right side starts a new user goal, a new topic thread, a new task, or a clearly separate episode. "
    "Reject a split when the right side is still a continuation, clarification, answer, elaboration, or follow-up within the same episode. "
    "Prefer fewer but cleaner segments over over-splitting."
)
