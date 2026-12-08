# Prompts

Every prompt the agent uses lives here as a versioned file. No prompt text is hard-coded in Python.

Naming: `<node>.v<N>.md`, for example `classify.v1.md` or `draft_reply.v1.md`. A changed prompt gets a new version number, so eval reports can say exactly which prompt produced which score.

Prompts arrive in week 2, together with the agent graph.
