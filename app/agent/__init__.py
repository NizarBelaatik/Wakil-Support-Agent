"""The agent: classify -> tools -> reply -> decision. Built in phase 2.

Planned modules:
- state.py   AgentState (ticket, intent, language, tool results, decision, draft)
- nodes.py   classify, plan_and_act, draft_reply, finalize
- graph.py   build_graph() wiring the nodes, with retry-once-then-escalate on bad tool calls
- llm.py     provider factory (openai / anthropic / ollama) from settings
"""
