"""The smallest run: one prompt, Haiku, on your logged-in Claude subscription.

uv run examples/hello.py
"""

from pydantic_ai import Agent

from pydantic_ai_claude_sdk import ClaudeCodeModel

agent = Agent(ClaudeCodeModel("haiku"), instructions="Answer in one short sentence.")
result = agent.run_sync("What is the capital of Portugal?")
print(result.output)
print(result.usage)
