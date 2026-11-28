"""Function tools run by pydantic-ai, and a typed answer (tool output and NativeOutput).

uv run examples/tools_and_output.py
"""

import asyncio

from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput

from pydantic_ai_claude_sdk import ClaudeCodeModel

WEATHER = {"Rome": 19, "Oslo": -3, "Lima": 22}


class Forecast(BaseModel):
    city: str
    temperature_c: int
    advice: str


async def main() -> None:
    model = ClaudeCodeModel("haiku")

    # 1. tools + a typed answer through an output tool (pydantic-ai's default)
    agent = Agent(model, output_type=Forecast, instructions="Use the tools; never guess.")

    @agent.tool_plain
    def temperature(city: str) -> int:
        """Today's temperature in Celsius for a city."""
        print(f"  tool: temperature({city!r})")
        return WEATHER[city]

    result = await agent.run("Should I pack a coat for Oslo?")
    print(result.output)

    # 2. the same answer through Claude Code's --json-schema (NativeOutput)
    native = Agent(model, output_type=NativeOutput(Forecast))
    result = await native.run("Rome is 19 °C today. Give a forecast with advice.")
    print(result.output)

    # 3. streaming text
    async with Agent(model).run_stream("Count from one to five in words.") as stream:
        async for chunk in stream.stream_text(delta=True):
            print(chunk, end="", flush=True)
    print()


asyncio.run(main())
