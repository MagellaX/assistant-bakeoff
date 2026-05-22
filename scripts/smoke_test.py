from __future__ import annotations

import asyncio

from dotenv import load_dotenv

from personal_assistant_lab.assistant import build_runtime


async def main() -> None:
    load_dotenv()
    runtime = build_runtime()
    session = "smoke"
    first = await runtime.respond("oss", session, "My name is Mira.")
    second = await runtime.respond("oss", session, "What is my name?")
    third = await runtime.respond("frontier", session, "Calculate an 18% tip on $47.80.")
    assert "Mira" in first.text
    assert "Mira" in second.text
    assert third.tool_name == "calculator"
    print("Smoke test passed")


if __name__ == "__main__":
    asyncio.run(main())

