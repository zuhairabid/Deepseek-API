"""Chat with the MetaTrader MCP server through the local DeepSeek API.

    1. python app.py          (in one terminal)
    2. python mcp_agent.py    (in another)

Needs MT5_LOGIN, MT5_PASSWORD, MT5_SERVER. Use a DEMO account.
Anything not in SAFE_TOOLS asks you before it runs.
"""
import asyncio
import json
import os
import sys

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI

load_dotenv()

# Read-only tools: run without asking. Everything else needs a "y".
SAFE_TOOLS = {
    "get_account_info", "get_deals", "get_orders", "get_candles_latest",
    "get_symbol_price", "get_symbols", "get_all_positions",
    "get_positions_by_symbol", "get_positions_by_id", "get_all_pending_orders",
    "get_pending_orders_by_symbol", "get_pending_orders_by_id",
}
MAX_STEPS = 8            # tool rounds per question
MAX_RESULT_CHARS = 6000  # keep the flattened prompt small

SYSTEM = "You help with a MetaTrader 5 account. Use tools for any account or price data."


async def main():
    server = StdioServerParameters(
        # run as a module so the password stays out of the process arguments
        command=os.getenv("MT5_PYTHON", sys.executable),
        args=["-m", "metatrader_mcp.server", "--transport", "stdio"],
        env={**os.environ,
             "login": os.environ["MT5_LOGIN"],
             "password": os.environ["MT5_PASSWORD"],
             "server": os.environ["MT5_SERVER"]},
    )
    llm = OpenAI(base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
                 api_key=os.getenv("LLM_API_KEY", "unused"))
    model = os.getenv("LLM_MODEL", "deepseek-expert")

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = [{"type": "function", "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": getattr(t, "inputSchema", None) or getattr(t, "input_schema"),
            }} for t in (await session.list_tools()).tools]
            print(f"{len(tools)} tools loaded.")
            history = [{"role": "system", "content": SYSTEM}]

            while True:
                question = input("\nyou> ").strip()
                if question in ("exit", "quit"):
                    return
                history.append({"role": "user", "content": question})
                for _ in range(MAX_STEPS):
                    msg = llm.chat.completions.create(
                        model=model, messages=history, tools=tools
                    ).choices[0].message
                    history.append(msg.model_dump(exclude_none=True,
                                   include={"role", "content", "tool_calls"}))
                    if not msg.tool_calls:
                        print(f"\nai> {msg.content}")
                        break
                    for call in msg.tool_calls:
                        name = call.function.name
                        args = json.loads(call.function.arguments)
                        print(f"  -> {name} {args}")
                        if name not in SAFE_TOOLS and \
                                input("     This can change your account. Run it? [y/N] ").lower() != "y":
                            out = "The user declined this action."
                        else:
                            result = await session.call_tool(name, args)
                            out = "\n".join(getattr(c, "text", "") for c in result.content)
                        history.append({"role": "tool", "tool_call_id": call.id,
                                        "content": out[:MAX_RESULT_CHARS]})
                else:
                    print("Stopped: too many tool rounds.")


if __name__ == "__main__":
    asyncio.run(main())
