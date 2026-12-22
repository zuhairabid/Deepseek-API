"""Show what an MCP server offers, and optionally call one tool.

    MCP_KEY=your_key python mcp_inspect.py                      # list everything
    MCP_KEY=your_key python mcp_inspect.py TOOL '{"arg": 1}'    # call a tool

MCP_URL defaults to MetaEditor's internal server.
"""
import asyncio
import json
import os
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


async def main():
    url = os.getenv("MCP_URL", "http://127.0.0.1:22345/mcp")
    key = os.getenv("MCP_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            info = await session.initialize()
            if len(sys.argv) > 1:
                args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
                result = await session.call_tool(sys.argv[1], args)
                print("\n".join(getattr(c, "text", str(c)) for c in result.content))
                return
            print(f"SERVER: {info.serverInfo.name}")
            print(f"INSTRUCTIONS:\n{info.instructions or '(none)'}\n")
            tools = (await session.list_tools()).tools
            print(f"{len(tools)} TOOLS")
            for t in tools:
                print(f"\n## {t.name}\n{t.description}\n{json.dumps(t.inputSchema)}")


if __name__ == "__main__":
    asyncio.run(main())
