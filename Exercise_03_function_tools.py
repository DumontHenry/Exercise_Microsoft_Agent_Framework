"""
================================================================================
EXERCISE 3: Function Tools 🛠️
================================================================================

GOAL:
    Give your agent the ability to call YOUR Python functions.
    This is the most important concept in agentic AI — it's how agents
    interact with the real world (databases, APIs, calculations, etc.)

WHAT YOU'LL LEARN:
    - How to define function tools for agents
    - How type annotations become the tool's schema
    - How the agent decides WHEN to call your function
    - How to provide multiple tools
    - How to use an agent as a tool for another agent

PREREQUISITES:
    - Completed Exercises 1 & 2
    - pip install agent-framework --pre
    - OPENAI_API_KEY set in environment

DOCUMENTATION:
    https://learn.microsoft.com/agent-framework/agents/tools/
    https://learn.microsoft.com/agent-framework/agents/tools/function-tools

================================================================================
"""

"""
================================================================================
DOCUMENTATION
================================================================================


One-Line Summary (Very Simple)
OpenAIChatClient = simple chat (ask → answer)
AzureOpenAIResponsesClient = agent-ready engine (reason → tools → answer)

Simple Definitions
================================================================================
OpenAIChatClient
    Talks to a chat model
    Sends messages → gets text back
    Single-step interaction
    Best for basic chatbots
    Mental model:
    “Ask a question, get a reply”
================================================================================
AzureOpenAIResponsesClient
    Talks to the Responses API
    Supports agents, tools, loops, streaming
    Multi-step reasoning
    Built for Microsoft Agent Framework
    Mental model:
    “Think, act, call tools, then answer”
================================================================================

One-Sentence Technical Definition
    OpenAIChatClient: A legacy client for single-turn or multi-turn chat completions.
    AzureOpenAIResponsesClient: A modern client for agent-oriented, multi-modal, tool-aware AI workflows using the Responses API.

Final Mental Shortcut
    ChatClient = conversation
    ResponsesClient = execution engine

AzureOpenAIChatClient = 
    Azure-hosted version of classic chat (messages → text reply)
    It is not agent-native and not designed for tool orchestration.
Mental Model
    “Talk to a model hosted on Azure, get text back.”

| Client                         | Purpose            | Complexity |
| ------------------------------ | ------------------ | ---------- |
| **AzureOpenAIChatClient**      | Chatbots on Azure  | Simple     |
| **OpenAIChatClient**           | Chatbots on OpenAI | Simple     |
| **AzureOpenAIResponsesClient** | Agents & workflows | Advanced   |


"""

import asyncio
import os

from agent_framework.azure import AzureOpenAIResponsesClient
from agent_framework.openai import OpenAIChatClient
from azure.identity import AzureCliCredential
from dotenv import load_dotenv
from typing import Annotated
from agent_framework import tool
from pydantic import Field


load_dotenv(override=True)

@tool(name="weather_tool", description="Retrieves weather information for any location")
def get_weather(
    location: Annotated[str, Field(description="The location to get the weather for.")],
) -> str:
    return f"The weather in {location} is cloudy with a high of 15°C."


async def main()->None:
    client = AzureOpenAIResponsesClient(
    endpoint= os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key= os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name= os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME")
    )

    # ══════════════════════════════════════════════
    # AGENT 1: Function tool (local Python function)
    # ══════════════════════════════════════════════

    # Agent using Function tools from Python local code
    agent = client.as_agent(
        name = "MainStar",
        instructions=            
        """
        You are a helpful weather assistant. 
        Use the get_weather tool to answer questions about weather. 
        Always report the weather clearly """,
        tools=[get_weather],
    )
    result = await agent.run("What is the weather like in Amsterdam?")
    print(result.text)

# ══════════════════════════════════════════════
    # AGENT 2: Web search tool
# ══════════════════════════════════════════════

    
    web_search_tool = client.get_web_search_tool(
        user_location={"country": "BE"},  # ISO country code for Belgium
    )
    # Agent using websearch tools Function 
    agent2 = client.as_agent(
    name = "Websearcher",
    instructions=            
    """
    You are a helpful weather assistant. 
    Use the get_weather tool to answer questions about weather. 
    Always report the weather clearly """,
    tools= [web_search_tool],
)
    stream = False
    """
    the agent doesn't wait for the entire response to be generated. Instead, it sends the response back piece by piece as the LLM generates tokens. 
    Each piece is called a chunk.
    
    Think of it like watching someone type in a chat — you see words appear one by one instead of waiting for the whole message.
    
    Each chunk is an AgentResponseUpdate object. It has a .text property that contains the text fragment for that piece (sometimes it's None for non-text updates, which is why we check if chunk.text).
    
    flush=True
    This is a Python print() parameter. 
    By default, Python buffers output — it collects text internally and only writes it to the screen when it hits a newline (\n). 
    Since we use end="" (no newline after each print), without flush=True nothing would appear on screen until the very end.
    flush=True forces Python to display the text immediately after each chunk, so you get the live "typing" effect.
    """

    if stream:
        # Streaming mode: print tokens as they arrive
        print("Agent 2 (web search, streaming): ", end="")
        async for chunk in agent2.run("What is the weather like in Brussels?", stream=True):
            if chunk.text:
                print(chunk.text, end="", flush=True)
        print()  # newline at the end
    else:
        # Non-streaming mode: wait for full response
        response = await agent2.run("What is the weather like in Brussels?")
        print(f"Agent 2 (web search): {response}")

if __name__ == "__main__":
    asyncio.run(main())
