"""
================================================================================
EXERCISE 1: Hello World Agent 🤖
================================================================================

GOAL:
    Create your very first agent using the Microsoft Agent Framework.
    The agent receives a message and returns a response from an LLM.

WHAT YOU'LL LEARN:
    - How to install and import the agent-framework package
    - How to configure a chat client (OpenAI or Azure OpenAI)
    - How to create an Agent with instructions
    - How to run an agent and get a response
    - How to use streaming for real-time output

PREREQUISITES:
    1. Python 3.10+
    2. Install the LATEST framework (the --pre flag is important!):
       pip install agent-framework --pre --upgrade

    3. Set your API key (choose ONE option):

       Option A - OpenAI:
           export OPENAI_API_KEY="sk-..."
           (Windows: set OPENAI_API_KEY=sk-...)

       Option B - Azure OpenAI:
           export AZURE_AI_PROJECT_ENDPOINT="https://your-resource.openai.azure.com/"
           export AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME="gpt-4o-mini"
           (Also: pip install azure-identity)

TROUBLESHOOTING:
    If you get: AttributeError: '...' object has no attribute 'as_agent'
    → Your package is too old! Run:
      pip install agent-framework --pre --upgrade

    Check your version with:
      pip show agent-framework-core

    The 'as_agent' method requires version >= 1.0.0b260116 (January 16, 2026).
    Older versions used 'create_agent' instead.

DOCUMENTATION:
    https://learn.microsoft.com/agent-framework/overview/
    https://learn.microsoft.com/agent-framework/agents/providers/openai

================================================================================
"""


"""
================================================================================
DOCUMENTATION
================================================================================

AzureOpenAIResponsesClient is a client SDK class used to send prompts and tool calls to the Azure OpenAI Responses API.
It is the core communication layer between a Microsoft Agent Framework agent and Azure OpenAI models (GPT-4.1, GPT-4o, etc.).
In short:
Agent logic → AzureOpenAIResponsesClient → Azure OpenAI model → structured response

Authenticate with Azure OpenAI

Call the Responses API (not legacy Chat Completions)
Send:
    User messages
    System instructions
    Tool / function schemas

Receive:
    Model outputs
    Tool calls
    Structured responses (JSON, text, reasoning)
================================================================================
    
await is a Python keyword used to pause an async function until an asynchronous operation completes, without blocking the program.
In one line:
await = pause here, let the event loop run other tasks, then resume

Asynchronous means:
👉 a task can start, pause while waiting, and let other tasks run, then resume later.

In one line:
Asynchronous execution does not block the program while waiting for slow operations (I/O, network, timers).
================================================================================
means:
Define an asynchronous function named main that returns nothing (None) and must be executed by an event loop.
Breakdown (Keyword by Keyword)
async
    Declares the function as asynchronous
    The function becomes a coroutine
    Can use await inside

def main()
    Defines a function called main
    Conventionally used as the program entry point

-> None
    Type hint
    Indicates the function returns no value
    Used for readability and static analysis
    Has no runtime effect
================================================================================

"""


import asyncio
import os

from agent_framework.azure import AzureOpenAIResponsesClient
from azure.identity import AzureCliCredential

from dotenv import load_dotenv
load_dotenv(override=True)

"""
Hello Agent — Simplest possible agent

This sample creates a minimal agent using AzureOpenAIResponsesClient via an
Azure AI Foundry project endpoint, and runs it in both non-streaming and streaming modes.

There are XML tags in all of the get started samples, those are used to display the same code in the docs repo.

Environment variables:
  AZURE_OPENAI_ENDPOINT        — Your Azure AI Foundry project endpoint
  AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME — Model deployment name (e.g. gpt-4o)

  OpenAIChatClient vs AzureOpenAIResponsesClient =
"""

async def main()-> None:

    # credential = AzureCliCredential() # Azure credential to connect to agent 
    client =  AzureOpenAIResponsesClient( # AzureOpenAIResponsesClient  
        endpoint= os.getenv("AZURE_OPENAI_ENDPOINT"),
        deployment_name= os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
        # credential= credential
        # project_endpoint= 
        api_key =os.getenv("AZURE_OPENAI_API_KEY"),
        
    )

#     client = AzureOpenAIResponsesClient(
#     endpoint="https://financial-advisor-hpd-resource.openai.azure.com",
#     deployment_name="gpt-41-financial-orch",
#     api_key="3b88oPj5EHWOTr0LtOJ0bjEwQLWDyj4GXw8QcUowuQcGRKk5tkN3JQQJ99CBACfhMk5XJ3w3AAAAACOGUyV0",  # ← use your API key, NOT AzureCliCredential
# )
    agent = client.as_agent( # Agent creation: client = configuration AI Agent connection(endpoint + models/deployment_name) / name = name of the agent / Instructions = what agent should do (str)
        name =  "HelloAgent",
        instructions = "You are a friendly assistant. Keep your answers brief.",
    )
    # Non-streaming: get the complete response at once / directly return result in a string format
    result  = await agent.run("what is the capital of France?") # await = pause here, let the event loop run other tasks, then resume /  agent = agent name + instruction + connection endpoint/models  / run = trun() is an asynchronous method of an agent object that starts the agent’s execution loop (reasoning → tool calls → model calls → final output).
    print(f"Agent: {result}")

    # Stream: receive tokens as they are generated
    print("Agent (streaming): ", end="", flush=True)
    async for chunk in agent.run("Tell me a one-sentence func fact.", stream=True):
        if chunk.text: # if chunk has text and it's true then : 
            print(chunk.text, end="", flush=True) #print the text 
    print()  

if __name__ == "__main__":
    asyncio.run(main())



"""
The docs clearly show client.as_agent() should work. 
The issue is likely a version mismatch — 
you may have an older version of the package installed. 
Let me check what versions exist and also look at the alternative Agent() constructor pattern:
Now I can see the issue. The as_agent method was introduced in the January 16, 2026 release (1.0.0b260116). 
Before that version, the method was called create_agent. You likely have an older version installed. 
Let me also check what version you might have and provide a fixed exercise:


"""