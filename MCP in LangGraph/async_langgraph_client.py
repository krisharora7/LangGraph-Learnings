# async backend.py

from langgraph.graph import StateGraph, START
from langchain.mcp import MCPAdapter
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
import asyncio

load_dotenv()

# -------------------
# 1. LLM
# -------------------
llm = ChatGroq(model='openai/gpt-oss-20b')

# -------------------
SERVERS = {
    'ExpenseTracker':{
        'transport': 'stdio',
        'command': r'C:\Users\krish\OneDrive\Desktop\LangChain\AI\Scripts\python.exe',
        'args': ["C:/Users/krish/OneDrive/Desktop/MCP-Learning/expense_tracker_server.py"]
    },
    'remote-server':{
        'transport': 'streamable-http',
        'url':'https://sample-remote-server.fastmcp.app/mcp'
    }
}

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def build_graph(tools):
    llm_with_tools = llm.bind_tools(tools)
    async def chat_node(state: ChatState):
        """LLM node that may answer or request a tool call."""
        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges("chat_node",tools_condition)
    graph.add_edge('tools', 'chat_node')

    chatbot = graph.compile()
    return chatbot


async def main():
    async with MCPAdapter({'mcpServers': SERVERS}) as adapter:
        tools = await adapter.list_tools()
        # print('Tools -> \n', tools)

        chatbot = await build_graph(tools)
        
        # running the graph
        result = await chatbot.ainvoke({'messages': [HumanMessage(content='summarise all my expenses and tell me a random number between 3 and 63 using tool and tell em what you used')]})
        print(result['messages'][-1].content)

if __name__ == '__main__':
    asyncio.run(main())