import asyncio
import os
import sys
from mcp.server import Server, NotificationOptions
import mcp.types as types
from mcp.server.stdio import stdio_server

# Setup app context
import configs.config as config
import processing.documents as document_processing
from stores.chroma import store_embeddings as store_embeddings_chroma
from stores.faiss_store import store_embeddings_faiss
from stores.retriever_builder import build_advanced_retriever
from chains.graph import build_workflow

config.set_envs()

# Init Retriever
raw_documents = document_processing.load_json_to_langchain_document_schema("myschemes_scraped.json")
if config.USE_PARENT_CHILD:
    split_docs = []
else:
    split_docs = document_processing.split_documents(raw_documents)

if config.VECTOR_STORE_TYPE == "faiss":
    base_store = store_embeddings_faiss(split_docs if not config.USE_PARENT_CHILD else [], config.EMBEDDINGS)
else:
    base_store = store_embeddings_chroma(split_docs if not config.USE_PARENT_CHILD else [], config.EMBEDDINGS)

retriever = build_advanced_retriever(
    base_vectorstore=base_store,
    raw_documents=raw_documents,
    chunks=split_docs,
    embeddings=config.EMBEDDINGS
)

rag_workflow = build_workflow(retriever)


server = Server("govtscheme-mcp")

@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """List available tools."""
    return [
        types.Tool(
            name="query_indian_government_schemes",
            description="Searches for and returns information about Indian Government Schemes based on a query.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question about government schemes."
                    }
                },
                "required": ["query"],
            },
        )
    ]

@server.call_tool()
async def handle_call_tool(
    name: str, arguments: dict | None
) -> list[types.TextContent]:
    """Handle tool execution requests."""
    if name == "query_indian_government_schemes":
        query = arguments.get("query")
        if not query:
            raise ValueError("Missing 'query' parameter")

        # Invoke workflow
        state = {
            "question": query,
            "original_language": "en-US",
            "translated_question": "",
            "retrieved_docs": [],
            "final_answer": "",
            "token_usage": 0,
            "is_jailbreak": False,
            "image_caption": ""
        }
        
        result_state = rag_workflow.invoke(state)
        
        if result_state.get("is_jailbreak"):
            return [types.TextContent(type="text", text="Error: Request blocked by safety filters.")]
            
        answer = result_state["final_answer"]
        return [types.TextContent(type="text", text=answer)]
    
    raise ValueError(f"Unknown tool: {name}")

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="govtscheme-mcp",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )

if __name__ == "__main__":
    asyncio.run(main())
