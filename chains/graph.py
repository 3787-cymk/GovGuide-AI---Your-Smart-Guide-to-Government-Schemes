from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from processing.nlp_utils import detect_jailbreak, count_tokens
from llm_setup.builder import get_llm

class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    original_language: str
    translated_question: str
    retrieved_docs: List[Document]
    final_answer: str
    token_usage: int
    is_jailbreak: bool
    image_caption: str

def check_jailbreak(state: GraphState):
    """Check for prompt injection attempts."""
    is_jailbreak = detect_jailbreak(state["question"])
    return {"is_jailbreak": is_jailbreak}

def translate_to_english(state: GraphState):
    """Translate the input question to English if it's not."""
    if state["original_language"] == "en-US":
        return {"translated_question": state["question"]}
        
    llm = get_llm()
    prompt = f"Translate the following text into English. Output only the translation.\n\nText:\n{state['question']}"
    response = llm.invoke(prompt)
    if hasattr(response, "content"):
        return {"translated_question": response.content.strip()}
    return {"translated_question": str(response).strip()}



def generate_answer(state: GraphState):
    """Generate final answer using retrieved context."""
    llm = get_llm()
    context = "\n\n".join([doc.page_content for doc in state["retrieved_docs"]])
    
    # Optional image context
    img_context = f"\nYhe user also provided an image which was analyzed as: {state['image_caption']}" if state.get("image_caption") else ""
    
    prompt = f"""You are an expert assistant for Indian Government Schemes.

Use the context to answer the question.
Provide answer in this format:
Scheme Name:
Benefits:
Eligibility:
How to Apply:

Context:
{context}
{img_context}

Question:
{state['translated_question']}

Answer:
"""
    response = llm.invoke(prompt)
    answer_text = response.content if hasattr(response, "content") else str(response)
    
    return {"final_answer": answer_text}

def translate_output(state: GraphState):
    """Translate output back to requested language."""
    if state["original_language"] == "en-US":
        return {"final_answer": state["final_answer"]}
        
    llm = get_llm()
    # Map to name for LLM instruction
    lang_name_map = {"hi-IN": "Hindi", "pa-IN": "Punjabi"}
    target = lang_name_map.get(state["original_language"], "English")
    
    prompt = f"Translate the following text into {target}. Keep meaning accurate.\n\nText:\n{state['final_answer']}"
    response = llm.invoke(prompt)
    text = response.content if hasattr(response, "content") else str(response)
    
    return {"final_answer": text}

def count_final_tokens(state: GraphState):
    t_in = count_tokens(state["question"])
    t_out = count_tokens(state["final_answer"])
    return {"token_usage": t_in + t_out}

def build_workflow(retriever):
    
    def retrieve_info(state: GraphState):
        """Retrieve documents using the configured retriever."""
        docs = retriever.invoke(f"Indian government scheme related to {state['translated_question']}")
        return {"retrieved_docs": docs}
        
    workflow = StateGraph(GraphState)
    
    # Add Nodes
    workflow.add_node("check_jailbreak", check_jailbreak)
    workflow.add_node("translate_to_en", translate_to_english)
    workflow.add_node("retrieve", retrieve_info)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("translate_out", translate_output)
    workflow.add_node("count_tokens", count_final_tokens)
    
    # Define Edges
    workflow.set_entry_point("check_jailbreak")
    
    # Conditional edge after jailbreak
    def route_jailbreak(state: GraphState):
        if state["is_jailbreak"]:
            return "end"
        return "continue"
        
    workflow.add_conditional_edges(
        "check_jailbreak",
        route_jailbreak,
        {
            "end": END,
            "continue": "translate_to_en"
        }
    )
    
    workflow.add_edge("translate_to_en", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "translate_out")
    workflow.add_edge("translate_out", "count_tokens")
    workflow.add_edge("count_tokens", END)
    
    return workflow.compile()
