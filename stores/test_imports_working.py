import sys
try:
    from langchain.retrievers import EnsembleRetriever
    print("SUCCESS")
except ImportError as e:
    print(f"ERROR: {e}")
