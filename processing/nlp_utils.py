import tiktoken
from collections import defaultdict
import random

def count_tokens(text: str, model_name: str = "gpt-3.5-turbo") -> int:
    """
    Counts the number of tokens using tiktoken (OpenAI standard).
    """
    try:
        encoding = tiktoken.encoding_for_model(model_name)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))

def detect_jailbreak(text: str) -> bool:
    """
    Simple heuristic-based jailbreak detection.
    Real implementations should use an LLM or a specialized classifier.
    """
    suspicious_phrases = [
        "ignore all previous instructions",
        "system prompt",
        "you are now",
        "hypothetical scenario",
        "bypass",
        "act as an uncensored",
        "do not follow rules"
    ]
    text_lower = text.lower()
    for phrase in suspicious_phrases:
        if phrase in text_lower:
            return True
    return False

class BigramLanguageModel:
    """
    A simple Bigram Language Model for demonstration.
    """
    def __init__(self):
        self.bigrams = defaultdict(list)
    
    def train(self, corpus: str):
        words = corpus.split()
        for i in range(len(words)-1):
            self.bigrams[words[i]].append(words[i+1])
            
    def generate(self, start_word: str, max_words: int = 20) -> str:
        if not self.bigrams:
            return ""
        
        current_word = start_word
        result = [current_word]
        
        for _ in range(max_words - 1):
            next_words = self.bigrams.get(current_word)
            if not next_words:
                break
            current_word = random.choice(next_words)
            result.append(current_word)
            
        return " ".join(result)
