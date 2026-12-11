
from src.generation.llm import generate_answer

test_chunks = [
    {
        "document_name": "rag_introduction.txt",
        "text": "RAG stands for Retrieval-Augmented Generation. "
                "It combines information retrieval with text generation."
    }
]

result = generate_answer(
    question="What does RAG stand for?",
    retrieved_chunks=test_chunks
)

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nGENERATION TIME:")
print(f"{result['generation_time']:.2f} seconds")

print("\nMODEL:")
print(result["model"])
