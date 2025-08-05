from codes.rag_system import SimpleRAG

rag = SimpleRAG()
rag.add_documents(["data/ai_basics.txt", "data/rag_info.txt"])

questions = [
    "What is Artificial Intelligence?",
    "How does RAG work?",
    "What are the advantages of using RAG?",
    "What is the difference between AI and Machine Learning?",
    "What is RAG in AI?"
    "What are some applications of RAG?",
    "How can RAG improve information retrieval?",
    "What is the role of embeddings in RAG?",
    "How does LLaMA 3.2 contribute to RAG?",
    "What are the challenges in implementing RAG?",
    "Can RAG be used for real-time applications?",
    "What is the future of RAG in AI?",
    "How does RAG handle large datasets?",
    "What are the key components of a RAG system?",
    "How does RAG differ from traditional search methods?",
    "What are the ethical considerations in using RAG?",
    "How can RAG be applied in healthcare?",
    "What is the significance of context in RAG?",
    "How does RAG enhance user experience in search engines?",
    "What are the limitations of RAG?",
    "How does RAG integrate with other AI technologies?",
    "What are some best practices for implementing RAG?",
    "How does RAG support multilingual information retrieval?",
    "What is the impact of RAG on data privacy?"

]

print("Testing RAG System:")
print("=" * 50)
for question in questions:
    print(f"\nQuestion: {question}")
    result = rag.ask(question)
    print(f"Answer: {result['answer']}")
    print(f"Sources: {result['sources']}")
    print("-" * 30)
