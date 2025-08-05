import os
import chromadb
import requests
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
#from langchain.document_loaders import TextLoader, PyPDFLoader
from langchain_community.document_loaders import TextLoader, PyPDFLoader

class SimpleRAG:
    def __init__(self):
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # initialize chromedb client
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )

        # text Splitter for chunking documents
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

    def add_documents(self, file_paths):
        """Add documents to the knowledge base"""
        all_chunks = []
        all_metadatas = []

        for file_path in file_paths:
            if not os.path.exists(file_path):
                print(f"File {file_path} does not exist.")
                continue
            else:
                if file_path.endswith('.pdf'):
                    print(f"Processing {file_path}...")
                    loader = PyPDFLoader(file_path)
                else:
                    loader = TextLoader(file_path)
                
                documents = loader.load()

                # Split the documents into chunks
                chunks = self.text_splitter.split_documents(documents)
                for i, chunk in enumerate(chunks):
                    all_chunks.append(chunk.page_content)
                    all_metadatas.append({
                        "source": file_path,
                        "chunk_index": i
                    })

        # Create embeddings for the chunks
        embeddings = self.embedding_model.encode(all_chunks)

        # Add all chunks and their metadata to the collection
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=all_chunks,
            metadatas=all_metadatas,
            ids=[f"doc_{i}" for i in range(len(all_chunks))]
        )

        print(f"Added {len(all_chunks)} chunks to knowledge base")

    def retrieve_documents(self, query, n_results=3):
        """Retrieve relevant documents for a query"""
        query_embedding = self.embedding_model.encode([query])

        # Search in the chronedb collection
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results,
        )

        return results['documents'][0], results['metadatas'][0]

    def query_llama(self, prompt):
        """Query LLaMA 3.2 using Ollama"""
        url = "http://localhost:11434/api/generate"
        data = {
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        }

        response = requests.post(url, json=data)
        if response.status_code == 200:
            return response.json()['response']
        else:
            raise Exception(f"Error querying LLaMA: {response.status_code} - {response.text}")  
        
    def ask(self, question):
        """Main method to ask a question"""
        # Retrieve relevant documents
        docs, metadata = self.retrieve_documents(question)

        context = "\n\n".join(docs)

        # Prepare the prompt for LLaMA
        prompt = f"""Context Information:
        {context}
        Question: {question}
        Based on the context information above, please provide a comprehensive answer to the question. If the context doesn't contain enough information to answer the question, please say so.
        Answer:"""
        
        # Query LLaMA
        response = self.query_llama(prompt)

        return {
            "answer": response,
            "sources": [m['source'] for m in metadata]
        }
    

if __name__ == "__main__":
    rag_system = SimpleRAG()
    