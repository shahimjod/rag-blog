import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def main():
    print("🚀 Starting the retrieval process...")
    # Disable LangSmith tracing to avoid 403 errors without credentials
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

    index_name = "gemini-rag-blog"  # Use the same index as ingest.py

    # Initialize embeddings and LLM (Gemini)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")

    # Define the query
    query = "Give me project structure to dockerize PHP application."
    print(f"🔍 Query: {query}")

    # Initialize the vector store
    print("📦 Connecting to Pinecone vector store...")
    vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    # Create a local prompt template
    print("📝 Creating prompt template...")
    retrieval_qa_chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\nContext:\n{context}"),
        ("human", "{input}")
    ])

    # Create chains for document combination and retrieval
    print("🔗 Setting up retrieval and combination chains...")
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
    retrieval_chain = create_retrieval_chain(
        retriever=vectorstore.as_retriever(), combine_docs_chain=combine_docs_chain
    )

    # Execute the retrieval chain
    print("🧾 Running the retrieval chain...")
    retrieval_result = retrieval_chain.invoke(input={"input": query})
    print(f"📚 Retrieved Response:\n{retrieval_result['answer']}")


if __name__ == "__main__":
    main()
