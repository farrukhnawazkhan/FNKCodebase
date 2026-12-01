import os
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("Set the GROQ_API_KEY environment variable.")


# 1. Read text from the PDF
pages = PyPDFLoader("CurrencyRates.pdf").load()
if not pages:
    raise ValueError("No text was found in my_document.pdf.")


# 2. Split the PDF text into overlapping chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
)
chunks = splitter.split_documents(pages)
if not chunks:
    raise ValueError("No text chunks were created from the PDF.")


# 3. Create vectors locally with a free embedding model.
#    This downloads the model on first run; it is not a chat LLM.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 4. Store chunk text and vectors in ChromaDB on disk
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="pdf_rag",
    persist_directory="./chroma_db",
)


# 5. Find the 3 chunks most similar in meaning to the question
retriever = vector_store.as_retriever(search_kwargs={"k": 3})


# 6. Set up Groq to write the answer
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)


while True:
    # 7. Retrieve relevant PDF text
    question = input("Ask a question about the PDF. (press q to quite): ")
    if(question=='q'):
        break;
    relevant_chunks = retriever.invoke(question)
    print(relevant_chunks)

    if not relevant_chunks:
        print("No relevant text was found.")
        raise SystemExit


    # 8. Give the retrieved text and question to Groq
    context = "\n\n".join(chunk.page_content for chunk in relevant_chunks)

    prompt = f"""Answer using only the PDF excerpts below.
    If the excerpts do not contain the answer, say you don't know.

    PDF excerpts:
    {context}

    Question: {question}
    """

    answer = llm.invoke(prompt)
    print("\nAnswer:")
    print(answer.content)


    # 9. Display the source pages (PDF page numbers start at 1 here)
    print("\nSource pages:")
    for chunk in relevant_chunks:
        page = chunk.metadata.get("page")
        print(f"- Page {page + 1}" if isinstance(page, int) else "- Page unavailable")
    
