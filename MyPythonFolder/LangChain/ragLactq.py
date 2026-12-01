from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from dotenv import load_dotenv




load_dotenv()

pdfDocument=PyPDFLoader("./animalpolicy.pdf").load()
spliter=RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=20)

chunks=spliter.split_documents(pdfDocument)

embeddings=HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")
vectorStore=Chroma.from_documents(chunks,embeddings,persist_directory="./animalpolicyVectorStore" )

retriver=vectorStore.as_retriever(search_kwargs={"k":2})

llm=ChatGroq(model="openai/gpt-oss-20b")

while True:
    llmQuestion=input("Enter the search (press q to quite)....")
    if llmQuestion=="q":
        break
    vectorResponse=retriver.invoke(llmQuestion)
    prompt=f""" first check the answer in context.
    Context:{vectorResponse[0].page_content}
    Question:{llmQuestion}
    """
    answer=llm.invoke(prompt)
    print(answer.content)

















