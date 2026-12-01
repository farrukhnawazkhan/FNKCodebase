from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-20b")



doc=PyPDFLoader("./animalpolicy.pdf").load()
spliter= RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=20)
chunks=spliter.split_documents(doc)
embeddings=HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")

animalpolicyDB=Chroma.from_documents(chunks, embeddings, persist_directory="./animalpolicVectorDB")
retriver=animalpolicyDB.as_retriever(search_kwargs={"k":3})

while True:
    question=input("\n\nEnter your question...(q to quite)..")
    if question=='q':
        break
    resp=retriver.invoke(question)
    print(resp[0].page_content)
    

    prompt = f"""Use the information below to answer the question.

    Information:
    {resp}

    Question:
    {question}
    """

    ans=llm.invoke(prompt)
    print(ans.content)





