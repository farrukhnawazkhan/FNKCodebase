from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

document= PyPDFLoader('.\currencyrates.pdf').load()

spliter=RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=20)
chuncks=spliter.split_documents(document)

embeddings=HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")
store=Chroma.from_documents(embedding=embeddings,
                            documents=chuncks,
                            persist_directory='./vectorDB')

retriver=store.as_retriever(search_kwargs={"k": 3})

while True:
    question=input("Enter your search. (q for quite)...")
    if question=='q':
        break
    result=retriver.invoke(question)
    context= "\n\n".join(chunk.page_content for chunk in result)
    prompt=f"""use this as context: {context}. My question is: {question}"""
    llm=ChatGroq( model="openai/gpt-oss-20b", temperature=0)
    resp=llm.invoke(prompt)
    print(resp)
