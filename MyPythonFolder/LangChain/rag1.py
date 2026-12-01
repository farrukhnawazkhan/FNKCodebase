from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

pdfDoc=PyPDFLoader("./currencyrates.pdf").load()
spliter=RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=20)

chunks=spliter.split_documents(pdfDoc)
embeddings=HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")
vectStore=Chroma.from_documents(chunks,embeddings,persist_directory="./tempVectDB")

retreiver=vectStore.as_retriever()

response=retreiver.invoke("what is euro rate.")
print(f"\n\n{response[0].page_content}")