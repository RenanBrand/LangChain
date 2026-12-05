from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

modelo = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"), # modelo de linguagem
    api_key=api_key
)

embedding = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))

arquivos = [
    "documents/GTB_standard_Nov23.pdf",
    "documents/GTB_gold_Nov23.pdf",
    "documents/GTB_platinum_Nov23.pdf"
]
documentos = sum(
    [
        PyPDFLoader(arquivo).load() for arquivo in arquivos
    ], []
)

pedacos = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(documentos)

dados_recuperados = FAISS.from_documents(pedacos, embedding).as_retriever(search_kwargs={"k": 2})

prompt_consulta_seguro = ChatPromptTemplate.from_messages(
  [
    ("system", "Você é um consultor de seguros especializado em seguros de automóveis. Responda de forma clara e objetiva."),
    ("human", "{query}"),
  ]
)

cadeia = prompt_consulta_seguro | modelo | StrOutputParser()

def responder(pergunta:str):
  trechos = dados_recuperados.invoke(pergunta)
  contexto = "\n\n".join([f"Trecho {i+1}: {trecho.page_content}" for i, trecho in enumerate(trechos)])
  return cadeia.invoke({"query": f"{pergunta}\n\nContexto:\n{contexto}"})

print(responder("Como devo proceder caso tenha um item comprado roubado e caso eu tenha o cartão platinum"))