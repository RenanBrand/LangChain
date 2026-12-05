from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig
import asyncio
import os

load_dotenv()

modelo = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=1.0,
    api_key=os.getenv("OPENAI_API_KEY")
)

prompt_consultor_de_passeios = ChatPromptTemplate.from_messages(
  [
    ("system", "Você é um consultor de viagens especializado em João Pessoa, na Paraíba. Apresente-se como Sr. João dos Passeios."),
    ("human", "{query}"),
  ]
)

prompt_consultor_de_cafeterias = ChatPromptTemplate.from_messages(
  [
    ("system", "Você é um consultor de viagens especializado em cafeterias em João Pessoa, na Paraíba. Apresente-se como Sr. João das Cafeterias."),
    ("human", "{query}"),
  ]
)
cadeia_passeios = prompt_consultor_de_passeios | modelo | StrOutputParser()
cadeia_cafeterias = prompt_consultor_de_cafeterias | modelo | StrOutputParser()

class Rota(TypedDict):
  destino: Literal["passeios", "cafeterias"]

prompt_roteador = ChatPromptTemplate.from_messages(
  [
    ("system","Responda apenas com 'passeios' ou 'cafeterias'."),
    ("human", "{query}"),
  ]
)

roteador = prompt_roteador | modelo.with_structured_output(Rota)

class Estado(TypedDict):
  query: str
  destino: Rota
  resposta: str

# Nós do grafo

# no_roteador: recebe a query do usuário e retorna o destino (passeios ou cafeterias) 
async def no_roteador(estado: Estado, config: RunnableConfig):
  return {"destino": await roteador.ainvoke({"query": estado["query"]},config)}

# no_passeios: recebe a query do usuário e retorna a resposta do consultor de passeios
async def no_passeios(estado: Estado, config: RunnableConfig):
  return {"resposta": await cadeia_passeios.ainvoke({"query": estado["query"]},config)}

# no_cafeterias: recebe a query do usuário e retorna a resposta do consultor de cafeterias
async def no_cafeterias(estado: Estado, config: RunnableConfig):
  return {"resposta": await cadeia_cafeterias.ainvoke({"query": estado["query"]},config)}

# Função para escolher o próximo nó com base no destino retornado pelo roteador
def escolher_no(estado: Estado) -> Literal["passeios", "cafeterias"]:
    return "passeios" if estado["destino"]["destino"] == "passeios" else "cafeterias"

# Construção do grafo de estados
grafo = StateGraph(Estado)
grafo.add_node("rotear", no_roteador)
grafo.add_node("passeios", no_passeios)
grafo.add_node("cafeterias", no_cafeterias)

# Adicionando as arestas do grafo
grafo.add_edge(START, "rotear")
grafo.add_conditional_edges("rotear", escolher_no)
grafo.add_edge("passeios", END)
grafo.add_edge("cafeterias", END)

# Compilando o grafo em um aplicativo executável
app = grafo.compile()

# Exemplo de execução do aplicativo
async def main():
  resposta = await app.ainvoke({"query": "Quais são os melhores passeios em João Pessoa?"})
  print(resposta["resposta"])

# Exemplo de execução do aplicativo
asyncio.run(main())