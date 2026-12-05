from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from typing import Literal, TypedDict
import os

load_dotenv()

modelo = ChatAnthropic(
    model=os.getenv("CLAUDE_MODEL"),
    temperature=os.getenv("CLAUDE_TEMPERATURE"),
    api_key=os.getenv("CLAUDE_API_KEY")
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
  tipo: Literal["passeios", "cafeterias"]

prompt_roteador = ChatPromptTemplate.from_messages(
  [
    ("system","Responda apenas com 'passeios' ou 'cafeterias'."),
    ("human", "{query}"),
  ]
)

roteador = prompt_roteador | modelo.with_structured_output(Rota)


print(assistente.invoke({"query": "Quais são os melhores restaurantes em João Pessoa, na Paraíba?"}))