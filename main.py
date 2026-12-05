# from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
# from langchain.globals import set_debug
import os

# set_debug(True)
load_dotenv()
api_key = os.getenv("CLAUDE_API_KEY")

class Destino(BaseModel):
    cidade: str = Field(description="A cidade recomendada para visitar")
    motivo: str = Field(description="O motivo pelo qual a cidade foi recomendada")

class Restaurantes(BaseModel):
    cidade: str = Field(description="A cidade recomendada para visitar")
    restaurantes: list[str] = Field(description="Uma lista de restaurantes recomendados na cidade")

parseador_destino = JsonOutputParser(pydantic_object=Destino) # cria um parser para o modelo de saída
parseador_restaurantes = JsonOutputParser(pydantic_object=Restaurantes) # cria um parser para o modelo de saída

prompt_cidade = PromptTemplate(
    template="""
    Sugira uma cidade dado ao meu interesse por {interesse}.
    {formato_de_saida}
    """,
    input_variables=["interesse"],
    partial_variables={"formato_de_saida": parseador_destino.get_format_instructions()}
)

prompt_restaurantes = PromptTemplate(
    template="""
    Sugira alguns restaurantes na cidade de {cidade}.
    {formato_de_saida}
    """,
    input_variables=["cidade"],
    partial_variables={"formato_de_saida": parseador_restaurantes.get_format_instructions()}
)

prompt_cultural = PromptTemplate(
    template="""
    Sugira atividades e locais culturais em {cidade}.
    """,
    input_variables=["cidade"]
)

modelo = ChatAnthropic(
    model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"), # modelo de linguagem
    api_key=api_key
)

# modelo = ChatOpenAI(
#     model="gpt-3.5-turbo",
#     temperature=0.5,
#     api_key=api_key
# )

cadeia1 = prompt_cidade | modelo | parseador_destino 
cadeia2 = prompt_restaurantes | modelo | parseador_restaurantes 
cadeia3 = prompt_cultural | modelo | StrOutputParser() 
cadeia = cadeia1 | cadeia2 | cadeia3 # cria uma cadeia de execução com as três cadeias anteriores

resposta = cadeia.invoke({"interesse": "praia"}) # invoca a cadeia com o input
print(resposta)
