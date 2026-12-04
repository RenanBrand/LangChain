from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

numero_dias = 7
numero_criancas = 2
atividade = "praia"

modelo_de_prompt = PromptTemplate(
    template="""
    Crie um roteiro de viagem de {dias} dias, 
    para uma família com {numero_criancas} crianças,
    que gostam de {atividade}
    """
)

prompt = modelo_de_prompt.format(
    dias=numero_dias,
    numero_criancas = numero_criancas,
    atividade=atividade
)

print("Prompt : \n", prompt)

modelo = ChatOpenAI(
    model="gpt-3.5-turbo", # modelo de linguagem
    temperature=0.5, # quanto mais próximo de 0, mais conservador será o modelo
    api_key=api_key
)

resposta = modelo.invoke(prompt) # invoca o modelo com o prompt gerado
print(resposta.content)