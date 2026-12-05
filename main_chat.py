import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()
api_key = os.getenv("CLAUDE_API_KEY")

modelo = ChatAnthropic(
    model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"), # modelo de linguagem
    api_key=api_key
)

perguntas = [
    "Quero visitar um lugar em João Pessoa, na Paraíba. Quais são os melhores restaurantes?",
    "Quem escreveu 'Dom Quixote'?"
]

for pergunta in perguntas:
    resposta = modelo.invoke(pergunta)
    print(f"User: {pergunta}")
    print(f"System: {resposta.text}\n")