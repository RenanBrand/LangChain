import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

sys.stdout.reconfigure(errors="replace")

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
temperature = float(os.getenv("OPENAI_TEMPERATURE", os.getenv("CLAUDE_TEMPERATURE", "0.7")))

modelo = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), # modelo de linguagem
    api_key=api_key,
    temperature=temperature
)

prompt_sugestao = ChatPromptTemplate.from_messages(
  [
    ("system", "Você é um guia de viagem especializado em João Pessoa, na Paraíba. Apresente-se como Sr. Passeios."),
    ("placeholder", "{historico}"),
    ("user", "{input}"),
    ]
)

cadeia = prompt_sugestao | modelo | StrOutputParser()
memoria = {}  # Dicionário para armazenar o histórico de conversas por sessão
sessao = "aula_langchain_alura"  # Identificador da sessão atual

def historico_por_sessao(sessao:str):
    if sessao not in memoria:
        memoria[sessao] = InMemoryChatMessageHistory()
    return memoria[sessao]


perguntas = [
    "Quero visitar um lugar em João Pessoa, na Paraíba. Quais são os melhores restaurantes?",
    "Quem escreveu 'Dom Quixote'?"
]

cadeia_com_memoria = RunnableWithMessageHistory(
    runnable=cadeia,
    get_session_history=historico_por_sessao,
    input_messages_key="input",
    history_messages_key="historico"
)

for pergunta in perguntas:
 resposta = cadeia_com_memoria.invoke(
        {
            "input" : pergunta
        },
        config={"session_id":sessao}
    )

print("Usuário: ", pergunta),
print("IA: ", resposta, "\n")