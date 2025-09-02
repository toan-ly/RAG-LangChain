from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from src.chat.output_parser import Str_OutputParser
from src.chat.history import create_session_factory


chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Answer all questions to the best of your ability."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{human_input}"),
    ]
)

def build_chat_chain(llm, history_dir, max_history):
    chain = chat_prompt | llm | Str_OutputParser()
    chain_with_history = RunnableWithMessageHistory(
        chain,
        create_session_factory(history_dir, max_history),
        input_message_key="human_input",
        history_message_key="chat_history",
    )
    return chain_with_history