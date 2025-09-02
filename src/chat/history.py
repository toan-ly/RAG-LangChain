import re
import logging
from pathlib import Path
from typing import Callable, Union

from langchain_core.chat_history import BaseChatMessageHistory
from langchain.memory import FileChatMessageHistory

from fastapi import HTTPException

VALID_ID_REGEX = re.compile(r"^[a-zA-Z0-9-_]+$")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _is_valid_identifier(value: str) -> bool:
    """
    Validate the session ID.
    Allow only alphanumeric characters, dashes, and underscores.
    """
    return bool(VALID_ID_REGEX.match(value))

def create_session_factory(
    base_dir: Union[str, Path],
    max_history: int
) -> Callable[[str], BaseChatMessageHistory]:
    """
    Function for retrieving or creating chat histories.
    """
    base_dir_ = Path(base_dir) if isinstance(base_dir, str) else base_dir
    base_dir_.mkdir(parents=True, exist_ok=True)

    def get_chat_history(session_id: str) -> FileChatMessageHistory:
        """
        Retrieve or create a chat history for given session ID.
        Raise HTTPException if session ID is invalid. 
        """
        if not _is_valid_identifier(session_id):
            logger.warning(f"Invalid session ID attempted: {session_id}")
            raise HTTPException(
                status_code=400,
                detail="Session ID must contain only alphanumeric characters, dashes, and underscores."
            )

        # Load chat history
        file_path = base_dir_ / f"{session_id}.json"
        chat_history = FileChatMessageHistory(str(file_path))
        messages = chat_history.messages

        # Trim history if needed
        if len(messages) > max_history:
            logger.info(f"Trimming chat history for session {session_id} to last {max_history} messages.")

            # Keep only the last N messages
            chat_history.clear()
            for msg in messages[-max_history:]:
                chat_history.add_message(msg)

        logger.debug(f"Chat history length for session {session_id}: {len(chat_history.messages)}")
        return chat_history

    return get_chat_history

if __name__ == "__main__":
    chat_dir = Path(__file__).resolve().parents[2] / "chat_history"
    get_chat_history = create_session_factory(chat_dir, max_history=6)

    from langchain_core.messages import HumanMessage

    history = get_chat_history("test_user_1")
    history.add_message(HumanMessage(content="Hello, how can I help you today?"))
