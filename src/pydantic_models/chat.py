from pydantic import BaseModel, Field

class InputChat(BaseModel):
    human_input: str = Field(
        ...,
        description="Human input to the chat system",
        extra={"widget": {"type": "chat", "input": "human_input"}}
    )

