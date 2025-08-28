from pydantic import BaseModel, Field

class InputQA(BaseModel):
    question: str = Field(..., title="Question", description="Question to ask the model")

class OutputQA(BaseModel):
    answer: str = Field(..., title="Answer", description="Answer from the model")
