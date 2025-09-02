from typing import List, Optional
from pydantic import Field
import re
from langchain_core.output_parsers import StrOutputParser

class Str_OutputParser(StrOutputParser):
    def __init__(self) -> None:
        super().__init__()

    def parse(self, text: str) -> str:
        return self.extract_answer(text)
    
    def extract_answer(
        self, 
        text_response: str,
        patterns: List[str] = [r"Assistant:\s*(.*)", r"AI:\s*(.*)"],
        default: str = "Sorry, I am not sure how to help with that."
    ) -> str:
        input_text = text_response
        default_answer = default
        for pattern in patterns:
            output_text = self._recursive_extract(input_text, pattern, default_answer)
            if output_text != default_answer:
                input_text = output_text
                default_answer = output_text
        
        return output_text

    def _recursive_extract(self, text, pattern, default_answer):
        match = re.search(pattern, text, re.DOTALL)
        if match:
            assistant_text = match.group(1).strip()
            return self._recursive_extract(assistant_text, pattern, assistant_text)
        else:
            return default_answer


if __name__ == "__main__":
    parser = Str_OutputParser()
    response = """
    System: What is the capital of France?
    User: I think it's Paris.
    Assistant:
        AI: Indeed, Paris is the capital city of France.
    """
    print(parser.parse(response))