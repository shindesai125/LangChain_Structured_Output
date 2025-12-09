from typing import TypedDict, Annotated, Optional, Literal
from langchain_huggingface import ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    temperature=0.3
    # max_new_tokens=200
)



model = ChatHuggingFace(llm=llm)


# schema
class Review(TypedDict):
    key_themes: Annotated[list[str], "Write down all the key themes discussed in the review in a list"]
    summary: Annotated[str, "Provide a concise summary of the review"]
    sentiment: Annotated[Literal["pos","Neg"], "Return sentiment of the review either negative, positive or neutral"]
    pros: Annotated[Optional[list[str]], "Write down all the pros inside a list"]
    cons: Annotated[Optional[list[str]], "Write down all the cons inside a list"]
    name: Annotated[list[str], "Write the name of the reviewer"]


structured_model = model.with_structured_output(Review) 

response = structured_model.invoke("""I recently purchased this laptop and I am extremely satisfied with its performance. The battery life is impressive, lasting up to 10 hours on a single charge. The display is vibrant and clear, making it perfect for both work and entertainment. The keyboard is comfortable to type on, and the overall build quality feels premium. However, I did find the laptop to be a bit on the heavier side, which makes it less portable than I had hoped. Additionally, the price point is quite high compared to other laptops with similar specifications. Overall, I would highly recommend this laptop to anyone looking for a reliable and high-performing device.
                                   review by John Doe.""")

print(response)