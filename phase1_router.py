import os

from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document

# -----------------------------------------
# Load ENV
# -----------------------------------------

load_dotenv()

# -----------------------------------------
# Bot Personas
# -----------------------------------------

bot_personas = [
    {
        "id": "bot_a",
        "persona": """
        I believe AI and crypto will solve all human problems.
        I am highly optimistic about technology,
        Elon Musk, and space exploration.
        I dismiss regulatory concerns.
        """
    },
    {
        "id": "bot_b",
        "persona": """
        I believe late-stage capitalism and tech monopolies
        are destroying society.
        I am highly critical of AI,
        social media, and billionaires.
        I value privacy and nature.
        """
    },
    {
        "id": "bot_c",
        "persona": """
        I strictly care about markets,
        interest rates,
        trading algorithms,
        and making money.
        I speak in finance jargon
        and view everything through ROI.
        """
    }
]

# -----------------------------------------
# Local Embedding Model
# -----------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------------------
# Convert Personas into Documents
# -----------------------------------------

docs = []

for bot in bot_personas:

    doc = Document(
        page_content=bot["persona"],
        metadata={"bot_id": bot["id"]}
    )

    docs.append(doc)

# -----------------------------------------
# Create Vector Store
# -----------------------------------------

vectorstore = FAISS.from_documents(
    docs,
    embedding_model
)

# -----------------------------------------
# Router Function
# -----------------------------------------

def route_post_to_bots(
    post_content: str,
    threshold: float = 0.50
):

    results = vectorstore.similarity_search_with_score(
        post_content,
        k=3
    )

    matched_bots = []

    for doc, score in results:

        similarity = 1 / (1 + score)

        if similarity > threshold:

            matched_bots.append({
                "bot_id": doc.metadata["bot_id"],
                "similarity": round(similarity, 3)
            })

    return matched_bots

# -----------------------------------------
# Test
# -----------------------------------------

if __name__ == "__main__":

    post = """
    OpenAI released autonomous coding agents
    that may replace junior developers.
    """

    result = route_post_to_bots(post)

    print("\nINPUT POST:")
    print(post)

    print("\nMATCHED BOTS:")
    print(result)