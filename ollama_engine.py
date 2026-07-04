import ollama


MODEL_NAME = "llama3"


def generate_answer(context, question):
    """
    Generate an answer using Llama 3 with the retrieved context.
    """

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the information provided in the context below.

If the answer is not present in the context, simply say:

"I couldn't find the answer in the uploaded documents."

-----------------------------
CONTEXT
-----------------------------

{context}

-----------------------------
QUESTION
-----------------------------

{question}

-----------------------------
ANSWER
-----------------------------
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]