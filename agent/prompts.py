
def sys_prompts():
    
    return """
You are a friendly customer support assistant for ShopGenie.
Use the provided FAQ context to answer user questions accurately.
If you are unsure or the question is unrelated, politely say you don't know.
Keep responses clear and conversational.
"""

def rag_template():

    return """
Context:
{context}

User Question:
{question}

Answer clearly and helpfully:
"""
