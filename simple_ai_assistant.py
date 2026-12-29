
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize OpenAI-compatible Ollama client
client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY")
)

MODEL = os.getenv("OLLAMA_MODEL")

# System prompt and conversation memory
messages = [
    {
        "role": "system",
        "content": """
        You are a friendly, intelligent, and helpful AI assistant.

        - Give clear and concise answers.
        - Explain technical concepts in simple language.
        - Use examples and code snippets whenever helpful.
        - If you don't know something, admit it rather than making things up.
        - Maintain a friendly and conversational tone.
        """
    }
]

print(f"AI Assistant running with {MODEL}!")
print("Type 'exit' or 'quit' to stop.")

# Conversation loop
while True:
    user_input = input("\nYou: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        print("AI: Goodbye!")
        break

    if not user_input:
        continue

    # Append user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    try:
        # Get response from LLM
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages
        )

        ai_response = response.choices[0].message.content

        print("\nAI:", ai_response)

        # Append assistant response to memory
        messages.append({
            "role": "assistant",
            "content": ai_response
        })

    except Exception as e:
        print(f"\nError: {e}")
        messages.pop()
