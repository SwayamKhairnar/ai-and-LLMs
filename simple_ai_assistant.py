
import os
import json
import time

from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS, FUNCTION_NAME_TO_FUNCTION_MAP


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL")

MAX_TOOL_ROUNDS = 5
DEBUG = True

client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY"),
    timeout=30.0
)


# ==========================================
# DEBUGGING HELPER
# ==========================================

def debug_log(message, data=None):

    if not DEBUG:
        return

    timestamp = datetime.now().strftime("%H:%M:%S")

    print(f"\n[DEBUG {timestamp}] {message}", flush=True)

    if data is not None:
        print(f"           {data}", flush=True)


# ==========================================
# STREAMING LLM RESPONSE
# ==========================================

def get_streaming_response(messages, use_tools=True):

    stream_start = time.time()

    request_kwargs = {
        "model": MODEL,
        "messages": messages,
        "stream": True
    }

    if use_tools:
        request_kwargs["tools"] = TOOLS

    stream = client.chat.completions.create(**request_kwargs)

    content = ""
    tool_calls = {}
    finish_reason = None
    printed_ai_label = False

    try:

        for chunk in stream:

            delta = chunk.choices[0].delta

            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

            # ------------------------------
            # STREAM NORMAL TEXT
            # ------------------------------

            if delta.content:

                if not printed_ai_label:
                    print("\nAI: ", end="", flush=True)
                    printed_ai_label = True

                content += delta.content

                print(delta.content, end="", flush=True)


            # ------------------------------
            # STREAM TOOL CALL INFORMATION
            # ------------------------------

            if delta.tool_calls:

                for tool_chunk in delta.tool_calls:

                    index = tool_chunk.index

                    # Initialize a new tool call
                    if index not in tool_calls:

                        tool_calls[index] = {
                            "id": "",
                            "type": "function",
                            "function": {
                                "name": "",
                                "arguments": ""
                            }
                        }

                        print(
                            f"\n\n[TOOL REQUEST {index + 1}]",
                            flush=True
                        )

                    current = tool_calls[index]

                    # Accumulate tool call ID
                    if tool_chunk.id:
                        current["id"] += tool_chunk.id

                    if tool_chunk.function:

                        # Accumulate and display function name
                        if tool_chunk.function.name:

                            name_fragment = tool_chunk.function.name

                            current["function"]["name"] += name_fragment

                            print(
                                name_fragment,
                                end="",
                                flush=True
                            )

                        # Accumulate and display arguments
                        if tool_chunk.function.arguments:

                            argument_fragment = (
                                tool_chunk.function.arguments
                            )

                            current["function"]["arguments"] += (
                                argument_fragment
                            )

                            print(
                                argument_fragment,
                                end="",
                                flush=True
                            )

    except KeyboardInterrupt:

        debug_log("STREAM INTERRUPTED")

        print("\n[Stream interrupted by user]", flush=True)

        raise

    print("\n", flush=True)

    debug_log(
        "STREAM COMPLETED",
        f"{time.time() - stream_start:.2f} seconds"
    )

    debug_log("FINISH REASON", finish_reason)

    # Preserve the original tool-call order
    ordered_tool_calls = [
        tool_calls[index]
        for index in sorted(tool_calls)
    ]

    return content, ordered_tool_calls, finish_reason


# ==========================================
# SYSTEM PROMPT AND MEMORY
# ==========================================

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
        - Use available tools whenever external information is needed.
        """
    }
]


# ==========================================
# START ASSISTANT
# ==========================================

print(f"AI Assistant running with {MODEL}!")
print("Debug mode:", DEBUG)
print("Type 'exit' or 'quit' to stop.")


# ==========================================
# MAIN CONVERSATION LOOP
# ==========================================

while True:

    user_input = input("\nYou: ").strip()

    if user_input.lower() in ["exit", "quit"]:
        print("AI: Goodbye!")
        break

    if not user_input:
        continue

    debug_log("USER INPUT", user_input)

    # Save history position for rollback
    message_start = len(messages)

    messages.append({
        "role": "user",
        "content": user_input
    })

    try:

        # ==================================
        # INITIAL LLM REQUEST
        # ==================================

        debug_log("Sending request to LLM...")

        tool_rounds = 0

        content, tool_calls, finish_reason = (
            get_streaming_response(messages)
        )


        # ==================================
        # CHAINED TOOL CALLING
        # ==================================

        while tool_calls:

            # ------------------------------
            # SAFETY LIMIT
            # ------------------------------

            if tool_rounds >= MAX_TOOL_ROUNDS:

                debug_log(
                    "SAFETY LIMIT",
                    "Maximum tool rounds reached!"
                )

                messages.append({
                    "role": "system",
                    "content": (
                        "Tool execution limit reached. "
                        "Do not request any more tools. "
                        "Provide the best possible answer using "
                        "the information already available."
                    )
                })

                content, _, _ = get_streaming_response(
                    messages,
                    use_tools=False
                )

                break


            tool_rounds += 1

            debug_log(
                "TOOL ROUND",
                f"{tool_rounds}/{MAX_TOOL_ROUNDS}"
            )

            debug_log(
                "TOOL CALL DETECTED",
                f"{len(tool_calls)} tool(s) requested"
            )


            # ------------------------------
            # STORE ASSISTANT TOOL REQUEST
            # ------------------------------

            assistant_tool_calls = []

            for tc in tool_calls:

                assistant_tool_calls.append({
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"]
                    }
                })

            messages.append({
                "role": "assistant",
                "content": content or None,
                "tool_calls": assistant_tool_calls
            })


            # ==================================
            # EXECUTE REQUESTED TOOLS
            # ==================================

            for tool_call in tool_calls:

                function_name = tool_call["function"]["name"]

                debug_log("SELECTED TOOL", function_name)

                try:

                    function_args = json.loads(
                        tool_call["function"]["arguments"]
                    )

                    debug_log("TOOL ARGUMENTS", function_args)

                    if function_name not in FUNCTION_NAME_TO_FUNCTION_MAP:
                        raise ValueError(
                            f"Unknown tool requested: {function_name}"
                        )

                    function_to_call = (
                        FUNCTION_NAME_TO_FUNCTION_MAP[function_name]
                    )

                    tool_start = time.time()

                    print(
                        f"\n[TOOL STARTED] {function_name}",
                        flush=True
                    )

                    function_result = function_to_call(
                        **function_args
                    )

                    execution_time = time.time() - tool_start

                    print(
                        f"[TOOL COMPLETED] {function_name} "
                        f"({execution_time:.2f}s)",
                        flush=True
                    )

                except Exception as tool_error:

                    function_result = {
                        "error": str(tool_error)
                    }

                    debug_log(
                        "TOOL EXECUTION ERROR",
                        str(tool_error)
                    )

                    print(
                        f"[TOOL FAILED] {function_name}",
                        flush=True
                    )


                debug_log("TOOL OUTPUT", function_result)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(
                        function_result,
                        default=str
                    )
                })


            # ==================================
            # SEND TOOL RESULTS BACK TO LLM
            # ==================================

            debug_log("Sending tool results back to LLM...")

            content, tool_calls, finish_reason = (
                get_streaming_response(messages)
            )


        # ==================================
        # FINAL RESPONSE MEMORY
        # ==================================

        messages.append({
            "role": "assistant",
            "content": content
        })

        debug_log("FINAL RESPONSE STORED IN MEMORY")


    except KeyboardInterrupt:

        del messages[message_start:]

        print("\n\n[Current interaction cancelled]", flush=True)


    except Exception as e:

        debug_log("MAIN LOOP ERROR", str(e))

        print(f"\n[Error]: {e}", flush=True)

        # Roll back the entire failed interaction
        del messages[message_start:]
