import time
from datetime import datetime
from openai import OpenAI

from assistant.config import DEBUG, MODEL, OLLAMA_API_KEY, OLLAMA_BASE_URL
from assistant.tools import TOOLS


# ==========================================
# SHARED OPENAI / OLLAMA CLIENT
# ==========================================

client = OpenAI(
    base_url=OLLAMA_BASE_URL,
    api_key=OLLAMA_API_KEY,
    timeout=30.0,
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
        "stream": True,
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
                                "arguments": "",
                            },
                        }

                        print(
                            f"\n\n[TOOL REQUEST {index + 1}]",
                            flush=True,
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
                                flush=True,
                            )

                        # Accumulate and display arguments
                        if tool_chunk.function.arguments:

                            argument_fragment = tool_chunk.function.arguments

                            current["function"]["arguments"] += argument_fragment

                            print(
                                argument_fragment,
                                end="",
                                flush=True,
                            )

    except KeyboardInterrupt:

        debug_log("STREAM INTERRUPTED")

        print("\n[Stream interrupted by user]", flush=True)

        raise

    print("\n", flush=True)

    debug_log(
        "STREAM COMPLETED",
        f"{time.time() - stream_start:.2f} seconds",
    )

    debug_log("FINISH REASON", finish_reason)

    # Preserve the original tool-call order
    ordered_tool_calls = [
        tool_calls[index]
        for index in sorted(tool_calls)
    ]

    return content, ordered_tool_calls, finish_reason
