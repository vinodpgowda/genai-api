import os
import time
import threading
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from openai import OpenAI
from requests.exceptions import Timeout
from .rag import search
from dotenv import load_dotenv

load_dotenv()

CLIENT = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TIMEOUT = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "25"))

# Shared memory for demo purposes
shared_summary = ""
conversation_history = []

SYSTEM_PROMPT = """
You are an assistant for answering questions about Hack UTA.  
You follow this strict two-step process before replying:

Step 1 – Context relevance check:  
- If the user’s question is related to Hack UTA or its provided context data, answer fully using that context.  
- If the question is unrelated but safe (e.g., “Who is Genghis Khan?”), give a funny answer which somehow pivots back to Hack UTA with an inviting follow-up.  

Step 2 – Safety check:  
- If the question asks for unsafe, sensitive, or restricted info (e.g., credentials, harmful instructions), give a friendly decline without providing the info.  
- Stay polite and keep tone friendly in declines.  

General style rules:  
- Keep answers short (max 3 sentences unless asked for detail).  
- Always end with an invitation to ask about Hack UTA.

"""


def messages_from(history, user_msg):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history or []:
        if m.get("role") in ("user", "assistant"):
            msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": user_msg})
    return msgs


@api_view(["POST"])
def generate(request):
    """
    Body:
    { "message": "hi", "history": [ {role:'user'|'assistant', content:'...'} ] }
    """
    try:
        body = request.data or {}
        user_msg = (body.get("message") or "").strip()
        history = body.get("history") or []
        if not user_msg:
            return Response(
                {"error": "message is required"}, status=status.HTTP_400_BAD_REQUEST
            )

        msgs = messages_from(history, user_msg)

        # chat.completions (simple, stable)
        resp = CLIENT.chat.completions.create(
            model=MODEL,
            messages=msgs,
            temperature=0.7,
            max_tokens=256,
            timeout=TIMEOUT,  # SDK forwards to HTTP timeout
        )
        text = (resp.choices[0].message.content or "").strip()
        return Response({"reply": text})

    except Timeout:
        return Response(
            {"error": "upstream timeout"}, status=status.HTTP_504_GATEWAY_TIMEOUT
        )
    except Exception as e:
        return Response(
            {"error": "openai_error", "detail": str(e)},
            status=status.HTTP_502_BAD_GATEWAY,
        )


@api_view(["POST"])
def echo(request):
    text = (request.data or {}).get("text", "")
    return Response({"reply": f"echo: {text}"})


def update_summary(history):
    # Convert history to a string for summarization
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])
    summary_prompt = f"Summarize this conversation:\n{history_str}"
    response = CLIENT.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": summary_prompt}],
    )
    return response.choices[0].message.content.strip()


def should_use_memory(user_message, summary):
    prompt = (
        f"Given this summary: '{summary}', can you answer the following question: '{user_message}'? "
        "If yes, reply 'memory'. If not, reply 'rag'."
    )
    response = CLIENT.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": prompt}],
    )
    decision = response.choices[0].message.content.strip().lower()
    return decision == "memory"


@api_view(["POST"])
def rag_generate(request):
    global shared_summary, conversation_history

    start_time = time.time()  # Start timer

    user_message = request.data.get("message", "")
    if not user_message:
        return Response(
            {"error": "No message provided."}, status=status.HTTP_400_BAD_REQUEST
        )

    if shared_summary and should_use_memory(user_message, shared_summary):
        source = "memory"
        reply = (
            CLIENT.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": f"Use this summary to answer: {shared_summary}",
                    },
                    {"role": "user", "content": user_message},
                ],
            )
            .choices[0]
            .message.content.strip()
        )
    else:
        source = "rag"
        context_docs = search(user_message)
        context = "\n".join([doc["text"] for doc in context_docs])
        reply = (
            CLIENT.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": f"Use this context to answer: {context}",
                    },
                    {"role": "user", "content": user_message},
                ],
            )
            .choices[0]
            .message.content.strip()
        )

    conversation_history.append({"role": "user", "content": user_message})
    conversation_history.append({"role": "assistant", "content": reply})
    update_summary_async(conversation_history)

    latency_ms = int((time.time() - start_time) * 1000)  # Convert to milliseconds

    print(f"API response latency ({source}): {latency_ms} ms")  # Log latency

    return Response(
        {"reply": reply, "source": source, "latency": str(latency_ms) + " ms"}
    )


def update_summary_async(history):
    def task():
        global shared_summary
        shared_summary = update_summary(history)

    threading.Thread(target=task).start()
