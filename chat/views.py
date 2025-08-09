import os
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from openai import OpenAI
from requests.exceptions import Timeout
from .rag import search

CLIENT = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TIMEOUT = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "25"))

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
    for m in (history or []):
        if m.get("role") in ("user", "assistant"):
            msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": user_msg})
    return msgs

@api_view(['POST'])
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
            return Response({"error": "message is required"}, status=status.HTTP_400_BAD_REQUEST)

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
        return Response({"error": "upstream timeout"}, status=status.HTTP_504_GATEWAY_TIMEOUT)
    except Exception as e:
        return Response({"error": "openai_error", "detail": str(e)}, status=status.HTTP_502_BAD_GATEWAY)


@api_view(['POST'])
def echo(request):
    text = (request.data or {}).get("text", "")
    return Response({"reply": f"echo: {text}"})

@api_view(['POST'])
def rag_generate(request):
    body = request.data or {}
    question = (body.get("message") or "").strip()
    if not question:
        return Response({"error": "message is required"}, status=status.HTTP_400_BAD_REQUEST)

    # 1. Retrieve top document
    docs = search(question, k=1)
    context = docs[0]["text"] if docs else "(no context found)"

    # 2. Ask the model
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nContext: {context}"}
    ]
    try:
        resp = CLIENT.chat.completions.create(
            model=MODEL,
            messages=msgs,
            temperature=0.2,
            max_tokens=300
        )
        answer = resp.choices[0].message.content.strip()
        return Response({"reply": answer, "source": docs[0]["source"] if docs else None})
    except Exception as e:
        return Response({"error": str(e)}, status=status.HTTP_502_BAD_GATEWAY)