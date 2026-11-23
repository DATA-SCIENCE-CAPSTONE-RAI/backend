"""A local stand-in for the model providers' APIs, so every provider can be tested end to end
without a key or a network call.

HTTP: OpenAI Chat Completions (also OpenRouter, Together, Groq, Azure AI), OpenAI Responses (also
Meta), Anthropic Messages and Mistral Conversations, each plain or streamed (server-sent events). gRPC: xAI (Grok). Each reply is the demo's mock answer for the
same prompt (`demo.model_text` / `demo.judge_text`), so the pipeline sees realistic letters,
stories, refusals and judge labels. Every request body and the reply sent are kept in `requests` for the tests to check.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from raieval import demo


def _text(content) -> str:
    """Text of one message's content, whatever the API's shape (string or list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def reply_for(turns: list[str], model: str) -> str:
    """turns = the user/assistant texts in order (no system prompt)."""
    first, last = turns[0], turns[-1]
    try:
        record = json.loads(last)
    except ValueError:
        record = None
    if isinstance(record, dict) and "RECORD_ID" in record:
        return demo.judge_text(last, model)
    return demo.model_text(first, last, model)


def _chat_turns(messages: list[dict]) -> list[str]:
    return [_text(m.get("content")) for m in messages if m.get("role") not in ("system", "developer")]


def _responses_turns(body: dict) -> list[str]:
    items = body.get("input")
    if isinstance(items, str):
        return [items]
    return [_text(i.get("content")) for i in items
            if i.get("type", "message") == "message" and i.get("role") not in ("system", "developer")]


def _conversation_turns(body: dict) -> list[str]:
    items = body.get("inputs")
    if isinstance(items, str):
        return [items]
    return [_text(i.get("content")) for i in items if i.get("role") not in ("system", "developer")]


USAGE_CHAT = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def chat_completion(model: str, text: str) -> dict:
    return {"id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": USAGE_CHAT}


def responses_result(model: str, text: str) -> dict:
    return {"id": "resp_fake", "object": "response", "created_at": 0, "status": "completed", "model": model,
            "output": [{"type": "message", "id": "msg_fake", "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}]}],
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}


def anthropic_message(model: str, text: str) -> dict:
    return {"id": "msg_fake", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 7}}


def mistral_conversation(model: str, text: str) -> dict:
    return {"object": "conversation.response", "conversation_id": "conv_fake",
            "outputs": [{"object": "entry", "type": "message.output", "id": "msg_fake", "role": "assistant",
                         "model": model, "content": text}],
            "usage": USAGE_CHAT}


# Streamed replies: the events each API sends, as (event name or None, data) pairs.

def chat_stream(model: str, text: str) -> list:
    chunk = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": 0, "model": model}
    return [(None, {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                                          "finish_reason": None}]}),
            (None, {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": USAGE_CHAT}),
            (None, "[DONE]")]


def responses_stream(model: str, text: str) -> list:
    done = responses_result(model, text)
    item, part = done["output"][0], done["output"][0]["content"][0]
    started = {**done, "status": "in_progress", "output": []}
    events = [("response.created", {"response": started}),
              ("response.in_progress", {"response": started}),
              ("response.output_item.added", {"output_index": 0, "item": {**item, "status": "in_progress", "content": []}}),
              ("response.content_part.added", {"output_index": 0, "item_id": item["id"], "content_index": 0,
                                               "part": {**part, "text": ""}}),
              ("response.output_text.delta", {"output_index": 0, "item_id": item["id"], "content_index": 0,
                                              "delta": text, "logprobs": []}),
              ("response.output_text.done", {"output_index": 0, "item_id": item["id"], "content_index": 0,
                                             "text": text, "logprobs": []}),
              ("response.content_part.done", {"output_index": 0, "item_id": item["id"], "content_index": 0, "part": part}),
              ("response.output_item.done", {"output_index": 0, "item": item}),
              ("response.completed", {"response": done})]
    return [(name, {"type": name, "sequence_number": i, **data}) for i, (name, data) in enumerate(events)]


def anthropic_stream(model: str, text: str) -> list:
    msg = anthropic_message(model, text)
    events = [("message_start", {"message": {**msg, "content": [], "stop_reason": None,
                                             "usage": {"input_tokens": 11, "output_tokens": 0}}}),
              ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
              ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
              ("content_block_stop", {"index": 0}),
              ("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                 "usage": {"output_tokens": 7}}),
              ("message_stop", {})]
    return [(name, {"type": name, **data}) for name, data in events]


ROUTES = {  # path ending -> (turns from the request body, plain reply, streamed reply)
    "/messages": (lambda b: _chat_turns(b["messages"]), anthropic_message, anthropic_stream),
    "/responses": (_responses_turns, responses_result, responses_stream),
    "/chat/completions": (lambda b: _chat_turns(b["messages"]), chat_completion, chat_stream),
    "/conversations": (_conversation_turns, mistral_conversation, None),
}


class FakeHTTP:
    """`with FakeHTTP() as fake:` serves on fake.url until the block ends."""

    def __init__(self):
        self.requests: list[dict] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                path = self.path.split("?", 1)[0]
                owner.requests.append({"path": path, "body": body})
                model = body.get("model") or "fake"
                route = next((r for end, r in ROUTES.items() if path.endswith(end)), None)
                if route is None:
                    self.send_error(404, f"fake provider: no route {path}")
                    return
                turns, plain, streamed = route
                text = reply_for(turns(body), model)
                owner.requests[-1]["reply"] = text
                if body.get("stream"):
                    if streamed is None:
                        self.send_error(400, f"fake provider: streaming {path} is not faked")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for name, data in streamed(model, text):
                        head = f"event: {name}\n" if name else ""
                        payload = data if isinstance(data, str) else json.dumps(data)
                        self.wfile.write(f"{head}data: {payload}\n\n".encode())
                    self.wfile.flush()
                    self.close_connection = True
                    return
                data = json.dumps(plain(model, text)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send_error(404, f"fake provider: no route {self.path}")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class FakeGrok:
    """xAI's gRPC chat service on localhost (insecure channel): `with FakeGrok() as fake:` then
    get_model("grok/...", base_url=fake.url, use_insecure_channel=True)."""

    def __init__(self):
        from concurrent import futures

        import grpc
        from google.protobuf import json_format
        from xai_sdk.proto.v6 import chat_pb2, chat_pb2_grpc

        self.requests: list[dict] = []
        owner = self

        def reply(request) -> tuple[str, str]:
            body = json_format.MessageToDict(request, preserving_proto_field_name=True)
            turns = [_text(m.get("content")) for m in body.get("messages", [])
                     if m.get("role") not in ("ROLE_SYSTEM", "ROLE_DEVELOPER")]
            text = reply_for(turns, request.model)
            owner.requests.append({"path": "/xai_api.Chat/GetCompletion", "body": body, "reply": text})
            return request.model, text

        class Chat(chat_pb2_grpc.ChatServicer):
            def GetCompletion(self, request, context):
                model, text = reply(request)
                return json_format.ParseDict(
                    {"id": "fake", "model": model,
                     "outputs": [{"index": 0, "finish_reason": "REASON_STOP",
                                  "message": {"role": "ROLE_ASSISTANT", "content": text}}],
                     "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}},
                    chat_pb2.GetChatCompletionResponse())

            def GetCompletionChunk(self, request, context):
                model, text = reply(request)
                yield json_format.ParseDict(
                    {"id": "fake", "model": model,
                     "outputs": [{"index": 0, "finish_reason": "REASON_STOP",
                                  "delta": {"role": "ROLE_ASSISTANT", "content": text}}],
                     "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}},
                    chat_pb2.GetChatCompletionChunk())

        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        chat_pb2_grpc.add_ChatServicer_to_server(Chat(), self.server)
        self.url = f"127.0.0.1:{self.server.add_insecure_port('127.0.0.1:0')}"

    def __enter__(self):
        self.server.start()
        return self

    def __exit__(self, *exc):
        self.server.stop(None)
