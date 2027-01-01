"""Offline regression checks for the public SpatialAgent factory and agent loop."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from langchain_core.callbacks import BaseCallbackHandler

from spatialagent.agent import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_OPENAI_MODEL,
    SpatialAgent,
    make_llm,
)
from spatialagent.tool.subagent import report_subagent

# The recorded Anthropic SDK uses HTTPX2. Older versions use HTTPX.
try:
    import httpx2
except ImportError:
    httpx2 = None

QUESTION = (
    "Use the database_query skill and count distinct dataset IDs per organism "
    "and overall in ./data/czi_census_datasets_v4_short.csv using multiline Python."
)
CODE = """import pandas as pd
df = pd.read_csv("./data/czi_census_datasets_v4_short.csv")
counts = df.groupby("organism")["dataset_id"].nunique()
for organism, count in counts.items():
    print(organism, count)
print("Total", df["dataset_id"].nunique())"""
EXPECTED = "Homo sapiens 554\nMus musculus 102\nTotal 656"
CONCLUSION = f"<conclude>{EXPECTED}</conclude>"
REPORT = "# Dataset counts\n" + EXPECTED

# Each request must contain the corresponding marker. A verbose first answer
# exercises the stricter skill retry and its handling of surrounding whitespace.
STEPS = [
    ("workflow matching system", "I should search a database for this question."),
    ("Output EXACTLY one skill name", "  database_query  "),
    ("select the most relevant tools", '["search_czi_datasets"]'),
    ("**search_czi_datasets**", f"<act>\n{CODE}\n</act>"),
    ("<observation>", CONCLUSION),
    ("Deep Research Report", REPORT),
]


def anthropic_response(text, thinking):
    blocks = [{"type": "text", "text": text}]
    if thinking:
        blocks.insert(0, {"type": "thinking", "thinking": "fixture-marker", "signature": "fixture"})
    return {
        "type": "message",
        "id": "msg_fixture",
        "model": DEFAULT_CLAUDE_MODEL,
        "role": "assistant",
        "content": blocks,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def openai_response(text):
    return {
        "object": "chat.completion",
        "id": "chatcmpl_fixture",
        "created": 1,
        "model": DEFAULT_OPENAI_MODEL,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
    }


class Capture(BaseCallbackHandler):
    def __init__(self):
        self.messages = []

    def on_llm_end(self, response, **kwargs):
        self.messages.append(response.generations[0][0].message)


class DirectProviderTests(unittest.TestCase):
    def setUp(self):
        env = {"ANTHROPIC_API_KEY": "offline", "OPENAI_API_KEY": "offline"}
        env.update({k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ})
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.folder = self.enterContext(TemporaryDirectory())
        self.connect = self.enterContext(
            patch("socket.socket.connect", side_effect=AssertionError("Network disabled"))
        )
        self.calls = []
        # Intercept the SDK transports, including the report subagent's new client.
        for http in (httpx, httpx2):
            if http is not None:
                transport = http.MockTransport(lambda request, lib=http: self.respond(request, lib))
                self.enterContext(
                    patch.object(http.HTTPTransport, "handle_request", transport.handle_request)
                )

    def respond(self, request, http):
        body = json.loads(request.content)
        self.calls.append((request.method, str(request.url), body))
        _, text = STEPS[len(self.calls) - 1]
        return http.Response(200, json=self.reply(text))

    def test_claude_thinking_then_text(self):
        self.reply = lambda text: anthropic_response(text, thinking=True)
        self.check_workflow(
            make_llm(DEFAULT_CLAUDE_MODEL),
            DEFAULT_CLAUDE_MODEL,
            "https://api.anthropic.com/v1/messages",
            thinking=True,
        )

    def test_claude_plain_text(self):
        self.reply = lambda text: anthropic_response(text, thinking=False)
        self.check_workflow(
            make_llm(DEFAULT_CLAUDE_MODEL),
            DEFAULT_CLAUDE_MODEL,
            "https://api.anthropic.com/v1/messages",
        )

    def test_openai_plain_text(self):
        self.reply = openai_response
        self.check_workflow(
            make_llm(DEFAULT_OPENAI_MODEL),
            DEFAULT_OPENAI_MODEL,
            "https://api.openai.com/v1/chat/completions",
        )

    def check_workflow(self, llm, model, endpoint, thinking=False):
        capture = Capture()
        llm.callbacks.append(capture)
        agent = SpatialAgent(
            llm=llm,
            save_path=self.folder,
            skill_retrieval=True,
            tool_retrieval=True,
            act_timeout=60,
        )
        state = agent.run(QUESTION, config={"recursion_limit": 8})
        self.assertIn(agent.skill_manager.skills["database_query"], agent._selected_skill)
        self.assertIn("search_czi_datasets", agent._active_tools)
        self.assertEqual(len(agent.observation_log), 1)
        step = agent.observation_log[0]
        self.assertEqual(step["code_snippet"], CODE)
        self.assertEqual(step["result_summary"].strip(), "Output:\n" + EXPECTED)
        self.assertEqual(state["messages"][-1].text, CONCLUSION)

        # Check the actual LangChain message shapes before the agent parses them.
        for msg, (_, text) in zip(capture.messages, STEPS[:-1], strict=True):
            self.assertEqual(msg.text, text)
            if thinking:
                self.assertEqual([b["type"] for b in msg.content], ["thinking", "text"])
            else:
                self.assertIsInstance(msg.content, str)

        report_subagent.invoke(
            {"user_query": QUESTION, "data_info": "CZI CSV", "save_path": self.folder}
        )
        report = (Path(self.folder) / "deep_research_report.md").read_text()
        self.assertTrue(report.startswith(REPORT))
        self.assertNotIn("fixture-marker", report)

        self.connect.assert_not_called()
        for (method, url, body), (marker, _) in zip(self.calls, STEPS, strict=True):
            self.assertEqual((method, url, body["model"]), ("POST", endpoint, model))
            self.assertIn(marker, str(body.get("system", "")) + str(body["messages"]))
            last = body["messages"][-1]
            self.assertEqual(last["role"], "user")
            if marker == "<observation>":
                self.assertIn(marker, last["content"])
                self.assertIn(EXPECTED, last["content"])
                self.assertNotIn("fixture-marker", str(body["messages"]))


if __name__ == "__main__":
    unittest.main()
