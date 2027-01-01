# Direct provider checks with mocked HTTP responses

| Public factory call | Response received by LangChain | Result |
| --- | --- | --- |
| [`make_llm(DEFAULT_CLAUDE_MODEL)`](anthropic.json) | Thinking block followed by text, then a separate plain-text run | Both passed |
| [`make_llm(DEFAULT_OPENAI_MODEL)`](openai.json) | Plain text | Passed |

These checks exercise the direct provider SDKs through `SpatialAgent.run()` with both retrieval settings enabled. The SDKs construct the requests. A local HTTP transport checks the URL, model and prompt, then returns a fixed response. A socket guard checks that no connections were attempted. The checks do not establish account access, model availability or live provider acceptance.

Each case forces a verbose first skill response to exercise the retry, selects `database_query` and `search_czi_datasets`, and compares the executed Python with the original multiline action. The Python tool reads the [bundled CSV](../../data/czi_census_datasets_v4_short.csv) and computes the counts locally. The follow-up request must include the real output as a user observation before the mock returns the scripted conclusion. A separate report subagent invocation verifies that its saved Markdown excludes the thinking block.

## Reproduce without credentials

Run the Python block below from the repository root in a SpatialAgent environment with assertions enabled. The JSON files record the versions used, including Anthropic 2.25.0 with HTTPX2 and OpenAI 2.54.0 with HTTPX. The script writes its results to `experiments/direct-mocks/`. The application code matches the hosted-models PR. The script and results are kept on the separate traces branch.

```python
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import httpx2
from langchain_core.callbacks import BaseCallbackHandler
from spatialagent.agent import (
    DEFAULT_CLAUDE_MODEL, DEFAULT_OPENAI_MODEL, SpatialAgent, make_llm,
)
from spatialagent.tool.subagent import report_subagent

QUESTION = ("Use the database_query skill and count distinct dataset IDs per organism "
            "and overall in ./data/czi_census_datasets_v4_short.csv using multiline Python.")
CODE = """import pandas as pd
df = pd.read_csv("./data/czi_census_datasets_v4_short.csv")
counts = df.groupby("organism")["dataset_id"].nunique()
for organism, count in counts.items():
    print(organism, count)
print("Total", df["dataset_id"].nunique())"""
EXPECTED = "Homo sapiens 554\nMus musculus 102\nTotal 656"
REPLIES = [
    ("skill selection", "I should search a database for this question."),  # Force retry
    ("skill retry", "  database_query  "),
    ("tool selection", '["search_czi_datasets"]'),
    ("planner", f"<act>\n{CODE}\n</act>"),
    ("after observation", f"<conclude>{EXPECTED}</conclude>"),
    ("report subagent", "# Dataset counts\n" + EXPECTED),
]


def run(provider, thinking):
    claude = provider == "anthropic"
    model = DEFAULT_CLAUDE_MODEL if claude else DEFAULT_OPENAI_MODEL
    url = ("https://api.anthropic.com/v1/messages" if claude
           else "https://api.openai.com/v1/chat/completions")
    http = httpx2 if claude else httpx
    calls = []

    def respond(request):
        assert request.method == "POST" and str(request.url) == url
        body = json.loads(request.content)
        assert body["model"] == model
        stage, text = REPLIES[len(calls)]
        last = body["messages"][-1]
        assert last["role"] == "user"
        prompt = str(body.get("system", "")) + str(body["messages"])
        markers = {
            "skill selection": "workflow matching system",
            "skill retry": "Output EXACTLY one skill name",
            "tool selection": "select the most relevant tools",
            "planner": "**search_czi_datasets**",
            "after observation": "<observation>",
            "report subagent": "Deep Research Report",
        }
        assert markers[stage] in prompt, stage
        if stage == "after observation":
            assert "<observation>" in last["content"] and EXPECTED in last["content"]
            assert "fixture-marker" not in request.content.decode()
        calls.append({"stage": stage, "url": str(request.url), "last_role": last["role"]})
        if claude:
            blocks = [{"type": "text", "text": text}]
            if thinking:
                blocks.insert(0, {"type": "thinking", "thinking": "fixture-marker",
                                  "signature": "fixture"})
            payload = {"type": "message", "id": "msg_fixture", "model": model,
                       "role": "assistant", "content": blocks, "stop_reason": "end_turn",
                       "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}
        else:
            payload = {"object": "chat.completion", "id": "chatcmpl_fixture", "created": 1,
                       "model": model, "choices": [{"index": 0, "finish_reason": "stop",
                       "message": {"role": "assistant", "content": text}}]}
        return http.Response(200, json=payload)

    class Capture(BaseCallbackHandler):
        raise_error = True

        def on_llm_end(self, response, **kwargs):
            msg = response.generations[0][0].message
            assert msg.text == REPLIES[len(calls) - 1][1]
            types = ([block["type"] for block in msg.content]
                     if isinstance(msg.content, list) else ["string"])
            assert types == (["thinking", "text"] if thinking else ["string"])
            calls[-1]["langchain_content"] = types

    env = {"OPENAI_API_KEY": "offline", "ANTHROPIC_API_KEY": "offline",
           "PATH": os.environ["PATH"], "HOME": os.environ["HOME"]}
    with patch.dict(os.environ, env, clear=True), \
         patch("socket.socket.connect", side_effect=AssertionError("Network disabled")) as connect, \
         patch.object(http.HTTPTransport, "handle_request", http.MockTransport(respond).handle_request):
        with TemporaryDirectory() as folder:
            llm = make_llm(DEFAULT_CLAUDE_MODEL) if claude else make_llm(DEFAULT_OPENAI_MODEL)
            llm.callbacks.append(Capture())
            agent = SpatialAgent(llm=llm, save_path=folder, skill_retrieval=True,
                                 tool_retrieval=True, act_timeout=60)
            state = agent.run(QUESTION, config={"recursion_limit": 8})
            assert agent.skill_manager.skills["database_query"] in agent._selected_skill
            assert "search_czi_datasets" in agent._active_tools
            assert len(agent.observation_log) == 1
            step = agent.observation_log[0]
            assert step["code_snippet"] == CODE
            assert step["result_summary"].strip() == "Output:\n" + EXPECTED
            assert state["messages"][-1].text == REPLIES[4][1]
            report_subagent.invoke({"user_query": QUESTION, "data_info": "CZI CSV", "save_path": folder})
            report = (Path(folder) / "deep_research_report.md").read_text()
            assert report.startswith(REPLIES[5][1]) and "fixture-marker" not in report
            assert len(calls) == len(REPLIES)
            assert all("langchain_content" in call for call in calls[:5])
            connect.assert_not_called()
            return {"mode": "mock HTTP responses, real local CSV execution", "model": model,
                    "client": type(llm).__name__, "thinking_fixture": thinking, "calls": calls,
                    "skill": "database_query", "selected_tool": "search_czi_datasets",
                    "executed_code": step["code_snippet"], "executor_output": step["result_summary"],
                    "mocked_conclusion": state["messages"][-1].text, "report_text_verified": True}


results = [run("anthropic", True), run("anthropic", False), run("openai", False)]
out = Path("experiments/direct-mocks")
out.mkdir(exist_ok=True, parents=True)
for provider, runs in [("anthropic", results[:2]), ("openai", results[2:])]:
    packages = ["langchain-core", "langchain-" + provider, provider, "langgraph", "httpx", "httpx2"]
    data = {"provider": provider, "network_calls": 0, "skill_retrieval": True,
            "tool_retrieval": True, "question": QUESTION,
            "versions": {p: version(p) for p in packages}, "runs": runs}
    (out / f"{provider}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(provider, len(runs), "passed")
```
