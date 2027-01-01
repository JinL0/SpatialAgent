# SpatialAgent retrieval traces

[Direct Anthropic and OpenAI checks with mocked HTTP responses](mocked/README.md) cover both shared defaults, skill retries, a multiline action, the observation and a report subagent. They run offline without provider credentials. Run the [three regression tests](mocked/test_direct_providers.py) from the root of this branch.

```bash
python -m unittest discover -s traces/mocked -v
```

## Live Bedrock and Google runs

These four runs used `SpatialAgent.run()` with `skill_retrieval=True` and `tool_retrieval=True`. All four selected `database_query`, executed multiline Python, and matched an independent count of [the CZI catalog](../data/czi_census_datasets_v4_short.csv). Of 656 distinct dataset IDs, 554 were human (84.45%) and 102 were mouse (15.55%).

| Trace | Client | What the trace shows |
| --- | --- | --- |
| [Claude Sonnet 5.6](01-claude-sonnet-bedrock.json) | AWS Bedrock Converse | All four responses contained reasoning followed by text. The agent inspected the tool source and counted datasets in one action. |
| [GPT-6.3 Astra](02-gpt-astra-bedrock.json) | AWS Bedrock Converse | The skill selector received plain text and the tool selector received multiple blocks. The agent corrected an undefined `data_path` in its second action. |
| [Gemini Carbon](03-gemini-carbon-google.json) | Google’s OpenAI-compatible endpoint | All four responses were plain text. The agent completed the count in one action. |
| [GPT-6.3 Astra follow-up](04-gpt-astra-bedrock-data-path.json) | AWS Bedrock Converse | With `data_path` available before library imports, the agent inspected the tool source and counted the CSV in one action. |

The `calls` array records content types and visible responses. Compare the planner’s `response_block` with `observations[].code_snippet` to check the executed Python. JSON encodes line breaks as `\n`. The `verification` object records the independent CSV check. In the first GPT run, a missing `scanpy` import interrupted setup before the Python tool could assign `data_path`. The follow-up used a local change that sets the paths when the Python namespace is created. Its prompt explicitly requested `data_path`. The trace records the base revision and the Git blob ID of the modified `spatialagent/tool/coding.py`.

## Factory calls for the recorded runs

Each run used one of these calls. `DEFAULT_BEDROCK_OPENAI_MODEL` resolves to `global.openai.gpt-6.3-astra`.

```python
from spatialagent.agent import (
    DEFAULT_BEDROCK_MODEL, DEFAULT_BEDROCK_OPENAI_MODEL, DEFAULT_GEMINI_MODEL, make_llm,
)

claude = make_llm(DEFAULT_BEDROCK_MODEL, max_tokens=2048)
gpt = make_llm(DEFAULT_BEDROCK_OPENAI_MODEL, max_tokens=2048)
gemini = make_llm(DEFAULT_GEMINI_MODEL, max_tokens=2048)
```

## Optional live run with direct provider credentials

This separate example exercises the direct Anthropic and OpenAI endpoints. The recorded runs above used Bedrock and Google.

Run from the repository root with the direct API keys configured and Azure overrides unset. This example makes live requests and executes model-generated Python.

```python
from spatialagent.agent import (
    DEFAULT_CLAUDE_MODEL, DEFAULT_OPENAI_MODEL, SpatialAgent, make_llm,
)

question = (
    "Use the database_query skill. Inspect search_czi_datasets with inspect_tool_code and print the "
    "source line naming its CSV. In the same multiline Python action, use pandas to count distinct "
    "dataset_id values per organism and overall in ./data/czi_census_datasets_v4_short.csv. "
    "Use only local inspection and this CSV. Wait for the result, then report both counts, percentages "
    "to two decimals, and the total."
)

def check_run(llm, name):
    agent = SpatialAgent(
        llm=llm,
        save_path=f"./experiments/review-{name}/",
        skill_retrieval=True,
        tool_retrieval=True,
        act_timeout=60,
    )
    state = agent.run(question, config={"recursion_limit": 8})
    assert any(
        "\n" in step["code_snippet"].strip() and "656" in step["result_summary"]
        for step in agent.observation_log
    )
    answer = state["messages"][-1].text
    assert all(value in answer for value in ("554", "102", "656"))
    print(name, answer)

check_run(make_llm(DEFAULT_CLAUDE_MODEL), "anthropic")
check_run(make_llm(DEFAULT_OPENAI_MODEL), "openai")
```
