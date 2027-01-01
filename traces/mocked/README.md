# Direct provider checks with mocked HTTP responses

| Public factory call | Response received by LangChain | Result |
| --- | --- | --- |
| [`make_llm(DEFAULT_CLAUDE_MODEL)`](anthropic.json) | Thinking block followed by text, then a separate plain-text run | Both passed |
| [`make_llm(DEFAULT_OPENAI_MODEL)`](openai.json) | Plain text | Passed |

These checks exercise the direct provider SDKs through `SpatialAgent.run()` with both retrieval settings enabled. The SDKs construct the requests. A local HTTP transport records each request and returns a fixed response. The tests check the URL, model and prompt for each step. A socket guard checks that no connections were attempted. The checks do not establish account access, model availability or live provider acceptance.

Each case forces a verbose first skill response to exercise the retry, selects `database_query` and `search_czi_datasets`, and compares the executed Python with the original multiline action. The Python tool reads the [bundled CSV](../../data/czi_census_datasets_v4_short.csv) and computes the counts locally. The follow-up request must include the real output as a user observation before the mock returns the scripted conclusion. A separate report subagent invocation verifies that its saved Markdown excludes the thinking block.

## Run the tests without credentials

From the root of the `test/traces-no-merge` branch, use a Python 3.11 SpatialAgent environment with both provider integrations installed. The [test source](test_direct_providers.py) uses the standard library’s `unittest` runner.

```bash
python -m unittest discover -s traces/mocked -v
```

To run only the Claude thinking-block regression, add `-k thinking_then_text` to the command. That case compares the exact multiline Python received by the executor with the original action. It fails if the planner uses `str(response.content)` and turns newlines into literal backslash sequences.

The tests use temporary output directories and leave the recorded JSON files unchanged. Those files list the SDK versions used for the original checks.
