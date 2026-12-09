import llmgw


async def test_smoke() -> None:
    assert llmgw.__name__ == "llmgw"
