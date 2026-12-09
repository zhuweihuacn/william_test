import llmgw


def test_import() -> None:
    assert llmgw.__name__ == "llmgw"


async def test_async_smoke() -> None:
    assert True
