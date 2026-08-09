from scripts.verify_release_contract import verify


def test_release_dependency_contract_is_reproducible():
    assert verify() == []
