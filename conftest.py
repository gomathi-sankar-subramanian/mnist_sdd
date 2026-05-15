# Enforce test execution order: train must run before infer (checkpoint dependency).
collect_ignore_glob = []

def pytest_collection_modifyitems(items):
    ORDER = ["test_data", "test_model", "test_train", "test_infer", "test_tune"]
    def key(item):
        for i, name in enumerate(ORDER):
            if name in item.nodeid:
                return i
        return len(ORDER)
    items.sort(key=key)
