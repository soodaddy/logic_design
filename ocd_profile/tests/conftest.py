def pytest_configure(config):
    config.addinivalue_line("markers", "rcwa: tests that run (small, single-process) RCWA computations")
