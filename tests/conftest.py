# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
import sys
from pathlib import Path

import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for path in (HOLDEM / "bot", HOLDEM):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_addoption(parser):
    parser.addoption("--skip-latency-checks", action="store_true", default=False,
                     help="skip hardware-dependent latency thresholds, retaining functional checks")


@pytest.fixture
def latency_checks(request):
    return not request.config.getoption("--skip-latency-checks")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--skip-latency-checks"):
        for item in items:
            if item.name in ("test_decision_time", "test_full_range_timing"):
                item.add_marker(pytest.mark.skip(reason="latency benchmark excluded from functional preflight"))
