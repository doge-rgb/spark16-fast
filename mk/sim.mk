# Phase 2B Track 6: Silicon Simulator, Operational Scripts & Documentation Tests

.PHONY: test-sim

MODULE_TESTS += test-sim

test-sim:
	python3 tests/test_sim_and_docs.py -v
