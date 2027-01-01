# Phase 2B Track 3: 16-Rank Lockstep Engine & Speculative Tree Planner Module Fragment

ENGINE_HEADERS := $(PUBLIC_HEADERS) include/s16_spec_planner.hpp include/s16_gpu_engine.cuh \
    include/s16_ep16_repack.hpp include/s16_graph_cache.hpp include/s16_gpu_startup.hpp \
    include/s16_decode_scheduler.hpp include/s16_decode_limits.hpp

$(BUILD_DIR)/test_spec_tree: tests/test_spec_tree.cpp $(ENGINE_HEADERS) $(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_spec_tree.cpp $(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT) $(RPATH_FLAGS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_engine_16rank: tests/test_engine_16rank.cpp $(ENGINE_HEADERS) $(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_engine_16rank.cpp $(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT) $(RPATH_FLAGS) -o $@ $(HOST_LIBS)

.PHONY: run-test-spec-tree run-test-engine-16rank run-test-engine-asan run-test-engine-tsan

run-test-spec-tree: $(BUILD_DIR)/test_spec_tree
	./$(BUILD_DIR)/test_spec_tree

run-test-engine-16rank: $(BUILD_DIR)/test_engine_16rank
	./$(BUILD_DIR)/test_engine_16rank

$(BUILD_DIR)/test_spec_tree_asan: tests/test_spec_tree.cpp $(ENGINE_HEADERS) $(CPU_SRCS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) tests/test_spec_tree.cpp $(CPU_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_engine_16rank_asan: tests/test_engine_16rank.cpp $(ENGINE_HEADERS) $(CPU_SRCS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) tests/test_engine_16rank.cpp $(CPU_SRCS) -o $@ $(HOST_LIBS)

run-test-engine-asan: $(BUILD_DIR)/test_spec_tree_asan $(BUILD_DIR)/test_engine_16rank_asan
	./$(BUILD_DIR)/test_spec_tree_asan
	./$(BUILD_DIR)/test_engine_16rank_asan

$(BUILD_DIR)/test_spec_tree_tsan: tests/test_spec_tree.cpp $(ENGINE_HEADERS) $(CPU_SRCS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) tests/test_spec_tree.cpp $(CPU_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_engine_16rank_tsan: tests/test_engine_16rank.cpp $(ENGINE_HEADERS) $(CPU_SRCS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) tests/test_engine_16rank.cpp $(CPU_SRCS) -o $@ $(HOST_LIBS)

run-test-engine-tsan: $(BUILD_DIR)/test_spec_tree_tsan $(BUILD_DIR)/test_engine_16rank_tsan
	./$(BUILD_DIR)/test_spec_tree_tsan
	./$(BUILD_DIR)/test_engine_16rank_tsan

MODULE_TESTS      += run-test-spec-tree run-test-engine-16rank
MODULE_ASAN_TESTS += run-test-engine-asan
MODULE_TSAN_TESTS += run-test-engine-tsan
