.PHONY: test-ep16-repack test-ep16-repack-asan

EP16_REPACK_TEST := tests/test_ep16_repack.cpp include/s16_ep16_repack.hpp include/s16_types.hpp

$(BUILD_DIR)/test_ep16_repack: $(EP16_REPACK_TEST) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/test_ep16_repack_asan: $(EP16_REPACK_TEST) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $< -o $@

test-ep16-repack: $(BUILD_DIR)/test_ep16_repack
	./$<

test-ep16-repack-asan: $(BUILD_DIR)/test_ep16_repack_asan
	./$<

MODULE_TESTS += test-ep16-repack
MODULE_ASAN_TESTS += test-ep16-repack-asan
