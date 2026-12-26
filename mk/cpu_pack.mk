# Phase 2B Track 1: CPU Reference Oracle, .s16p PackVmmLoader, SafeTensors Packers & Parity Harness

S16_CPU_PACK_SRCS := \
    src/cpu_ref/norms_gemm_lmhead.cpp \
    src/cpu_ref/kda_mla_moe_ref.cpp \
    src/cpu_ref/spec_dspark_vision_runner.cpp \
    src/pack/pack_vmm_loader.cpp \
    src/pack/part16_safetensors_loader.cpp \
    src/pack/synthetic_pack_gen.cpp

S16_CPU_PACK_HDRS := $(PUBLIC_HEADERS) include/s16_pack_loader.hpp

$(BUILD_DIR)/s16-parity-harness: tools/parity_harness.cpp $(S16_CPU_PACK_SRCS) $(S16_CPU_PACK_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tools/parity_harness.cpp $(S16_CPU_PACK_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_cpu_ref: tests/test_cpu_ref.cpp $(S16_CPU_PACK_SRCS) $(S16_CPU_PACK_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_cpu_ref.cpp $(S16_CPU_PACK_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_pack: tests/test_pack.cpp $(S16_CPU_PACK_SRCS) $(S16_CPU_PACK_HDRS) $(BUILD_DIR)/s16-parity-harness | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_pack.cpp $(S16_CPU_PACK_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_cpu_ref_asan: tests/test_cpu_ref.cpp $(S16_CPU_PACK_SRCS) $(S16_CPU_PACK_HDRS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) tests/test_cpu_ref.cpp $(S16_CPU_PACK_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_pack_asan: tests/test_pack.cpp $(S16_CPU_PACK_SRCS) $(S16_CPU_PACK_HDRS) $(BUILD_DIR)/s16-parity-harness | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) tests/test_pack.cpp $(S16_CPU_PACK_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_pack_tsan: tests/test_pack.cpp $(S16_CPU_PACK_SRCS) $(S16_CPU_PACK_HDRS) $(BUILD_DIR)/s16-parity-harness | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) tests/test_pack.cpp $(S16_CPU_PACK_SRCS) -o $@ $(HOST_LIBS)

.PHONY: run-test-cpu-pack run-test-cpu-pack-asan run-test-cpu-pack-tsan

run-test-cpu-pack: $(BUILD_DIR)/test_cpu_ref $(BUILD_DIR)/test_pack $(BUILD_DIR)/s16-parity-harness
	./$(BUILD_DIR)/test_cpu_ref
	./$(BUILD_DIR)/test_pack
	python3 tools/verify_sglang_parity.py --selftest --harness $(BUILD_DIR)/s16-parity-harness

run-test-cpu-pack-asan: $(BUILD_DIR)/test_cpu_ref_asan $(BUILD_DIR)/test_pack_asan
	./$(BUILD_DIR)/test_cpu_ref_asan
	./$(BUILD_DIR)/test_pack_asan

run-test-cpu-pack-tsan: $(BUILD_DIR)/test_pack_tsan
	./$(BUILD_DIR)/test_pack_tsan

MODULE_TESTS      += run-test-cpu-pack
MODULE_ASAN_TESTS += run-test-cpu-pack-asan
MODULE_TSAN_TESTS += run-test-cpu-pack-tsan
