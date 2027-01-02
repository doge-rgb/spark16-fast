# Phase 2B Track 4: GB10 Blackwell (sm_121a) CUDA Host Emulators, Planners & Static Auditor
CUDA_TRACK_HEADERS := \
    $(PUBLIC_HEADERS) \
    tests/moe_rounding.hpp \
    tests/dsa_radix_cases.hpp \
    include/s16_boundary_profile.hpp \
    include/s16_decode_limits.hpp \
    include/s16_decode_scheduler.hpp \
    include/s16_spec_planner.hpp \
    include/s16_ep16_repack.hpp \
    include/s16_graph_cache.hpp \
    include/s16_gpu_startup.hpp \
    include/s16_gpu_engine.cuh \
    src/cuda_runtime/sharded_verify.hpp \
    include/s16_cuda_host_stub.hpp \
    include/s16_ptx_sm121.cuh \
    include/s16_kernels.cuh

CUDA_DEVICE_SYNTAX_TUS := \
    include/s16_ptx_sm121.cuh \
    include/s16_kernels.cuh \
    $(wildcard kernels/*.cu) \
    $(wildcard src/cuda_runtime/*.cu)

CUDA_HOST_TU_SRCS := $(wildcard src/cuda_host/*.cpp)
CUDA_PURE_CPU_REF := $(wildcard src/cpu_ref/norms_gemm_lmhead.cpp src/cpu_ref/kda_mla_moe_ref.cpp)

ifeq ($(words $(CUDA_PURE_CPU_REF)),2)
    CUDA_TEST_CPUREF_SRCS  := $(CUDA_PURE_CPU_REF)
    CUDA_TEST_CPUREF_FLAGS := -DS16_CUDA_TEST_WITH_CPU_REF=1
else
    CUDA_TEST_CPUREF_SRCS  :=
    CUDA_TEST_CPUREF_FLAGS :=
endif

$(BUILD_DIR)/test_cuda_host_launchers: tests/test_cuda_host_launchers.cpp $(CUDA_HOST_TU_SRCS) $(CUDA_TEST_CPUREF_SRCS) $(CUDA_TRACK_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(CUDA_TEST_CPUREF_FLAGS) tests/test_cuda_host_launchers.cpp $(CUDA_HOST_TU_SRCS) $(CUDA_TEST_CPUREF_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_cuda_host_launchers_asan: tests/test_cuda_host_launchers.cpp $(CUDA_HOST_TU_SRCS) $(CUDA_TEST_CPUREF_SRCS) $(CUDA_TRACK_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $(CUDA_TEST_CPUREF_FLAGS) tests/test_cuda_host_launchers.cpp $(CUDA_HOST_TU_SRCS) $(CUDA_TEST_CPUREF_SRCS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_cuda_host_launchers_tsan: tests/test_cuda_host_launchers.cpp $(CUDA_HOST_TU_SRCS) $(CUDA_TEST_CPUREF_SRCS) $(CUDA_TRACK_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) $(CUDA_TEST_CPUREF_FLAGS) tests/test_cuda_host_launchers.cpp $(CUDA_HOST_TU_SRCS) $(CUDA_TEST_CPUREF_SRCS) -o $@ $(HOST_LIBS)

.PHONY: audit-sm121 check-cuda-device-syntax test-cuda-host test-cuda-host-asan test-cuda-host-tsan test-cuda-gpu-parity

CUDA_KERNEL_TUS := $(wildcard kernels/*.cu)

$(BUILD_DIR)/test_cuda_sm121_gpu_parity: tests/test_cuda_sm121_gpu_parity.cu $(CUDA_KERNEL_TUS) $(CUDA_HOST_TU_SRCS) $(CUDA_PURE_CPU_REF) $(CUDA_TRACK_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_cuda_sm121_gpu_parity.cu $(CUDA_KERNEL_TUS) $(CUDA_HOST_TU_SRCS) $(CUDA_PURE_CPU_REF) -o $@ $(HOST_LIBS)

test-cuda-gpu-parity: $(BUILD_DIR)/test_cuda_sm121_gpu_parity
	./$(BUILD_DIR)/test_cuda_sm121_gpu_parity

ifeq ($(BACKEND),direct)
# Run the same silicon oracles through the deployed Direct host dispatch
# and packed SASS image. The test executable itself needs no toolkit.
$(BUILD_DIR)/test_direct_gpu_parity: tests/test_cuda_sm121_gpu_parity.cu $(BUILD_DIR)/libs16_fast.$(SHLIB_EXT) $(CUDA_TRACK_HEADERS)
	$(CXX) $(FAST_CXXFLAGS) -x c++ $< -x none -L$(BUILD_DIR) -ls16_fast $(RPATH_FLAGS) $(HOST_LIBS) -o $@

.PHONY: test-direct-gpu-parity
test-direct-gpu-parity: $(BUILD_DIR)/test_direct_gpu_parity
	./$(BUILD_DIR)/test_direct_gpu_parity
endif

audit-sm121:
	python3 tools/audit_sm121_kernels.py --selftest

check-cuda-device-syntax: $(CUDA_TRACK_HEADERS) $(CUDA_DEVICE_SYNTAX_TUS)
	@for tu in $(CUDA_DEVICE_SYNTAX_TUS); do \
		echo "[CUDA-AST] $(CXX) -DS16_HOST_CUDA_SYNTAX_CHECK=1 -fsyntax-only $$tu"; \
		$(CXX) $(CXXFLAGS) -DS16_HOST_CUDA_SYNTAX_CHECK=1 -x c++ -fsyntax-only $$tu || exit 1; \
	done
ifeq ($(BACKEND),direct)
	$(CXX) $(CXXFLAGS) -DS16_DIRECT=1 -x c++ -fsyntax-only tests/test_cuda_sm121_gpu_parity.cu
endif

$(BUILD_DIR)/test_sharded_verify_asan: tests/test_sharded_verify.cpp $(CUDA_TRACK_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $< -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_sharded_verify_tsan: tests/test_sharded_verify.cpp $(CUDA_TRACK_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) $< -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_sharded_verify: tests/test_sharded_verify.cpp $(CUDA_TRACK_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(HOST_LIBS)

test-cuda-host: audit-sm121 check-cuda-device-syntax $(BUILD_DIR)/test_cuda_host_launchers $(BUILD_DIR)/test_sharded_verify
	./$(BUILD_DIR)/test_sharded_verify
	./$(BUILD_DIR)/test_cuda_host_launchers

test-cuda-host-asan: audit-sm121 check-cuda-device-syntax $(BUILD_DIR)/test_cuda_host_launchers_asan $(BUILD_DIR)/test_sharded_verify_asan
	./$(BUILD_DIR)/test_sharded_verify_asan
	./$(BUILD_DIR)/test_cuda_host_launchers_asan

test-cuda-host-tsan: audit-sm121 check-cuda-device-syntax $(BUILD_DIR)/test_cuda_host_launchers_tsan $(BUILD_DIR)/test_sharded_verify_tsan
	./$(BUILD_DIR)/test_sharded_verify_tsan
	./$(BUILD_DIR)/test_cuda_host_launchers_tsan

MODULE_TESTS      += test-cuda-host
MODULE_ASAN_TESTS += test-cuda-host-asan
MODULE_TSAN_TESTS += test-cuda-host-tsan
