# spark16-fast Cross-Platform Build System
# Supports:
#   - macOS (Darwin arm64/x86_64): Apple clang++20 / clang11 host builds, CPU oracle, ASan/UBSan/TSan
#   - Linux (aarch64 GB10 / x86_64): g++/clang++20 + nvcc compute_121a,code=sm_121a + libibverbs

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

BACKEND ?= direct
ifeq ($(BACKEND),direct)
    BUILD_DIR := build
else ifeq ($(BACKEND),cuda)
    BUILD_DIR := build/cuda-ref
else
    $(error BACKEND must be direct or cuda)
endif
.DELETE_ON_ERROR:
INC_DIRS  := -Iinclude

ifeq ($(UNAME_S),Darwin)
    CXX         ?= clang++
    CC          ?= clang
    SHLIB_EXT   := dylib
    SHLIB_FLAGS := -dynamiclib -Wl,-install_name,@rpath/libs16_cpu.dylib
    RPATH_FLAGS := -Wl,-rpath,@loader_path -Wl,-rpath,$(CURDIR)/$(BUILD_DIR)
    HOST_LIBS   := -lpthread -ldl
    ARCH_FLAGS  :=
else
    CXX         ?= g++
    CC          ?= gcc
    SHLIB_EXT   := so
    SHLIB_FLAGS := -shared -Wl,-z,nodelete
    RPATH_FLAGS := -Wl,-rpath,'$$ORIGIN'
    HOST_LIBS   := -lpthread -ldl
    ifeq ($(UNAME_M),aarch64)
        ARCH_FLAGS := -march=armv8.2-a+fp16+dotprod
    else
        ARCH_FLAGS :=
    endif
    ifneq ($(wildcard /usr/include/infiniband/verbs.h),)
        HAS_IBVERBS := 1
        IBVERBS_FLAGS := -DS16_HAS_IBVERBS=1
        IBVERBS_LIBS  := -libverbs
    endif
endif

WARN_FLAGS := -Wall -Wextra -Werror -pedantic
CXXFLAGS   := -std=c++20 -O2 -g $(WARN_FLAGS) $(ARCH_FLAGS) $(INC_DIRS) $(EXTRA_CXXFLAGS)
CFLAGS     := -std=c11 -O2 -g $(WARN_FLAGS) $(ARCH_FLAGS) $(INC_DIRS) $(EXTRA_CFLAGS)

SANITIZE_ASAN_FLAGS := -std=c++20 -O1 -g $(WARN_FLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer $(INC_DIRS)
SANITIZE_TSAN_FLAGS := -std=c++20 -O1 -g $(WARN_FLAGS) -fsanitize=thread -fno-omit-frame-pointer $(INC_DIRS)

# NVIDIA GB10 Blackwell (sm_121a) CUDA Toolchain Flags (Mandatory 'a' arch suffix for mxf8f6f4)
NVCC               ?= $(if $(wildcard /usr/local/cuda/bin/nvcc),/usr/local/cuda/bin/nvcc,nvcc)
NVCC_SM121_GENCODE := -gencode arch=compute_121a,code=sm_121a
NVCC_PTXAS_FLAGS   := -Xptxas=-v,--warn-on-spills,--warning-as-error
NVCCFLAGS          := -std=c++20 -O3 --cudart=static --expt-relaxed-constexpr $(NVCC_SM121_GENCODE) $(NVCC_PTXAS_FLAGS) \
                      $(INC_DIRS) $(IBVERBS_FLAGS) \
                      -Xcompiler "-fPIC -Wall -Wextra $(ARCH_FLAGS)"

PUBLIC_HEADERS := \
    include/s16_config.h \
    include/s16_runtime_modes.hpp \
    include/s16_types.hpp \
    include/s16_ep2_shuffle.hpp \
    include/s16_pack.h \
    include/s16_topo.hpp \
    include/s16_ctrl_wire.hpp \
    include/s16_sampling.hpp \
    include/s16_rdma.hpp \
    include/s16_kv_state.hpp \
    include/s16_cpu_ref.hpp \
    include/s16_fast.h

C_COMPAT_HEADERS := \
    include/s16_config.h \
    include/s16_pack.h \
    include/s16_fast.h

CUDA_SRCS      := $(wildcard src/*.cu src/cuda_runtime/*.cu kernels/*.cu)
CUDA_HOST_SRCS := $(wildcard src/cuda_host/*.cpp)
CPU_SRCS       := $(wildcard src/cpu_ref/*.cpp src/pack/*.cpp src/rdma/*.cpp src/engine/*.cpp)

MODULE_TESTS      :=
MODULE_ASAN_TESTS :=
MODULE_TSAN_TESTS :=

.PHONY: all check-c-headers test-abi test-abi-asan test-abi-tsan test-all test-asan test-tsan lib-cpu lib-cuda clean

all: test-abi

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Verify pure C11 compatibility of extern "C" headers
check-c-headers: $(C_COMPAT_HEADERS)
	@for hdr in $(C_COMPAT_HEADERS); do \
		$(CC) $(CFLAGS) -x c -fsyntax-only $$hdr; \
	done

$(BUILD_DIR)/test_headers_abi: tests/test_headers_abi.cpp $(PUBLIC_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_headers_abi.cpp -o $@ $(HOST_LIBS)

test-abi: check-c-headers $(BUILD_DIR)/test_headers_abi
	./$(BUILD_DIR)/test_headers_abi

$(BUILD_DIR)/test_headers_abi_asan: tests/test_headers_abi.cpp $(PUBLIC_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) tests/test_headers_abi.cpp -o $@ $(HOST_LIBS)

test-abi-asan: $(BUILD_DIR)/test_headers_abi_asan
	./$(BUILD_DIR)/test_headers_abi_asan

$(BUILD_DIR)/test_headers_abi_tsan: tests/test_headers_abi.cpp $(PUBLIC_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) tests/test_headers_abi.cpp -o $@ $(HOST_LIBS)

test-abi-tsan: $(BUILD_DIR)/test_headers_abi_tsan
	./$(BUILD_DIR)/test_headers_abi_tsan

ALL_CPU_HEADERS := $(wildcard include/*.h include/*.hpp include/*.cuh)

# Host/CPU reference shared library target
$(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT): $(ALL_CPU_HEADERS) $(CPU_SRCS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fPIC $(SHLIB_FLAGS) $(CPU_SRCS) -o $@ $(HOST_LIBS)

lib-cpu: $(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT)

# Independent objects keep the GPU build incremental and allow bounded parallelism.
FAST_CXXFLAGS := -std=c++20 -O3 -fPIC $(INC_DIRS) $(ARCH_FLAGS) $(IBVERBS_FLAGS)
FAST_OBJS := $(addprefix $(BUILD_DIR)/fast/,$(addsuffix .o,$(CUDA_SRCS) $(CUDA_HOST_SRCS) $(CPU_SRCS)))

ifeq ($(BACKEND),direct)
include mk/direct.rules
else
$(BUILD_DIR)/fast/%.cu.o: %.cu Makefile
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/libs16_fast.$(SHLIB_EXT): $(FAST_OBJS)
	$(NVCC) $(NVCCFLAGS) -shared -Xlinker -z -Xlinker nodelete $^ -o $@ $(IBVERBS_LIBS) $(HOST_LIBS)
endif

-include $(FAST_OBJS:.o=.d)
$(BUILD_DIR)/fast/%.cpp.o: %.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(FAST_CXXFLAGS) -MMD -MP -c $< -o $@

.PHONY: lib-fast gpu
# Preserve the original deployment target name as an alias.
lib-cuda lib-fast: $(BUILD_DIR)/libs16_fast.$(SHLIB_EXT)
gpu: lib-fast s16-serve

$(BUILD_DIR)/s16-pack-local: src/pack/part16_safetensors_loader.cpp src/pack/pack_vmm_loader.cpp $(ALL_CPU_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DS16_PACK_LOCAL_STANDALONE_MAIN $(filter %.cpp,$^) -o $@ $(HOST_LIBS)

.PHONY: s16-pack-local s16-parity-harness
s16-pack-local: $(BUILD_DIR)/s16-pack-local
s16-parity-harness: $(BUILD_DIR)/s16-parity-harness

# Auto-register per-track module fragments (mk/*.mk append to MODULE_TESTS, MODULE_ASAN_TESTS, MODULE_TSAN_TESTS)
-include $(wildcard mk/*.mk)

test-all: test-abi $(MODULE_TESTS)

# Each simulated cluster runs 16 lockstep ranks plus its NIC workers.
# Running several at once on macOS can starve a peer long enough to
# exceed the HTTP deadline. The builds can still proceed in parallel.
ifeq ($(UNAME_S),Darwin)
ifneq ($(filter test-all,$(MAKECMDGOALS)),)
run-test-spec-tree: | test-rdma
run-test-engine-16rank: | run-test-spec-tree
run-test-http-e2e: | run-test-engine-16rank
endif
endif

test-asan: test-abi-asan $(MODULE_ASAN_TESTS)

test-tsan: test-abi-tsan $(MODULE_TSAN_TESTS)

clean:
ifeq ($(BACKEND),direct)
	@if [ -d "$(BUILD_DIR)" ]; then find "$(BUILD_DIR)" -mindepth 1 -maxdepth 1 ! -name cuda-ref -exec rm -rf {} +; fi
else
	rm -rf $(BUILD_DIR)
endif
