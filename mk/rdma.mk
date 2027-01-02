# Phase 2B Track 2: 16-Node K2xK8 ConnectX-7 4-HCA RoCEv2 RDMA & Collectives Build Rules

RDMA_HEADERS := $(PUBLIC_HEADERS) include/s16_roce_td_verbs.hpp include/s16_boundary_profile.hpp include/s16_decode_limits.hpp
RDMA_SRCS := \
    src/rdma/sim_k2k8_fabric.cpp \
    src/rdma/roce_ibverbs_k2k8.cpp \
    src/rdma/collectives_k2k8.cpp

.PHONY: test-rdma test-rdma-asan test-rdma-tsan

$(BUILD_DIR)/test_rdma_k2k8: tests/test_rdma_k2k8.cpp $(RDMA_SRCS) $(RDMA_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(IBVERBS_FLAGS) tests/test_rdma_k2k8.cpp $(RDMA_SRCS) -o $@ $(IBVERBS_LIBS) $(HOST_LIBS)

$(BUILD_DIR)/test_collectives_16: tests/test_collectives_16.cpp $(RDMA_SRCS) $(RDMA_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(IBVERBS_FLAGS) tests/test_collectives_16.cpp $(RDMA_SRCS) -o $@ $(IBVERBS_LIBS) $(HOST_LIBS)

test-rdma: $(BUILD_DIR)/test_rdma_k2k8 $(BUILD_DIR)/test_collectives_16
	./$(BUILD_DIR)/test_rdma_k2k8
	./$(BUILD_DIR)/test_collectives_16

$(BUILD_DIR)/test_rdma_k2k8_asan: tests/test_rdma_k2k8.cpp $(RDMA_SRCS) $(RDMA_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $(IBVERBS_FLAGS) tests/test_rdma_k2k8.cpp $(RDMA_SRCS) -o $@ $(IBVERBS_LIBS) $(HOST_LIBS)

$(BUILD_DIR)/test_collectives_16_asan: tests/test_collectives_16.cpp $(RDMA_SRCS) $(RDMA_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $(IBVERBS_FLAGS) tests/test_collectives_16.cpp $(RDMA_SRCS) -o $@ $(IBVERBS_LIBS) $(HOST_LIBS)

test-rdma-asan: $(BUILD_DIR)/test_rdma_k2k8_asan $(BUILD_DIR)/test_collectives_16_asan
	./$(BUILD_DIR)/test_rdma_k2k8_asan
	./$(BUILD_DIR)/test_collectives_16_asan

$(BUILD_DIR)/test_rdma_k2k8_tsan: tests/test_rdma_k2k8.cpp $(RDMA_SRCS) $(RDMA_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) $(IBVERBS_FLAGS) tests/test_rdma_k2k8.cpp $(RDMA_SRCS) -o $@ $(IBVERBS_LIBS) $(HOST_LIBS)

$(BUILD_DIR)/test_collectives_16_tsan: tests/test_collectives_16.cpp $(RDMA_SRCS) $(RDMA_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) $(IBVERBS_FLAGS) tests/test_collectives_16.cpp $(RDMA_SRCS) -o $@ $(IBVERBS_LIBS) $(HOST_LIBS)

test-rdma-tsan: $(BUILD_DIR)/test_rdma_k2k8_tsan $(BUILD_DIR)/test_collectives_16_tsan
	./$(BUILD_DIR)/test_rdma_k2k8_tsan
	./$(BUILD_DIR)/test_collectives_16_tsan

MODULE_TESTS      += test-rdma
MODULE_ASAN_TESTS += test-rdma-asan
MODULE_TSAN_TESTS += test-rdma-tsan
