# Phase 2B Track 5: s16-serve HTTP/1.1 + SSE Frontend, FlatMergeMap BPE & K3.1 XTML Module

FRONT_INC := -Ifront/include

FRONT_HEADERS := \
    $(PUBLIC_HEADERS) \
    front/include/s16_sha256.hpp \
    front/include/s16_json.hpp \
    front/include/s16_unicode_classes.inc \
    front/include/s16_tiktoken.hpp \
    front/include/s16_image.hpp \
    front/include/s16_xtml.hpp \
    front/include/s16_grammar.hpp \
    front/include/s16_pace_hub.hpp \
    front/include/s16_response_store.hpp \
    front/include/s16_http_server.hpp

FRONT_LIB_SRCS := \
    front/src/s16_json.cpp \
    front/src/s16_tiktoken.cpp \
    front/src/s16_image.cpp \
    front/src/s16_xtml.cpp \
    front/src/s16_grammar.cpp \
    front/src/pace_hub.cpp \
    front/src/response_store.cpp \
    front/src/http_server.cpp

FRONT_MAIN_SRC  := front/src/main.cpp
FRONT_OBJS      := $(patsubst front/src/%.cpp,$(BUILD_DIR)/front_%.o,$(FRONT_LIB_SRCS))
FRONT_ASAN_OBJS := $(patsubst front/src/%.cpp,$(BUILD_DIR)/front_asan_%.o,$(FRONT_LIB_SRCS))
FRONT_TSAN_OBJS := $(patsubst front/src/%.cpp,$(BUILD_DIR)/front_tsan_%.o,$(FRONT_LIB_SRCS))

$(BUILD_DIR)/front_%.o: front/src/%.cpp $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(FRONT_INC) -c $< -o $@

$(BUILD_DIR)/front_asan_%.o: front/src/%.cpp $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $(FRONT_INC) -c $< -o $@

$(BUILD_DIR)/front_tsan_%.o: front/src/%.cpp $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) $(FRONT_INC) -c $< -o $@

$(BUILD_DIR)/s16-serve: $(FRONT_OBJS) $(FRONT_MAIN_SRC) $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(FRONT_INC) $(FRONT_MAIN_SRC) $(FRONT_OBJS) $(RPATH_FLAGS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_xtml_tokenizer: tests/test_xtml_tokenizer.cpp $(FRONT_OBJS) $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(FRONT_INC) tests/test_xtml_tokenizer.cpp $(FRONT_OBJS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_http_e2e: tests/test_http_e2e.cpp $(FRONT_OBJS) $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(FRONT_INC) tests/test_http_e2e.cpp $(FRONT_OBJS) $(RPATH_FLAGS) -o $@ $(HOST_LIBS)

# Schema constraints must agree between generation and HTTP tool validation.
$(BUILD_DIR)/test_grammar: tests/test_grammar.cpp $(FRONT_OBJS) $(FRONT_HEADERS) $(ENGINE_HEADERS) $(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(FRONT_INC) $< $(FRONT_OBJS) $(BUILD_DIR)/libs16_cpu.$(SHLIB_EXT) $(RPATH_FLAGS) -o $@ $(HOST_LIBS)

.PHONY: run-test-grammar
run-test-grammar: $(BUILD_DIR)/test_grammar
	./$(BUILD_DIR)/test_grammar

.PHONY: s16-serve run-test-xtml-tokenizer run-test-http-e2e run-test-front-asan run-test-front-tsan

s16-serve: $(BUILD_DIR)/s16-serve

run-test-xtml-tokenizer: $(BUILD_DIR)/test_xtml_tokenizer
	./$(BUILD_DIR)/test_xtml_tokenizer

run-test-http-e2e: $(BUILD_DIR)/s16-serve $(BUILD_DIR)/test_http_e2e $(if $(CPU_SRCS),lib-cpu)
	./$(BUILD_DIR)/test_http_e2e

# Sanitizer targets (instrumented front + instrumented libs16_cpu shared lib when CPU_SRCS present)
$(BUILD_DIR)/test_xtml_tokenizer_asan: tests/test_xtml_tokenizer.cpp $(FRONT_ASAN_OBJS) $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $(FRONT_INC) tests/test_xtml_tokenizer.cpp $(FRONT_ASAN_OBJS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_http_e2e_asan: tests/test_http_e2e.cpp $(FRONT_ASAN_OBJS) $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) $(FRONT_INC) tests/test_http_e2e.cpp $(FRONT_ASAN_OBJS) $(RPATH_FLAGS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/libs16_cpu_asan.$(SHLIB_EXT): $(ALL_CPU_HEADERS) $(CPU_SRCS) Makefile mk/front.mk | $(BUILD_DIR)
	$(CXX) $(SANITIZE_ASAN_FLAGS) -fPIC $(SHLIB_FLAGS) $(CPU_SRCS) -o $@ $(HOST_LIBS)

run-test-front-asan: $(BUILD_DIR)/test_xtml_tokenizer_asan $(BUILD_DIR)/test_http_e2e_asan \
                     $(if $(CPU_SRCS),$(BUILD_DIR)/libs16_cpu_asan.$(SHLIB_EXT))
	./$(BUILD_DIR)/test_xtml_tokenizer_asan
	$(if $(CPU_SRCS),S16_E2E_CPU_LIB=$(BUILD_DIR)/libs16_cpu_asan.$(SHLIB_EXT)) ./$(BUILD_DIR)/test_http_e2e_asan

$(BUILD_DIR)/test_xtml_tokenizer_tsan: tests/test_xtml_tokenizer.cpp $(FRONT_TSAN_OBJS) $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) $(FRONT_INC) tests/test_xtml_tokenizer.cpp $(FRONT_TSAN_OBJS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/test_http_e2e_tsan: tests/test_http_e2e.cpp $(FRONT_TSAN_OBJS) $(FRONT_HEADERS) | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) $(FRONT_INC) tests/test_http_e2e.cpp $(FRONT_TSAN_OBJS) $(RPATH_FLAGS) -o $@ $(HOST_LIBS)

$(BUILD_DIR)/libs16_cpu_tsan.$(SHLIB_EXT): $(ALL_CPU_HEADERS) $(CPU_SRCS) Makefile mk/front.mk | $(BUILD_DIR)
	$(CXX) $(SANITIZE_TSAN_FLAGS) -fPIC $(SHLIB_FLAGS) $(CPU_SRCS) -o $@ $(HOST_LIBS)

run-test-front-tsan: $(BUILD_DIR)/test_xtml_tokenizer_tsan $(BUILD_DIR)/test_http_e2e_tsan \
                     $(if $(CPU_SRCS),$(BUILD_DIR)/libs16_cpu_tsan.$(SHLIB_EXT))
	./$(BUILD_DIR)/test_xtml_tokenizer_tsan
	$(if $(CPU_SRCS),S16_E2E_CPU_LIB=$(BUILD_DIR)/libs16_cpu_tsan.$(SHLIB_EXT)) ./$(BUILD_DIR)/test_http_e2e_tsan

MODULE_TESTS      += s16-serve run-test-xtml-tokenizer run-test-grammar run-test-http-e2e
MODULE_ASAN_TESTS += run-test-front-asan
MODULE_TSAN_TESTS += run-test-front-tsan
