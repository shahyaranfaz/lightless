# Needs C++23: g++ 14 or newer, or clang++ 18 or newer.
CXX := g++
# Optional settings for this machine only, such as a different CXX.
-include local.mk

BUILD ?= build

# The net the tests use.
NET ?= SHAYVERI3_0_7.nnue
# Set this to a SHAYVERI checkout to also test against the real engine:
#   make test ENGINE=../SHAYVERI
ENGINE ?=

# The CPU reference has to give the same bits on every machine, so no -Ofast and no
# -march=native. -ffp-contract=off stops a*b+c being fused into one rounding step.
CXXFLAGS := \
	-std=c++23 \
	-O2 \
	-g \
	-ffp-contract=off \
	-Wall \
	-Wextra \
	-Wpedantic \
	-Wshadow \
	-Wconversion

# Several MinGW toolchains on one PATH means programs can load the wrong runtime DLL.
ifeq ($(OS),Windows_NT)
LDFLAGS := -static
EXE := .exe
endif

INCLUDES := -Isrc

CORE_SRC := \
	src/integer_eval.cpp \
	src/net.cpp \
	src/optimiser.cpp \
	src/params.cpp \
	src/position.cpp \
	src/reference.cpp

# Only the parts of the engine that its own NNUE test needs.
ENGINE_SRC := \
	src/attacks.cpp \
	src/board.cpp \
	src/fen.cpp \
	src/make.cpp \
	src/move_gen.cpp \
	src/nnue.cpp \
	src/nnue_avx2.cpp \
	src/nnue_update.cpp \
	src/zobrist.cpp \
	debug/embedded_nnue_stub.cpp

ENGINE_CXXFLAGS := -O3 -mbmi2 -march=native -isystem $(ENGINE)/include

CORE_OBJ := $(CORE_SRC:%.cpp=$(BUILD)/%.o)
ENGINE_OBJ := $(ENGINE_SRC:%.cpp=$(BUILD)/engine/%.o)

BIN := $(BUILD)/lightless$(EXE)
TESTS := test_net test_gradients test_optimiser
ifneq ($(ENGINE),)
TESTS += test_engine
endif

all: $(BIN)

$(BIN): $(BUILD)/src/main.o $(CORE_OBJ)
	$(CXX) -o $@ $^ $(LDFLAGS)

$(BUILD)/test_engine$(EXE): $(ENGINE_OBJ)

$(BUILD)/test_%$(EXE): $(BUILD)/tests/test_%.o $(CORE_OBJ)
	$(CXX) -o $@ $^ $(LDFLAGS)

$(BUILD)/tests/test_engine.o: CXXFLAGS += $(ENGINE_CXXFLAGS)

$(BUILD)/engine/%.o: $(ENGINE)/%.cpp
	@mkdir -p $(@D)
	$(CXX) -std=c++20 $(ENGINE_CXXFLAGS) -MMD -MP -c -o $@ $<

$(BUILD)/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -MMD -MP -c -o $@ $<

# Each test is its own target, so "make -j test" runs them side by side.
# Exit code 77 means the file the test needs is not there.
test: $(TESTS:%=run_%)

run_test_net run_test_gradients run_test_engine: ARGS = $(NET)

run_test_%: $(BUILD)/test_%$(EXE)
	@$< $(ARGS); code=$$?; \
	if [ $$code -eq 77 ]; then echo "[SKIP] test_$*"; \
	elif [ $$code -eq 0 ]; then echo "[PASS] test_$*"; \
	else echo "[FAIL] test_$*"; exit $$code; fi

format:
	clang-format -i src/*.h src/*.cpp tests/*.h tests/*.cpp

clean:
	rm -rf $(BUILD)

.PHONY: all test format clean
.SECONDARY:

-include $(wildcard $(BUILD)/src/*.d $(BUILD)/tests/*.d $(BUILD)/engine/*/*.d)
