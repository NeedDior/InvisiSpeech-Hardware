# Host-side tests for firmware v0.2. Needs g++ (or clang++), Python 3 with numpy
# and pytest. No hardware or Arduino core required.
#
#   make test     C++ unit tests + Python end-to-end tests
#   make fir      regenerate fir_coeffs.h (needs scipy)

FW := ../invisispeech_v02
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -I$(FW)
CORE := $(FW)/adpcm.cpp $(FW)/decimator.cpp $(FW)/streamer.cpp
HDRS := $(wildcard $(FW)/*.h)
BUILD := build

.PHONY: test unit e2e fir clean

test: unit e2e

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_core: test_core.cpp $(CORE) $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ test_core.cpp $(CORE) -lm

$(BUILD)/stream_harness: stream_harness.cpp $(CORE) $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ stream_harness.cpp $(CORE) -lm

unit: $(BUILD)/test_core
	./$(BUILD)/test_core

e2e: $(BUILD)/stream_harness
	python3 -m pytest -q test_end_to_end.py

fir:
	python3 design_fir.py

clean:
	rm -rf $(BUILD)
