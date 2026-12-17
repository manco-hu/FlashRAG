VPP ?= v++
VITIS_HLS ?= vitis_hls
PLATFORM ?=
HLS_PART ?=
KERNEL_MHZ ?= 200
CXX ?= c++
BUILD := build
KERNEL := fpga_pq_filter
SOURCE := pq_filter.cpp

.PHONY: hw csim cosim native-test platform-check
hw: $(BUILD)/$(KERNEL).xclbin

platform-check:
	@test -n "$(PLATFORM)" && test -f "$(PLATFORM)" || { echo 'Set PLATFORM to the SmartSSD .xpfm path'; exit 1; }

$(BUILD)/$(KERNEL).xo: $(SOURCE) pq_filter.hpp ../common/pq_abi.hpp Makefile $(PLATFORM) | platform-check
	mkdir -p $(BUILD)
	$(VPP) -c -t hw --platform "$(PLATFORM)" -k $(KERNEL) --hls.clock $(KERNEL_MHZ)000000:$(KERNEL) \
	  --save-temps --temp_dir $(BUILD)/compile --log_dir $(BUILD)/logs/compile \
	  --report_dir $(BUILD)/reports/compile -o $@ $(SOURCE)

$(BUILD)/$(KERNEL).xclbin: $(BUILD)/$(KERNEL).xo connectivity.cfg Makefile
	$(VPP) -l -t hw --platform "$(PLATFORM)" --config connectivity.cfg --kernel_frequency 0:$(KERNEL_MHZ) \
	  --save-temps --temp_dir $(BUILD)/link --log_dir $(BUILD)/logs/link \
	  --report_dir $(BUILD)/reports/link -o $@ $<

csim cosim:
	@test -n "$(HLS_PART)" || { echo 'Set HLS_PART to the SmartSSD device part reported by platforminfo'; exit 1; }
	mkdir -p $(BUILD)
	HLS_PART="$(HLS_PART)" HLS_CLOCK_MHZ="$(KERNEL_MHZ)" HLS_STAGE="$@" $(VITIS_HLS) -f run_hls.tcl

native-test:
	@test -f "$(HLS_INCLUDE)/ap_int.h" || { echo 'Set HLS_INCLUDE to Vitis HLS include directory'; exit 1; }
	mkdir -p $(BUILD)
	$(CXX) -std=c++14 -O2 -g -fno-fast-math -ffp-contract=off -Wno-unknown-pragmas \
	  -isystem "$(HLS_INCLUDE)" $(SOURCE) test_pq_filter.cpp ../ref/pq_reference.cpp -o $(BUILD)/native-test
	$(BUILD)/native-test
