CXX ?= c++
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic
XILINX_XRT ?= /opt/xilinx/xrt

.PHONY: all
all: p2p_smoke fpga_query_worker

p2p_smoke: p2p_smoke.cpp ../ref/pq_reference.cpp ../common/pq_abi.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fno-fast-math -ffp-contract=off \
	  -isystem "$(XILINX_XRT)/include" p2p_smoke.cpp ../ref/pq_reference.cpp \
	  -L"$(XILINX_XRT)/lib" -Wl,-rpath,"$(XILINX_XRT)/lib" -lxrt_coreutil -pthread -o $@

fpga_query_worker: fpga_query_worker.cpp ../common/pq_abi.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 \
	  -isystem "$(XILINX_XRT)/include" $< \
	  -L"$(XILINX_XRT)/lib" -Wl,-rpath,"$(XILINX_XRT)/lib" -lxrt_coreutil -pthread -o $@
