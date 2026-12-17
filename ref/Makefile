CXX ?= c++
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic

.PHONY: all
all: libpq_reference.so

libpq_reference.so: pq_reference.cpp ../common/pq_abi.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++14 -fno-fast-math -ffp-contract=off -fPIC -shared $< -o $@
