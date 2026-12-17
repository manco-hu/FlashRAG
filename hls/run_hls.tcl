set source_dir [file dirname [file normalize [info script]]]
set build_dir [file join $source_dir build]
file mkdir $build_dir
cd $build_dir
open_project pq_filter_hls
set_top fpga_pq_filter
add_files [file join $source_dir pq_filter.cpp]
add_files -tb [file join $source_dir test_pq_filter.cpp] -cflags "-ffp-contract=off -fno-fast-math"
add_files -tb [file join $source_dir .. ref pq_reference.cpp] -cflags "-ffp-contract=off -fno-fast-math"
open_solution -flow_target vitis solution1
set_part $::env(HLS_PART)
create_clock -period [expr {1000.0 / $::env(HLS_CLOCK_MHZ)}] -name default
set sim_args {}
if {[info exists ::env(HLS_SIM_LDFLAGS)] && $::env(HLS_SIM_LDFLAGS) ne ""} {
    set sim_args [list -ldflags $::env(HLS_SIM_LDFLAGS)]
}
csim_design {*}$sim_args
if {$::env(HLS_STAGE) eq "cosim"} {
    csynth_design
    cosim_design -rtl verilog {*}$sim_args
}
exit
