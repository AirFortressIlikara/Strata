# Strata on LoongGPU LG200 - minimal standalone backend skeleton (mirrors sycl/ and metal/).
#
# Links Strata's own quant layer (with the LoongArch64 LSX tier) together with lggpu-rt's
# liblggpu_rt.so and liblggpu_blas.so (GEMV/GEMM + LSX math/NN primitives).
cmake_minimum_required(VERSION 3.24)
project(strata_lggpu VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(STRATA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(LGGPU_RT_ROOT "${STRATA_ROOT}/../../../lggpu-rt" CACHE PATH "Path to lggpu-rt source tree")
set(LGGPU_RT_BUILD "${LGGPU_RT_ROOT}/build-loongarch64" CACHE PATH "Path to lggpu-rt LoongArch64 build dir")

if(NOT EXISTS "${LGGPU_RT_ROOT}/include/lggpu_rt.h")
  message(FATAL_ERROR "lggpu_rt.h not found under LGGPU_RT_ROOT=${LGGPU_RT_ROOT}")
endif()
if(NOT EXISTS "${LGGPU_RT_BUILD}/liblggpu_rt.so" OR NOT EXISTS "${LGGPU_RT_BUILD}/liblggpu_blas.so")
  message(FATAL_ERROR "liblggpu_rt.so / liblggpu_blas.so not found under LGGPU_RT_BUILD=${LGGPU_RT_BUILD}")
endif()

set(STRATA_CPU_X86 OFF)
set(STRATA_BUILD_TESTS OFF)
set(STRATA_QUANT_ROOT "${STRATA_ROOT}")
include(${STRATA_ROOT}/cmake/backends/quant.cmake)
strata_quant_layer()

add_library(lggpu_rt SHARED IMPORTED)
set_target_properties(lggpu_rt PROPERTIES
  IMPORTED_LOCATION "${LGGPU_RT_BUILD}/liblggpu_rt.so"
  INTERFACE_INCLUDE_DIRECTORIES "${LGGPU_RT_ROOT}/include")

add_library(lggpu_blas SHARED IMPORTED)
set_target_properties(lggpu_blas PROPERTIES
  IMPORTED_LOCATION "${LGGPU_RT_BUILD}/liblggpu_blas.so"
  INTERFACE_INCLUDE_DIRECTORIES "${LGGPU_RT_ROOT}/include")

find_package(OpenMP REQUIRED)
add_executable(lggpu_strata_probe lggpu_strata_probe.cpp)
target_include_directories(lggpu_strata_probe PRIVATE "${STRATA_ROOT}/include" "${LGGPU_RT_ROOT}/include")
target_link_libraries(lggpu_strata_probe PRIVATE strata_quant lggpu_blas lggpu_rt OpenMP::OpenMP_CXX)
set_target_properties(lggpu_strata_probe PROPERTIES
  BUILD_RPATH "\$ORIGIN:${LGGPU_RT_BUILD}"
  INSTALL_RPATH "\$ORIGIN")

add_executable(lggpu_strata_gguf_bench lggpu_strata_gguf_bench.cpp)
target_include_directories(lggpu_strata_gguf_bench PRIVATE "${STRATA_ROOT}/include" "${LGGPU_RT_ROOT}/include")
target_link_libraries(lggpu_strata_gguf_bench PRIVATE strata_quant lggpu_blas lggpu_rt OpenMP::OpenMP_CXX)
set_target_properties(lggpu_strata_gguf_bench PROPERTIES
  BUILD_RPATH "\$ORIGIN:${LGGPU_RT_BUILD}"
  INSTALL_RPATH "\$ORIGIN")

add_executable(lggpu_nvme_moe_bench lggpu_nvme_moe_bench.cpp)
target_include_directories(lggpu_nvme_moe_bench PRIVATE "${STRATA_ROOT}/include" "${LGGPU_RT_ROOT}/include")
target_link_libraries(lggpu_nvme_moe_bench PRIVATE strata_quant lggpu_blas lggpu_rt OpenMP::OpenMP_CXX)
set_target_properties(lggpu_nvme_moe_bench PROPERTIES
  BUILD_RPATH "\$ORIGIN:${LGGPU_RT_BUILD}"
  INSTALL_RPATH "\$ORIGIN")

file(GLOB STRATA_ZSTD_DEC_SRCS
  "${STRATA_ROOT}/third_party/zstd-dec/common/*.c"
  "${STRATA_ROOT}/third_party/zstd-dec/decompress/*.c")
add_library(strata_zstd_dec STATIC ${STRATA_ZSTD_DEC_SRCS})
target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM)
target_include_directories(strata_zstd_dec PUBLIC "${STRATA_ROOT}/third_party/zstd-dec")

add_library(strata_q4_io STATIC
  "${STRATA_ROOT}/src/artifact/strata_reader.cpp"
  "${STRATA_ROOT}/src/q4lite/q4_file.cpp"
  "${STRATA_ROOT}/src/q4lite/q4_ple.cpp")
target_include_directories(strata_q4_io PUBLIC "${STRATA_ROOT}/include" "${STRATA_ROOT}/third_party/zstd-dec")
target_link_libraries(strata_q4_io PUBLIC strata_zstd_dec strata_quant)

add_executable(q4lite_inspect q4lite_inspect.cpp)
target_link_libraries(q4lite_inspect PRIVATE strata_q4_io)

add_executable(q4lite_ref_test q4lite_ref_test.cpp)
target_include_directories(q4lite_ref_test PRIVATE "${STRATA_ROOT}/include" "${LGGPU_RT_ROOT}/include")
target_link_libraries(q4lite_ref_test PRIVATE strata_quant lggpu_blas lggpu_rt OpenMP::OpenMP_CXX)
set_target_properties(q4lite_ref_test PROPERTIES
  BUILD_RPATH "\$ORIGIN:${LGGPU_RT_BUILD}"
  INSTALL_RPATH "\$ORIGIN")

add_executable(q4lite_real_bench q4lite_real_bench.cpp)
target_include_directories(q4lite_real_bench PRIVATE "${STRATA_ROOT}/include" "${LGGPU_RT_ROOT}/include")
target_link_libraries(q4lite_real_bench PRIVATE strata_q4_io strata_quant lggpu_blas lggpu_rt OpenMP::OpenMP_CXX)
set_target_properties(q4lite_real_bench PROPERTIES
  BUILD_RPATH "\$ORIGIN:${LGGPU_RT_BUILD}"
  INSTALL_RPATH "\$ORIGIN")

add_executable(q4lite_generate q4lite_generate.cpp)
target_include_directories(q4lite_generate PRIVATE "${STRATA_ROOT}/include" "${LGGPU_RT_ROOT}/include")
target_link_libraries(q4lite_generate PRIVATE strata_q4_io strata_quant lggpu_blas lggpu_rt OpenMP::OpenMP_CXX)
set_target_properties(q4lite_generate PROPERTIES
  BUILD_RPATH "\$ORIGIN:${LGGPU_RT_BUILD}"
  INSTALL_RPATH "\$ORIGIN")
