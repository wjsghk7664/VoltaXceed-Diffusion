cmake_minimum_required(VERSION 3.24)
project(VoltaXceedDiffusion VERSION 0.3.0 LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(VXD_CUDA "Enable CUDA GPU kernels (Volta sm_70 native + sm_80+ Tensor-Core verification)" ON)
option(VXD_BUILD_SHARED "Build vxd_shared (.dll / .so) C-ABI shared library for external application embedding" ON)
option(VXD_WERROR "Treat compiler warnings as errors" OFF)

if(MSVC)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/EHsc;/bigobj>"
  )
  if(VXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/WX>")
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-fPIC>"
  )
  if(VXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
  endif()
endif()

set(VXD_HOST_SOURCES
  src/core/model_loader.cpp
  src/core/scheduler.cpp
  src/core/planner.cpp
  src/ref/cpu_ref.cpp
  src/api/c_api.cpp
)

if(VXD_CUDA)
  set(_VXD_NVCC_PROBE "")
  if(DEFINED CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CUDA_COMPILER}")
    set(_VXD_NVCC_PROBE "${CMAKE_CUDA_COMPILER}")
  else()
    find_program(_VXD_NVCC_PROBE nvcc PATHS "/usr/local/cuda/bin" NO_CACHE)
  endif()
  set(_VXD_NVCC_GPU_CODES "")
  if(_VXD_NVCC_PROBE)
    execute_process(
      COMMAND "${_VXD_NVCC_PROBE}" --list-gpu-code
      RESULT_VARIABLE _VXD_NVCC_L_RC
      OUTPUT_VARIABLE _VXD_NVCC_L_OUT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_VXD_NVCC_L_RC EQUAL 0 AND _VXD_NVCC_L_OUT)
      string(REGEX REPLACE "[\r\n]+" ";" _VXD_NVCC_GPU_CODES "${_VXD_NVCC_L_OUT}")
      list(TRANSFORM _VXD_NVCC_GPU_CODES STRIP)
    endif()
  endif()

  if(NOT DEFINED VXD_CUDA_ARCH)
    if(NOT _VXD_NVCC_GPU_CODES OR "sm_70" IN_LIST _VXD_NVCC_GPU_CODES)
      set(VXD_CUDA_ARCH "70-real" CACHE STRING "Target CUDA architecture (Volta sm_70 default)")
    else()
      message(STATUS "nvcc does not list sm_70 (dropped in CUDA 13.x+); defaulting VXD_CUDA_ARCH=86-real for local verification. Use CUDA 12.8/12.9 on V100 nodes for 70-real.")
      set(VXD_CUDA_ARCH "86-real" CACHE STRING "Target CUDA architecture")
    endif()
  endif()

  set(CMAKE_CUDA_ARCHITECTURES "${VXD_CUDA_ARCH}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(MSVC)
    add_link_options(/NODEFAULTLIB:LIBCMT)
  endif()

  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  message(STATUS "VoltaXceed-Diffusion CUDA enabled: arch=${VXD_CUDA_ARCH}, nvcc=${CMAKE_CUDA_COMPILER_VERSION}")

  if(MSVC)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc,/permissive-,/bigobj,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter,-fPIC>"
    )
    if(VXD_WERROR)
      add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>")
    endif()
  endif()

  set(VXD_ALL_SOURCES
    ${VXD_HOST_SOURCES}
    src/kern/sm70_vtq_gemm.cu
    src/kern/sm70_flash_sage_attn.cu
    src/kern/sm70_dit_ops.cu
    src/kern/sm70_vae3d.cu
    src/engine/wan_vae3d.cu
    src/engine/streaming_engine.cu
  )

  add_library(vxd_core STATIC ${VXD_ALL_SOURCES})
  set_target_properties(vxd_core PROPERTIES
    CUDA_ARCHITECTURES "${VXD_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
  )
  target_compile_definitions(vxd_core PUBLIC VXD_HAS_CUDA=1)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(vxd_core PUBLIC CUDA::cudart_static)

  if(VXD_BUILD_SHARED)
    add_library(vxd_shared SHARED src/api/c_api.cpp)
    target_compile_definitions(vxd_shared PRIVATE VXD_SHARED_EXPORTS=1 VXD_HAS_CUDA=1)
    target_include_directories(vxd_shared PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(vxd_shared PRIVATE vxd_core CUDA::cudart_static)
    if(WIN32)
      set_target_properties(vxd_shared PROPERTIES OUTPUT_NAME "vxd_shared")
    else()
      set_target_properties(vxd_shared PROPERTIES OUTPUT_NAME "vxd")
    endif()
  endif()
else()
  message(STATUS "VoltaXceed-Diffusion building in Host-Only mode (VXD_CUDA=OFF)")
  add_library(vxd_core STATIC ${VXD_HOST_SOURCES} src/cli/vxd_host_stubs.cpp)
  set_target_properties(vxd_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(vxd_core PUBLIC VXD_HAS_CUDA=0)

  if(VXD_BUILD_SHARED)
    add_library(vxd_shared SHARED src/api/c_api.cpp)
    target_compile_definitions(vxd_shared PRIVATE VXD_SHARED_EXPORTS=1 VXD_HAS_CUDA=0)
    target_include_directories(vxd_shared PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(vxd_shared PRIVATE vxd_core)
    if(WIN32)
      set_target_properties(vxd_shared PROPERTIES OUTPUT_NAME "vxd_shared")
    else()
      set_target_properties(vxd_shared PROPERTIES OUTPUT_NAME "vxd")
    endif()
  endif()
endif()

target_include_directories(vxd_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

add_executable(vxd src/cli/vxd_main.cpp)
target_link_libraries(vxd PRIVATE vxd_core)

enable_testing()
add_executable(test_vxd_core tests/test_vxd_core.cpp)
target_link_libraries(test_vxd_core PRIVATE vxd_core)
add_test(NAME vxd_core_unit_tests COMMAND test_vxd_core)

install(TARGETS vxd vxd_core
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
if(VXD_BUILD_SHARED)
  install(TARGETS vxd_shared
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  )
endif()
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/vxd"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
  "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/voltaxceed-diffusion"
)
