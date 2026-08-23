cmake_minimum_required(VERSION 3.15)
project(xor_signal_codec CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/O2 /W4 /EHsc)
else()
  add_compile_options(-O3 -Wall -Wextra)
endif()

include_directories(include)

add_executable(codec_test tests/codec_test.cpp)
add_executable(codec_bench src/codec_bench.cpp)
add_executable(roundtrip_verify src/roundtrip_verify.cpp)

# Sanitizer variants, Linux/Clang/GCC only. MSVC has /fsanitize=address but no
# UBSan, and the numbers in the README come from the WSL2 build, so the option
# is gated rather than silently doing something different on Windows.
option(ENABLE_SANITIZERS "Build the check suite with ASan and UBSan" OFF)
if(ENABLE_SANITIZERS)
  if(MSVC)
    message(FATAL_ERROR "ENABLE_SANITIZERS is for the GCC/Clang build; see README")
  endif()
  add_executable(codec_test_asan tests/codec_test.cpp)
  target_compile_options(codec_test_asan PRIVATE -fsanitize=address,undefined
                         -fno-omit-frame-pointer -g -O1)
  target_link_options(codec_test_asan PRIVATE -fsanitize=address,undefined)
endif()

# ---------------------------------------------------------------------------
# Optional nanobind extension (python/xorsig_ext.cpp). Off by default so the
# C++ side configures on a machine with no Python development headers.
# ---------------------------------------------------------------------------
option(BUILD_PYTHON_BINDING "Build the nanobind zero-copy Python extension" OFF)

if(BUILD_PYTHON_BINDING)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import nanobind, sys; sys.stdout.write(nanobind.cmake_dir())"
    OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
    RESULT_VARIABLE NANOBIND_FOUND_RC
    ERROR_QUIET)
  if(NOT NANOBIND_FOUND_RC EQUAL 0)
    message(FATAL_ERROR "nanobind not importable by ${Python_EXECUTABLE}. Run: pip install nanobind")
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(xorsig_ext STABLE_ABI NB_STATIC python/xorsig_ext.cpp)
  target_include_directories(xorsig_ext PRIVATE include)
endif()
