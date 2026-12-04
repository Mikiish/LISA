cmake_minimum_required(VERSION 3.14)
project(lisa_workers LANGUAGES C CXX)

set(LISA_GGML_DIR "" CACHE PATH "Path to the pinned GGML source directory")
if(NOT EXISTS "${LISA_GGML_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Run scripts/build-worker.sh or set LISA_GGML_DIR")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
add_subdirectory("${LISA_GGML_DIR}" ggml)

add_executable(lisa-worker worker.cpp)
target_compile_features(lisa-worker PRIVATE cxx_std_20)
target_link_libraries(lisa-worker PRIVATE ggml)
