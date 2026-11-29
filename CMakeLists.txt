# Fine-tuning code for the title project. Builds against ../og-wann-cpp and
# ../snn-simulator WITHOUT modifying them: their sources and headers are only
# read (compiled into this build tree), never edited.
#
#   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
#
# Requires ../snn-simulator/build_cmake/libsnn_{core,encoding,engine}.a, which
# are the same libraries og-wann-cpp links against.
cmake_minimum_required(VERSION 3.16)
project(wann_finetuning VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(WANN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../og-wann-cpp)
set(SNN_DIR  ${CMAKE_CURRENT_SOURCE_DIR}/../snn-simulator)
set(SNN_BUILD ${SNN_DIR}/build_cmake)

find_package(OpenMP REQUIRED)
find_package(nlohmann_json 3.2.0 QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3 GIT_SHALLOW TRUE)
  set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
  set(JSON_Install    OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

# Core WANN sources (genome I/O, Ind, ...) compiled from og-wann-cpp as-is.
add_library(ft_wann_core STATIC
  ${WANN_DIR}/src/Ind.cpp
  ${WANN_DIR}/src/NsgaSort.cpp
  ${WANN_DIR}/src/Wann.cpp
  ${WANN_DIR}/src/DataGatherer.cpp
  ${WANN_DIR}/src/GenomeIO.cpp
  ${WANN_DIR}/src/Neighborhood.cpp)
target_include_directories(ft_wann_core PUBLIC ${WANN_DIR}/include)
target_link_libraries(ft_wann_core PUBLIC nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)

foreach(LIB core encoding engine)
  add_library(ft_snn_${LIB} STATIC IMPORTED GLOBAL)
  set_target_properties(ft_snn_${LIB} PROPERTIES
    IMPORTED_LOCATION             ${SNN_BUILD}/libsnn_${LIB}.a
    INTERFACE_INCLUDE_DIRECTORIES ${SNN_DIR}/include)
endforeach()

add_library(ft_rl_tools INTERFACE)
target_include_directories(ft_rl_tools INTERFACE ${SNN_DIR}/external/rl-tools/include)

# One evaluation server per task. The task is fixed at compile time because
# linking two SnnXxxTask.cpp files into one binary gives multiple-definition
# errors from rl-tools (same reason as og-wann-cpp's wann_eval_weights_<task>).
# The task's .cpp is NOT listed here: eval_server.cpp #includes it (unity build)
# so the M3 recorders (cpp/record_<task>.inc) can reuse its file-local helpers.
set(FT_TASKS car disc_mc acrobot)

foreach(T ${FT_TASKS})
  string(TOUPPER ${T} T_UC)
  add_executable(ft_eval_server_${T} cpp/eval_server.cpp)
  set_property(TARGET ft_eval_server_${T} APPEND PROPERTY OBJECT_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/records.hpp ${CMAKE_CURRENT_SOURCE_DIR}/cpp/record_${T}.inc)
  target_compile_definitions(ft_eval_server_${T} PRIVATE FT_TASK_${T_UC})
  target_link_libraries(ft_eval_server_${T} PRIVATE
    ft_wann_core ft_snn_engine ft_snn_encoding ft_snn_core ft_rl_tools OpenMP::OpenMP_CXX)
endforeach()
