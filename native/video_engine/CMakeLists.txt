# The video engine (chapter 14): one long-lived DeepStream 9.2 process per GPU.
#
# Builds only inside the DeepStream image (docker/video-engine/Dockerfile, stages `build` and
# `test`); the pinned base carries Service Maker, GStreamer, grpc++ 1.51.1, protobuf 3.21.12,
# yaml-cpp and nlohmann-json from Ubuntu 24.04. Not a Cargo member.
#
#   op_video_proto    the contract's messages (protobuf only)
#   op_video_grpc     the contract's service stubs (grpc++)
#   op_video_core     windows, tracks, stills, refusals, box maths: no NVIDIA or GStreamer header
#   op_video_parsers  the nvinfer box parser (shared library nvinfer dlopens)
#
# Service Maker C++: https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_service_maker_cpp.html
# (find_package(nvds_service_maker) as its CMake samples do).
cmake_minimum_required(VERSION 3.25)
project(op_video_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(OP_VE_PIPELINE "Build the DeepStream parts (parsers, pipeline, CLI, server)" ON)
option(OP_VE_TESTS "Build the GoogleTest suite" ON)
option(OP_VE_CLANG_TIDY "Run clang-tidy on the engine's own sources (.clang-tidy)" OFF)

set(OP_VE_DS_ROOT "/opt/nvidia/deepstream/deepstream" CACHE PATH "DeepStream install root")

if(OP_VE_CLANG_TIDY)
  find_program(OP_VE_CLANG_TIDY_EXE NAMES clang-tidy-18 clang-tidy REQUIRED)
  set(OP_VE_TIDY_COMMAND "${OP_VE_CLANG_TIDY_EXE}"
      "--config-file=${CMAKE_CURRENT_SOURCE_DIR}/.clang-tidy" ${OP_VE_CLANG_TIDY_EXTRA})
endif()

# Warnings as errors and clang-tidy for the engine's own targets; generated code is left alone.
function(op_ve_strict target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
  if(OP_VE_CLANG_TIDY)
    set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${OP_VE_TIDY_COMMAND}")
  endif()
endfunction()

# -- the contract --------------------------------------------------------------------------------
find_package(Protobuf REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(prometheus-cpp CONFIG REQUIRED)

set(OP_VE_PROTO "${CMAKE_CURRENT_SOURCE_DIR}/proto/video_engine_v1.proto")
set(OP_VE_GEN "${CMAKE_CURRENT_BINARY_DIR}/gen")
set(OP_VE_GEN_MSGS "${OP_VE_GEN}/video_engine_v1.pb.cc" "${OP_VE_GEN}/video_engine_v1.pb.h")
set(OP_VE_GEN_GRPC "${OP_VE_GEN}/video_engine_v1.grpc.pb.cc" "${OP_VE_GEN}/video_engine_v1.grpc.pb.h")
add_custom_command(
  OUTPUT ${OP_VE_GEN_MSGS} ${OP_VE_GEN_GRPC}
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${OP_VE_GEN}"
  COMMAND protobuf::protoc --proto_path=${CMAKE_CURRENT_SOURCE_DIR}/proto --cpp_out=${OP_VE_GEN}
          --grpc_out=${OP_VE_GEN} --plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>
          ${OP_VE_PROTO}
  DEPENDS ${OP_VE_PROTO}
  COMMENT "protoc video_engine_v1.proto")

add_library(op_video_proto STATIC ${OP_VE_GEN_MSGS})
target_include_directories(op_video_proto SYSTEM PUBLIC "${OP_VE_GEN}")
target_link_libraries(op_video_proto PUBLIC protobuf::libprotobuf)

add_library(op_video_grpc STATIC ${OP_VE_GEN_GRPC})
target_link_libraries(op_video_grpc PUBLIC op_video_proto gRPC::grpc++)

# -- core (no NVIDIA or GStreamer header) ---------------------------------------------------------
add_library(op_video_core INTERFACE)
target_include_directories(op_video_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(op_video_core INTERFACE op_video_proto)

# -- DeepStream parts -----------------------------------------------------------------------------
if(OP_VE_PIPELINE)
  find_package(CUDAToolkit REQUIRED)
  # DeepStream's and CUDA's headers, as SYSTEM so -Werror stays on our own code.
  add_library(op_video_ds_headers INTERFACE)
  target_include_directories(op_video_ds_headers SYSTEM INTERFACE
                             "${OP_VE_DS_ROOT}/sources/includes" ${CUDAToolkit_INCLUDE_DIRS})

  add_library(op_video_parsers SHARED src/parsers/op_end2end_parser.cpp)
  target_link_libraries(op_video_parsers PRIVATE op_video_ds_headers)
  op_ve_strict(op_video_parsers)
  install(TARGETS op_video_parsers LIBRARY DESTINATION lib)
  install(DIRECTORY configs/ DESTINATION configs)

  # -- the server (lane L-VE1b): admission, service, status, metrics ------------------------------
  add_library(op_video_server STATIC src/server/admission.cpp src/server/event_queue.cpp
            src/server/request_check.cpp src/server/server.cpp src/server/service.cpp
            src/server/status.cpp src/server/metrics.cpp src/server/flags.cpp
            src/server/probe.cpp)
  target_link_libraries(op_video_server PUBLIC op_video_core op_video_grpc Threads::Threads
                        prometheus-cpp::pull prometheus-cpp::core)
  op_ve_strict(op_video_server)

  # The service binary links the pipeline of lane L-VE1a (the target that defines make_pipeline,
  # server/pipeline_factory.hpp); without it only the server library and its tests build.
  add_library(op_video_main OBJECT src/main.cpp)
  target_link_libraries(op_video_main PRIVATE op_video_server)
  op_ve_strict(op_video_main)
  if(TARGET op_video_pipeline)
    add_executable(video_engine $<TARGET_OBJECTS:op_video_main>)
    target_link_libraries(video_engine PRIVATE op_video_server op_video_pipeline)
    install(TARGETS video_engine RUNTIME DESTINATION bin)
  else()
    message(STATUS "video_engine: no op_video_pipeline target, the service binary is not built")
  endif()
endif()

# -- tests (GoogleTest from Ubuntu's libgtest-dev; build stage only) ------------------------------
if(OP_VE_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)

  # Discovery runs at test time, so a build without a GPU never executes a test binary.
  function(op_ve_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE GTest::gtest_main)
    op_ve_strict(${name})
    gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
  endfunction()

  if(OP_VE_PIPELINE)
    # -- the server's tests (lane L-VE1b) run against a fake VideoPipeline: no GPU, no DeepStream.
    foreach(t admission server_status server_analyse server_metrics server_flags)
      op_ve_test(op_video_${t}_tests tests/${t}_test.cpp)
      target_link_libraries(op_video_${t}_tests PRIVATE op_video_server)
    endforeach()
  endif()

  if(OP_VE_PIPELINE)
    op_ve_test(op_video_parser_tests tests/parser_test.cpp)
    target_link_libraries(op_video_parser_tests PRIVATE op_video_parsers op_video_ds_headers)
  endif()
endif()
