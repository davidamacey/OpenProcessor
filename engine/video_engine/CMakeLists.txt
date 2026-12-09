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

set(CMAKE_CXX_STANDARD 20)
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
find_package(nlohmann_json 3.11 REQUIRED)

add_library(op_video_core STATIC
  src/core/box_math.cpp
  src/core/refusal.cpp
  src/core/still_schedule.cpp
  src/core/tracker_capture.cpp
  src/core/track_state.cpp
  src/core/window_builder.cpp)
target_include_directories(op_video_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(op_video_core PUBLIC op_video_proto PRIVATE nlohmann_json::nlohmann_json)
op_ve_strict(op_video_core)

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

  # Start checks of the configs: GLib's GKeyFile (nvinfer's own parser) and yaml-cpp.
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0)
  find_package(yaml-cpp REQUIRED)
  add_library(op_video_config STATIC src/pipeline/config_check.cpp)
  target_link_libraries(op_video_config PUBLIC op_video_core
                        PRIVATE PkgConfig::GST yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json)
  op_ve_strict(op_video_config)

  # DeepStream's libraries in the image (the Service Maker samples link the same set).
  set(OP_VE_DS_LIB "${OP_VE_DS_ROOT}/lib")
  find_library(OP_VE_NVDS_META nvds_meta PATHS "${OP_VE_DS_LIB}" REQUIRED NO_DEFAULT_PATH)
  find_library(OP_VE_NVDSGST_META nvdsgst_meta PATHS "${OP_VE_DS_LIB}" REQUIRED NO_DEFAULT_PATH)
  find_library(OP_VE_NVDSGST_HELPER nvdsgst_helper PATHS "${OP_VE_DS_LIB}" REQUIRED NO_DEFAULT_PATH)
  find_library(OP_VE_NVBUFSURFACE nvbufsurface PATHS "${OP_VE_DS_LIB}" REQUIRED NO_DEFAULT_PATH)
  find_library(OP_VE_JPEGENC nvds_batch_jpegenc PATHS "${OP_VE_DS_LIB}" REQUIRED NO_DEFAULT_PATH)
  find_package(nvds_service_maker REQUIRED PATHS "${OP_VE_DS_ROOT}/service-maker/cmake")

  # The parts a test can load without the GPU driver (no libcuda dependency): the meta reader
  # (libnvds_meta) and the slot bins' error sorting (GStreamer only).
  add_library(op_video_meta STATIC src/pipeline/meta_reader.cpp)
  target_link_libraries(op_video_meta PUBLIC op_video_core op_video_ds_headers PkgConfig::GST
                                             ${OP_VE_NVDS_META})
  op_ve_strict(op_video_meta)
  add_library(op_video_slots STATIC src/pipeline/slots.cpp src/pipeline/stream_clock.cpp)
  target_link_libraries(op_video_slots PUBLIC op_video_core PkgConfig::GST)
  op_ve_strict(op_video_slots)

  # Ending Service Maker's loop thread (no NVIDIA header: the test needs no driver).
  add_library(op_video_loop STATIC src/pipeline/loop_shutdown.cpp)
  target_include_directories(op_video_loop PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  op_ve_strict(op_video_loop)

  add_library(op_video_pipeline STATIC src/pipeline/pipeline.cpp src/pipeline/probes.cpp
            src/pipeline/capture_probe.cpp)
  target_link_libraries(op_video_pipeline
    PUBLIC op_video_core op_video_config op_video_meta op_video_slots op_video_loop
           op_video_ds_headers
           PkgConfig::GST
    PRIVATE nvds_service_maker ${OP_VE_NVDSGST_META} ${OP_VE_NVDSGST_HELPER}
            ${OP_VE_NVBUFSURFACE} ${OP_VE_JPEGENC} CUDA::cudart)
  op_ve_strict(op_video_pipeline)

  # The batch CLI: the gate's and RV6's instrument.
  add_executable(video_engine_batch src/cli/batch_main.cpp)
  target_link_libraries(video_engine_batch PRIVATE op_video_pipeline nlohmann_json::nlohmann_json)
  op_ve_strict(video_engine_batch)
  install(TARGETS video_engine_batch RUNTIME DESTINATION bin)
  install(DIRECTORY configs/ DESTINATION configs)

  # -- the server (lane L-VE1b): admission, service, status, metrics ------------------------------
  add_library(op_video_server STATIC src/server/admission.cpp src/server/event_queue.cpp
            src/server/idle_watch.cpp
            src/server/request_check.cpp src/server/server.cpp src/server/service.cpp
            src/server/status.cpp src/server/metrics.cpp src/server/flags.cpp
            src/server/probe.cpp)
  target_link_libraries(op_video_server PUBLIC op_video_core op_video_grpc Threads::Threads
                        prometheus-cpp::pull prometheus-cpp::core)
  op_ve_strict(op_video_server)

  # The service binary: the server around the DeepStream pipeline (server/pipeline_factory.cpp).
  add_executable(video_engine src/main.cpp src/server/pipeline_factory.cpp)
  target_link_libraries(video_engine PRIVATE op_video_server op_video_pipeline)
  op_ve_strict(video_engine)
  install(TARGETS video_engine RUNTIME DESTINATION bin)
endif()

# -- tests (GoogleTest from Ubuntu's libgtest-dev; build stage only) ------------------------------
if(OP_VE_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)

  # Discovery runs at test time, so a build without a GPU never executes a test binary. Tests get
  # -Werror but not clang-tidy: its optional-access check cannot see through ASSERT_TRUE.
  function(op_ve_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE GTest::gtest_main)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Werror)
    gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST)
  endfunction()

  op_ve_test(op_video_core_tests tests/core_window_test.cpp tests/core_track_test.cpp
             tests/tracker_capture_test.cpp)
  target_link_libraries(op_video_core_tests PRIVATE op_video_core)
  target_compile_definitions(op_video_core_tests PRIVATE
                             OP_VE_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")

  # The batch CLI's exit paths (header-only parts, no NVIDIA or GStreamer header, no GPU).
  op_ve_test(op_video_batch_tests tests/batch_feed_test.cpp)
  target_include_directories(op_video_batch_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(op_video_batch_tests PRIVATE nlohmann_json::nlohmann_json Threads::Threads)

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

    op_ve_test(op_video_pipeline_tests tests/config_check_test.cpp tests/config_render_test.cpp
               tests/meta_reader_test.cpp tests/slots_test.cpp tests/stream_clock_test.cpp
               tests/loop_shutdown_test.cpp)
    target_link_libraries(op_video_pipeline_tests PRIVATE op_video_config op_video_meta
                                                          op_video_slots op_video_loop)
    target_compile_definitions(op_video_pipeline_tests PRIVATE
                               OP_VE_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
                               OP_VE_CONFIGS="${CMAKE_CURRENT_SOURCE_DIR}/configs")
  endif()
endif()
