# Standalone native kernel tests (no Python needed):
#   cmake -S tests/native -B build-native -DCMAKE_BUILD_TYPE=Debug -DFCMAES_SANITIZE=ON
#   cmake --build build-native && ctest --test-dir build-native --output-on-failure
cmake_minimum_required(VERSION 3.15)
project(fcmaes_native_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(FCMAES_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(FCMAES_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../../_fcmaescpp/include)
enable_testing()

foreach(name test_pareto_kernel test_pareto_safety test_pareto_wrapper benchmark_pareto test_jso_kernel test_front_tools)
  add_executable(${name} ${name}.cpp)
  target_include_directories(${name} PRIVATE ${FCMAES_INCLUDE})
  if(MSVC)
    target_compile_options(${name} PRIVATE /W4)
  else()
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
    if(FCMAES_SANITIZE)
      target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer
                                             -fno-sanitize-recover=all)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined)
    endif()
  endif()
endforeach()

target_sources(test_jso_kernel PRIVATE ../../_fcmaescpp/jsooptimizer.cpp)
target_sources(test_front_tools PRIVATE ../../_fcmaescpp/archivede.cpp)

add_test(NAME pareto_kernel COMMAND test_pareto_kernel)
add_test(NAME pareto_safety COMMAND test_pareto_safety)
add_test(NAME pareto_wrapper COMMAND test_pareto_wrapper)
add_test(NAME pareto_benchmark_smoke COMMAND benchmark_pareto 20000)
add_test(NAME jso_kernel COMMAND test_jso_kernel)
add_test(NAME front_tools COMMAND test_front_tools)

# The optional Hansen reference engine: vendored c-cmaes and its Eigen wrapper.
# The vendored file keeps its own warnings; sanitizers instrument it as well.
find_package(Eigen3 3.4 CONFIG REQUIRED)
set(FCMAES_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/../../_fcmaescpp)
add_library(hansen_engine STATIC ${FCMAES_SOURCE}/hansen_reference.cpp
                                 ${FCMAES_SOURCE}/vendor/hansen/cmaes.cpp)
target_include_directories(hansen_engine PUBLIC ${FCMAES_INCLUDE} ${FCMAES_SOURCE})
target_link_libraries(hansen_engine PUBLIC Eigen3::Eigen)
set_target_properties(hansen_engine PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
add_executable(test_hansen_reference test_hansen_reference.cpp)
target_link_libraries(test_hansen_reference PRIVATE hansen_engine)
find_package(Threads REQUIRED)
target_link_libraries(test_hansen_reference PRIVATE Threads::Threads)
if(MSVC)
  target_compile_options(test_hansen_reference PRIVATE /W4)
else()
  target_compile_options(test_hansen_reference PRIVATE -Wall -Wextra -Wpedantic)
  if(FCMAES_SANITIZE)
    foreach(target hansen_engine test_hansen_reference)
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer
                                               -fno-sanitize-recover=all)
    endforeach()
    target_link_options(test_hansen_reference PRIVATE -fsanitize=address,undefined)
  endif()
endif()
add_test(NAME hansen_reference COMMAND test_hansen_reference)
