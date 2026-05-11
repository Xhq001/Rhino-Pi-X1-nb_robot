# Build configuration for the small C++ ASR validation binary used by the project.

cmake_minimum_required(VERSION 3.14)

project(aidvoice_cpp_sample)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(AIDVOICE_INC_BASE "/usr/local/include")
set(AIDVOICE_LIB_DIR  "/usr/local/lib")
set(AIDVOICE_LIB_NAME "aidvoice_speech")

add_executable(test_asr asr.cpp)

target_include_directories(test_asr 
    PUBLIC 
        ${AIDVOICE_INC_BASE}
)

target_link_directories(test_asr 
    PUBLIC 
        ${AIDVOICE_LIB_DIR}
)

target_link_libraries(test_asr 
    PUBLIC 
        ${AIDVOICE_LIB_NAME}
        pthread
)
