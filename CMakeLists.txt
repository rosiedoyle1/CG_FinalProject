cmake_minimum_required(VERSION 3.21)
project(CGShowcase LANGUAGES C CXX)

include(FetchContent)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG 1.0.1
    GIT_SHALLOW TRUE
)
FetchContent_Declare(
    glad
    GIT_REPOSITORY https://github.com/Dav1dde/glad.git
    GIT_TAG v2.0.8
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cmake
)

FetchContent_MakeAvailable(glfw glm glad)

glad_add_library(glad_gl_core_33 REPRODUCIBLE API gl:core=3.3)

find_package(OpenGL REQUIRED)

add_executable(cg_showcase
    src/main.cpp
)

target_link_libraries(cg_showcase PRIVATE
    glfw
    glm::glm
    glad_gl_core_33
    OpenGL::GL
)

target_compile_definitions(cg_showcase PRIVATE
    CG_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

if(MSVC)
    target_compile_options(cg_showcase PRIVATE /W4 /permissive-)
else()
    target_compile_options(cg_showcase PRIVATE -Wall -Wextra -Wpedantic)
endif()
