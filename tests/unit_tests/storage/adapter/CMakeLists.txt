if (${GT_TESTS_ENABLE_PYTHON_TESTS})
        # nanobind's nb_abi.h has an #error for nvc++ (no __GXX_ABI_VERSION)
        if (Python_Development_FOUND AND Python_VERSION VERSION_GREATER_EQUAL 3.12 AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
                FetchContent_Declare(
                        nanobind
                        GIT_REPOSITORY https://github.com/wjakob/nanobind.git
                        GIT_TAG        v2.15.0
                )
                FetchContent_MakeAvailable(nanobind)
                nanobind_build_library(nanobind-static)

                gridtools_add_unit_test(test_nanobind_adapter
                        SOURCES test_nanobind_adapter.cpp
                        LIBRARIES nanobind-static Python::Python
                        NO_NVCC)
                nanobind_compile_options(test_nanobind_adapter)
                nanobind_link_options(test_nanobind_adapter)
        endif()
endif()
