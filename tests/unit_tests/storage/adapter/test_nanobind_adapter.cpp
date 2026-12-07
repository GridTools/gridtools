/*
 * GridTools
 *
 * Copyright (c) 2014-2023, ETH Zurich
 * All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <gridtools/storage/adapter/nanobind_adapter.hpp>

#include <Python.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <gridtools/common/integral_constant.hpp>
#include <gridtools/common/tuple_util.hpp>
#include <gridtools/sid/concept.hpp>
#include <gridtools/sid/sid_shift_origin.hpp>

#include <gtest/gtest.h>

namespace nb = nanobind;

class python_init_fixture : public ::testing::Test {
  protected:
    void SetUp() override { Py_Initialize(); }
    void TearDown() override { Py_FinalizeEx(); }
};

TEST_F(python_init_fixture, NanobindAdapterDataDynStrides) {
    const auto data = reinterpret_cast<void *>(0xDEADBEEF);
    constexpr int ndim = 2;
    constexpr std::array<std::size_t, ndim> shape = {3, 4};
    constexpr std::array<std::int64_t, ndim> strides = {1, 3};
    nb::ndarray<int, nb::shape<-1, -1>> ndarray{data, ndim, shape.data(), nb::handle{}, strides.data()};

    const auto sid = gridtools::nanobind::as_sid(ndarray);
    const auto s_origin = sid_get_origin(sid);
    const auto s_strides = sid_get_strides(sid);
    const auto s_ptr = s_origin();

    EXPECT_EQ(s_ptr, data);
    EXPECT_EQ(strides[0], gridtools::get<0>(s_strides));
    EXPECT_EQ(strides[1], gridtools::get<1>(s_strides));
}

TEST_F(python_init_fixture, NanobindAdapterReadOnly) {
    const auto data = reinterpret_cast<void *>(0xDEADBEEF);
    constexpr int ndim = 2;
    constexpr std::array<std::size_t, ndim> shape = {3, 4};
    constexpr std::array<std::int64_t, ndim> strides = {1, 3};
    nb::ndarray<int, nb::shape<-1, -1>, nb::ro> ndarray{data, ndim, shape.data(), nb::handle{}, strides.data()};

    const auto sid = gridtools::nanobind::as_sid(ndarray);
    using element_t = gridtools::sid::element_type<decltype(sid)>;
    static_assert(std::is_same_v<element_t, int const>);

    const auto s_origin = sid_get_origin(sid);
    const auto s_strides = sid_get_strides(sid);
    const auto s_ptr = s_origin();

    EXPECT_EQ(s_ptr, data);
    EXPECT_EQ(strides[0], gridtools::get<0>(s_strides));
    EXPECT_EQ(strides[1], gridtools::get<1>(s_strides));
}

TEST_F(python_init_fixture, NanobindAdapterStaticStridesMatch) {
    const auto data = reinterpret_cast<void *>(0xDEADBEEF);
    constexpr int ndim = 2;
    constexpr std::array<std::size_t, ndim> shape = {3, 4};
    constexpr std::array<std::int64_t, ndim> strides = {1, 3};
    nb::ndarray<int, nb::shape<-1, -1>> ndarray{data, ndim, shape.data(), nb::handle{}, strides.data()};

    const auto sid = gridtools::nanobind::as_sid(ndarray, gridtools::nanobind::stride_spec<1, -1>{});
    const auto s_strides = sid_get_strides(sid);

    EXPECT_EQ(strides[0], gridtools::get<0>(s_strides).value);
    EXPECT_EQ(strides[1], gridtools::get<1>(s_strides));
}

TEST_F(python_init_fixture, NanobindAdapterStaticStridesNegativeShift) {
    int data[12] = {};
    constexpr int ndim = 2;
    constexpr std::array<std::size_t, ndim> shape = {3, 4};
    constexpr std::array<std::int64_t, ndim> strides = {1, 3};
    nb::ndarray<int, nb::shape<-1, -1>> ndarray{data, ndim, shape.data(), nb::handle{}, strides.data()};

    const auto sid = gridtools::nanobind::as_sid(ndarray, gridtools::nanobind::stride_spec<1, -1>{});
    const auto stride = gridtools::get<0>(sid_get_strides(sid));
    static_assert(std::is_signed_v<typename decltype(stride)::value_type>);

    // compile-time negative shift on a static stride
    auto ptr = sid_get_origin(sid)() + 2;
    gridtools::sid::shift(ptr, stride, gridtools::integral_constant<int, -1>());
    EXPECT_EQ(ptr, data + 1);
}

TEST_F(python_init_fixture, NanobindAdapterShiftedOrigin) {
    int data[15] = {};
    constexpr int ndim = 2;
    constexpr std::array<std::size_t, ndim> shape = {3, 5};
    constexpr std::array<std::int64_t, ndim> strides = {1, 3};
    nb::ndarray<int, nb::shape<-1, -1>> ndarray{data, ndim, shape.data(), nb::handle{}, strides.data()};

    const auto sid = gridtools::sid::shift_sid_origin(
        gridtools::nanobind::as_sid(ndarray, gridtools::nanobind::stride_spec<1, -1>{}),
        std::tuple<std::ptrdiff_t, std::ptrdiff_t>{1, 2});
    const auto s_strides = gridtools::sid::get_strides(sid);
    const auto s_lower_bounds = gridtools::sid::get_lower_bounds(sid);
    const auto s_upper_bounds = gridtools::sid::get_upper_bounds(sid);
    static_assert(std::is_signed_v<std::decay_t<decltype(gridtools::tuple_util::get<1>(s_strides))>>);
    static_assert(std::is_signed_v<std::decay_t<decltype(gridtools::tuple_util::get<0>(s_lower_bounds))>>);
    static_assert(std::is_signed_v<std::decay_t<decltype(gridtools::tuple_util::get<0>(s_upper_bounds))>>);

    EXPECT_EQ(sid_get_origin(sid)(), data + 7);
    EXPECT_EQ(-1, gridtools::tuple_util::get<0>(s_lower_bounds));
    EXPECT_EQ(-2, gridtools::tuple_util::get<1>(s_lower_bounds));
    EXPECT_EQ(2, gridtools::tuple_util::get<0>(s_upper_bounds));
    EXPECT_EQ(3, gridtools::tuple_util::get<1>(s_upper_bounds));
}

TEST_F(python_init_fixture, NanobindAdapterNegativeDynStride) {
    int data[12] = {};
    constexpr int ndim = 2;
    constexpr std::array<std::size_t, ndim> shape = {3, 4};
    constexpr std::array<std::int64_t, ndim> strides = {-1, 3};
    nb::ndarray<int, nb::shape<-1, -1>> ndarray{data + 2, ndim, shape.data(), nb::handle{}, strides.data()};

    const auto sid = gridtools::nanobind::as_sid(ndarray);
    const auto stride = gridtools::get<0>(sid_get_strides(sid));
    static_assert(std::is_signed_v<std::decay_t<decltype(stride)>>);
    EXPECT_EQ(-1, stride);

    auto ptr = sid_get_origin(sid)();
    gridtools::sid::shift(ptr, stride, 2);
    EXPECT_EQ(ptr, data);
}

TEST_F(python_init_fixture, NanobindAdapterStaticStridesMismatch) {
    const auto data = reinterpret_cast<void *>(0xDEADBEEF);
    constexpr int ndim = 2;
    constexpr std::array<std::size_t, ndim> shape = {3, 4};
    constexpr std::array<std::int64_t, ndim> strides = {1, 3};
    nb::ndarray<int, nb::shape<-1, -1>> ndarray{data, ndim, shape.data(), nb::handle{}, strides.data()};

    EXPECT_THROW(
        gridtools::nanobind::as_sid(ndarray, gridtools::nanobind::stride_spec<2, -1>{}), std::invalid_argument);
}
