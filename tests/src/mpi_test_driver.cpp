/*
 * GridTools
 *
 * Copyright (c) 2014-2023, ETH Zurich
 * All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <gtest/gtest.h>
#include <mpi.h>

#include <gridtools/gcl/GCL.hpp>

#include "mpi_listener.hpp"

#ifdef GT_HAS_CUDA

#include <cstdio>
#include <cstdlib>

#include <gridtools/common/cuda_runtime.hpp>
#include <gridtools/common/cuda_util.hpp>

namespace {
    // name of the environment variable providing the node-local rank, nullptr if none is set
    char const *local_rank_var() {
        // Open MPI, MPICH (hydra), MVAPICH2, Slurm (ranks started by srun). The MPI launchers'
        // variables come first: when the ranks are started by mpiexec inside a single Slurm task,
        // all of them inherit the same SLURM_LOCALID.
        for (auto var : {"OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "MV2_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"})
            if (std::getenv(var))
                return var;
        return nullptr;
    }

    int get_local_rank() {
        auto *var = local_rank_var();
        return var ? std::atoi(std::getenv(var)) : 0;
    }

    int dev_device_count() {
        int res;
        if (auto *str = std::getenv("NUM_GPU_DEVICES")) {
            res = std::atoi(str);
            if (res <= 0) {
                std::fprintf(stderr, "[mpi_test_driver] invalid NUM_GPU_DEVICES=\"%s\"\n", str);
                std::abort();
            }
            return res;
        }
        GT_CUDA_CHECK(cudaGetDeviceCount(&res));
        if (res <= 0) {
            std::fprintf(stderr, "[mpi_test_driver] no GPU devices found\n");
            std::abort();
        }
        return res;
    }
} // namespace

#endif

int main(int argc, char **argv) {

#ifdef GT_HAS_CUDA
    GT_CUDA_CHECK(cudaSetDevice(get_local_rank() % dev_device_count()));
#endif

    gridtools::gcl::init(argc, argv);

#ifdef GT_HAS_CUDA
    {
        // log the GPU used by each rank, to check that the ranks are spread over the GPUs
        int rank, size, device, count;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        GT_CUDA_CHECK(cudaGetDevice(&device));
        GT_CUDA_CHECK(cudaGetDeviceCount(&count));
        cudaDeviceProp prop;
        GT_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        auto *var = local_rank_var();
        std::fprintf(stderr,
            "[mpi_test_driver] rank %d/%d: local rank %d (%s), GPU %d of %d, PCI %04x:%02x:%02x\n",
            rank,
            size,
            get_local_rank(),
            var ? var : "unset",
            device,
            count,
            static_cast<unsigned>(prop.pciDomainID),
            static_cast<unsigned>(prop.pciBusID),
            static_cast<unsigned>(prop.pciDeviceID));
    }
#endif

    // initialize google test environment
    testing::InitGoogleTest(&argc, argv);

    // set up a custom listener that prints messages in an MPI-friendly way
    auto &listeners = testing::UnitTest::GetInstance()->listeners();
    // first delete the original printer
    delete listeners.Release(listeners.default_result_printer());
    // now add our custom printer
    listeners.Append(new mpi_listener("results_global_communication"));

    // record the local return value for tests run on this mpi rank
    //      0 : success
    //      1 : failure
    auto result = RUN_ALL_TESTS();
    decltype(result) global_result{};

    MPI_Allreduce(&result, &global_result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    gridtools::gcl::finalize();
    // perform global collective, to ensure that all ranks return the same exit code
    return global_result;
}
