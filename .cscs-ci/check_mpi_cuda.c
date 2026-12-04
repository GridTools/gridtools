/*
 * GridTools
 *
 * Copyright (c) 2014-2023, ETH Zurich
 * All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
 * Checks that Open MPI's CUDA support is usable at run time, i.e. that the CUDA accelerator
 * component was loaded and selected (this needs the CUDA driver, only available on GPU nodes).
 * `ompi_info`'s mpi_built_with_cuda_support only reflects the configure-time setting.
 */
#include <mpi.h>
#include <stdio.h>
#if defined(OPEN_MPI) && OPEN_MPI
#include <mpi-ext.h>
#endif

#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
#error "MPI was not built with CUDA support"
#endif

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int supported = MPIX_Query_cuda_support();
    printf("MPI run-time CUDA support: %s\n", supported ? "yes" : "no");
    MPI_Finalize();
    return supported ? 0 : 1;
}
