// Device entry points referenced from QGPU's shared code but only called
// with --gpu (rustFEP reference tooling; not part of Q).
#include <cstdio>
#include <cstdlib>

#include "offdiag.h"

void calc_offdiags_cuda(Context&) {
    std::fprintf(stderr, "qgpu-cpu: calc_offdiags_cuda reached in a CPU-only build\n");
    std::abort();
}
