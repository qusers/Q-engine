// QGPU's src/core/main.cu without the CUDA handler (rustFEP reference
// tooling; not part of Q). main.cu calls run_simulation(), which picks
// CudaHandler or CpuHandler; here only the CPU handler is built. Behaviour
// otherwise as main.cu at the QGPU revision in scripts/reference/qgpu_cases.py.
#include <stdio.h>
#include <stdlib.h>

#include <exception>
#include <memory>

#include "command_parser.h"
#include "context.h"
#include "cpu_handler.h"

int main(int argc, char* argv[]) {
    CommandParseResult parsed = parse_command(argc, argv);
    if (!parsed.ok) {
        print_command_usage();
        printf(">>> FATAL: %s Exiting...\n", parsed.error.c_str());
        return EXIT_FAILURE;
    }
    if (parsed.command.requested_gpu) {
        printf(">>> FATAL: CPU-only build. Exiting...\n");
        return EXIT_FAILURE;
    }
    try {
        std::unique_ptr<Handler> handler = std::make_unique<CpuHandler>();
        handler->initialize(parsed.command);
        handler->run();
    } catch (const std::exception& e) {
        printf(">>> FATAL: %s Exiting...\n", e.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
